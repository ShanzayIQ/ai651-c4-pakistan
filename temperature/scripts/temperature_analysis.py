"""Standalone post-download temperature evaluation. No downloads or training on import."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xarray as xr

VARIABLES={'AIFS':'tmax_aifs','IFS control':'tmax_ifs_cf'}
SPLITS={'train':('2025-03-01','2026-01-31'),
        'validation':('2026-02-01','2026-02-28'),
        'test':('2026-03-01','2026-09-30')}
# This default reserves February for validation; confirm with the training teammate.
LAT=np.arange(23.,38.001,.25)
LON=np.arange(60.,78.001,.25)

def save_nc(ds,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix('.partial.nc')
    enc={k:dict(zlib=True,complevel=2) for k in ds.data_vars if ds[k].dtype.kind=='f'}
    ds.to_netcdf(part,engine='netcdf4',encoding=enc)
    with xr.open_dataset(part) as check:
        xr.testing.assert_allclose(ds,check.load())
    part.replace(path)

def grid(ds):
    rename={old:new for old,new in [('latitude','lat'),('longitude','lon')] if old in ds.dims}
    ds=ds.rename(rename).sortby('lat').sortby('lon')
    ds=ds.sel(lat=slice(23,38),lon=slice(60,78))
    np.testing.assert_allclose(ds.lat,LAT,atol=1e-7,rtol=0)
    np.testing.assert_allclose(ds.lon,LON,atol=1e-7,rtol=0)
    return ds.assign_coords(lat=LAT,lon=LON)

def load_inputs(root):
    root=Path(root)
    base=root/'data/processed/full_period_offset0'
    out=base/'analysis'
    for sub in ('tables','figures','derived'):(out/sub).mkdir(parents=True,exist_ok=True)
    print('Loading combined temperature dataset...',flush=True)
    with xr.open_dataset(base/'temperature_aligned_complete_cases.nc') as f: ds=grid(f).load()
    ds=ds.sortby('init_time').transpose('init_time','lead_day','lat','lon')
    if ds.attrs.get('day_offset')!=0:raise ValueError('Need rain-aligned offset0 dataset')
    if pd.DatetimeIndex(ds.init_time.values).has_duplicates:raise ValueError('Duplicate initializations')
    np.testing.assert_array_equal(ds.lead_day,np.arange(1,11))
    expected=ds.init_time.values[:,None]+(ds.lead_day.values[None,:]-1).astype('timedelta64[D]')
    np.testing.assert_array_equal(ds.valid_date,expected)
    for v in list(VARIABLES.values())+['tmax_era5']:
        if ds[v].attrs.get('units')!='degree_Celsius' or not np.isfinite(ds[v]).all():
            raise ValueError(f'Unexpected units or nonfinite data in {v}')
    with xr.open_dataset(base/'era5_daily_reference.nc') as f: daily=grid(f).load()
    if pd.DatetimeIndex(daily.valid_date.values).has_duplicates:raise ValueError('Duplicate ERA5 dates')
    maskpath=root/'data/processed/pakistan_mask.nc'
    if not maskpath.exists():raise FileNotFoundError(f'Reuse the May country mask: {maskpath}')
    with xr.open_dataset(maskpath) as f: mask=grid(f)['pakistan_mask'].load()
    if not np.isin(mask,[0,1]).all() or int(mask.sum())==0:raise ValueError('Mask must be nonempty binary')
    weights=np.cos(np.deg2rad(LAT))[:,None]*mask.values
    weights=weights/weights.sum()
    print(f'{ds.sizes["init_time"]} starts; {int(mask.sum())} country cells; {out}',flush=True)
    return ds,daily,mask,weights,out

def split_labels(valid, splits=SPLITS):
    a=np.asarray(valid).astype('datetime64[D]')
    labels=np.full(a.shape,'outside_split',dtype=object)
    for name,(start,end) in splits.items():
        selected=(a>=np.datetime64(start))&(a<=np.datetime64(end))
        if np.any((labels!='outside_split')&selected):raise ValueError('Overlapping date splits')
        labels[selected]=name
    return labels

def season_labels(valid):
    months=pd.DatetimeIndex(np.asarray(valid).reshape(-1)).month.to_numpy().reshape(np.shape(valid))
    result=np.full(months.shape,'Other',dtype=object)
    for name,vals in [('AMJ',[4,5,6]),('JAS',[7,8,9]),('DJF',[12,1,2])]:
        result[np.isin(months,vals)]=name
    return result

def persistence(ds,daily):
    previous=pd.DatetimeIndex(ds.init_time.values)-pd.Timedelta(days=1)
    data=daily.tmax_era5.reindex(valid_date=previous).values
    return np.broadcast_to(data[:,None,:,:],ds.tmax_era5.shape)

def moments(fc,obs,weights):
    # Common-case comparison excludes an entire case with a missing country cell.
    good=(np.isfinite(fc)| (weights==0)).all(axis=(-2,-1))
    good &= (np.isfinite(obs)|(weights==0)).all(axis=(-2,-1))
    e=np.where(weights>0,fc-obs,0)
    mae=np.sum(np.abs(e)*weights,axis=(-2,-1))
    mse=np.sum(e*e*weights,axis=(-2,-1))
    bias=np.sum(e*weights,axis=(-2,-1))
    return np.where(good,mae,np.nan),np.where(good,mse,np.nan),np.where(good,bias,np.nan)

def scorecards(ds, weights, predictions, out, prefix):
    obs=ds.tmax_era5.values
    valid=ds.valid_date.values
    common=np.ones(valid.shape,dtype=bool)
    cache={}
    for name,fc in predictions.items():
        cache[name]=moments(np.asarray(fc),obs,weights)
        common &= np.isfinite(cache[name][1])
    splits=split_labels(valid)
    seasons=season_labels(valid)
    years=pd.DatetimeIndex(valid.ravel()).year.to_numpy().reshape(valid.shape)
    groups=[('all','all',np.ones(valid.shape,dtype=bool))]
    groups += [('split',x,splits==x) for x in ('train','validation','test')]
    groups += [('season',x,seasons==x) for x in ('AMJ','JAS','DJF','Other')]
    groups += [('year',str(y),years==y) for y in np.unique(years)]
    upgraded=np.broadcast_to((ds.init_time.values>=np.datetime64('2026-05-13'))[:,None],valid.shape)
    groups += [('forecast_regime','before_2026_05_13',~upgraded),('forecast_regime','from_2026_05_13',upgraded)]
    groups += [('split_season',f'{sp}_{se}',(splits==sp)&(seasons==se))
               for sp in ('train','validation','test') for se in ('AMJ','JAS')]
    rows=[]; case_rows=[]
    for j,lead in enumerate(ds.lead_day.values):
        for kind,group,select in groups:
            good=common[:,j]&select[:,j]
            if not good.any():continue
            for name,(mae,mse,bias) in cache.items():
                rows.append(dict(group_type=kind,group=group,lead_day=int(lead),model=name,
                    cases=int(good.sum()),MAE_C=float(mae[good,j].mean()),
                    RMSE_C=float(np.sqrt(mse[good,j].mean())),bias_C=float(bias[good,j].mean()),
                    first_valid_date=str(valid[good,j].min())[:10],last_valid_date=str(valid[good,j].max())[:10]))
        for name,(mae,mse,bias) in cache.items():
            for i in range(ds.sizes['init_time']):
                case_rows.append(dict(init_time=str(ds.init_time.values[i])[:10],lead_day=int(lead),
                    valid_date=str(valid[i,j])[:10],model=name,common_case=bool(common[i,j]),
                    split=splits[i,j],season=seasons[i,j],MAE_C=mae[i,j],MSE_C2=mse[i,j],bias_C=bias[i,j]))
    scores=pd.DataFrame(rows)
    scores.to_csv(out/'tables'/f'{prefix}_scores.csv',index=False)
    pd.DataFrame(case_rows).to_csv(out/'tables'/f'{prefix}_per_case.csv',index=False)
    print(f'Saved {prefix}: {len(rows)} score rows.',flush=True)
    return scores

def plot_scores(scores,out,prefix):
    import matplotlib.pyplot as plt
    for group_type,group in [('all','all'),('split','test')]:
        part=scores[(scores.group_type==group_type)&(scores.group==group)]
        if part.empty:continue
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for model,rows in part.groupby('model',sort=False):
            rows=rows.sort_values('lead_day')
            axes[0].plot(rows.lead_day,rows.RMSE_C,marker='o',label=model)
            axes[1].plot(rows.lead_day,rows.bias_C,marker='o',label=model)
        for ax,title in zip(axes,['RMSE (C)','Bias (forecast - ERA5, C)']):
            ax.set(xlabel='Lead day (day 1 = initialization date)',ylabel=title,xticks=np.arange(1,11))
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=8);axes[1].axhline(0,color='black',lw=.7)
        fig.suptitle(f'Pakistan sampled Tmax | {prefix} | {group}')
        fig.tight_layout();fig.savefig(out/'figures'/f'{prefix}_{group}.png',dpi=170);plt.show();plt.close(fig)

def bias_maps(ds,weights,out):
    import matplotlib.pyplot as plt
    select=split_labels(ds.valid_date.values)=='test'
    rows={}
    for name,var in VARIABLES.items():
        maps=[]
        for j in range(10):
            e=ds[var].values[select[:,j],j]-ds.tmax_era5.values[select[:,j],j]
            if not len(e):raise ValueError('No test cases for map')
            maps.append(np.stack([e.mean(axis=0),np.sqrt((e*e).mean(axis=0))]))
        rows[name.replace(' ','_')]=(('lead_day','metric','lat','lon'),np.stack(maps))
    data=xr.Dataset(rows,coords={'lead_day':ds.lead_day,'metric':['bias_C','RMSE_C'],'lat':ds.lat,'lon':ds.lon})
    data.attrs['period']='test valid dates only; no model fitting'
    save_nc(data,out/'derived'/'test_error_maps.nc')
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for k,(name,_) in enumerate(VARIABLES.items()):
        for m,lead in enumerate([1,5,10]):
            a=data[name.replace(' ','_')].sel(lead_day=lead,metric='bias_C').values
            a=np.where(weights>0,a,np.nan)
            im=axs[k,m].pcolormesh(ds.lon,ds.lat,a,cmap='RdBu_r',vmin=-3,vmax=3,shading='auto')
            axs[k,m].set_title(f'{name}, lead {lead}');axs[k,m].set_xlabel('Longitude')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Temperature bias (C)',shrink=.8)
    fig.suptitle('Held-out test-period sampled Tmax bias')
    fig.savefig(out/'figures'/'test_bias_maps.png',dpi=170,bbox_inches='tight');plt.show();plt.close(fig)

def bootstrap_rmse(ds,weights,out,replicates=1000,block=14,seed=651):
    rng=np.random.default_rng(seed)
    aa=moments(ds.tmax_aifs.values,ds.tmax_era5.values,weights)[1]
    bb=moments(ds.tmax_ifs_cf.values,ds.tmax_era5.values,weights)[1]
    select=split_labels(ds.valid_date.values)=='test'
    rows=[]
    for j in range(10):
        ix=np.flatnonzero(select[:,j]&np.isfinite(aa[:,j])&np.isfinite(bb[:,j]))
        # Require a daily sequence: do not stitch separated seasons or gaps into blocks.
        if len(ix)<2*block:continue
        if np.any(np.diff(ds.valid_date.values[ix,j]).astype('timedelta64[D]').astype(int)!=1):
            raise ValueError('Bootstrap test dates are not daily-contiguous; use separate segments')
        n=len(ix);delta=[]
        for _ in range(replicates):
            starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
            sample=(starts[:,None]+np.arange(block)[None,:]).ravel()[:n]
            delta.append(np.sqrt(aa[ix[sample],j].mean())-np.sqrt(bb[ix[sample],j].mean()))
        rows.append(dict(lead_day=j+1,cases=n,block_days=block,replicates=replicates,
            RMSE_AIFS_minus_IFS_C=np.sqrt(aa[ix,j].mean())-np.sqrt(bb[ix,j].mean()),
            lower_95_C=np.quantile(delta,.025),upper_95_C=np.quantile(delta,.975)))
    frame=pd.DataFrame(rows);frame.to_csv(out/'tables'/'test_rmse_difference_block_bootstrap.csv',index=False)
    return frame

def sampling_gap(daily,weights,out):
    gap=daily.tmax_era5_hourly.values-daily.tmax_era5.values
    if np.any(gap[np.isfinite(gap)] < -1e-4):raise ValueError('Hourly maximum lower than subset maximum')
    mean=np.sum(np.where(weights>0,gap,0)*weights,axis=(-2,-1))
    frame=pd.DataFrame({'valid_date':daily.valid_date.values,'hourly_minus_sampled_C':mean})
    frame['season']=season_labels(daily.valid_date.values)
    frame.to_csv(out/'tables'/'era5_sampling_gap_daily.csv',index=False)
    summary=frame.groupby('season').hourly_minus_sampled_C.agg(['count','mean','median','max'])
    summary.to_csv(out/'tables'/'era5_sampling_gap_by_season.csv')
    return summary

def historical_reference(path,out,halfwindow=7):
    """1991-2020 AMJ 4-sample daily maxima, with ±7-day local climatology/p95."""
    path=Path(path)
    if not path.exists():raise FileNotFoundError(path)
    print('Decoding historical ERA5 (this may take several minutes)...',flush=True)
    kw=dict(engine='cfgrib',backend_kwargs={'indexpath':''}) if path.suffix.lower() in ('.grib','.grib2','.grb') else {}
    with xr.open_dataset(path,**kw) as raw:
        t=grid(raw.t2m)
        dim='valid_time' if 'valid_time' in t.dims else 'time'
        t=t.rename({dim:'time'}).sortby('time')
        for d in list(t.dims):
            if d not in ('time','lat','lon'):
                if t.sizes[d]!=1:raise ValueError(f'Resolve historical dimension {d}')
                t=t.isel({d:0},drop=True)
        expected=pd.DatetimeIndex([d+pd.Timedelta(hours=h) for year in range(1991,2021)
                    for d in pd.date_range(f'{year}-04-01',f'{year}-06-30') for h in (0,6,12,18)])
        available=pd.DatetimeIndex(t.time.values)
        if available.has_duplicates:raise ValueError('Duplicate historical timestamps')
        missing=expected.difference(available)
        pd.DataFrame({'missing_hour':missing}).to_csv(out/'tables'/'historical_missing_hours.csv',index=False)
        if len(missing):raise ValueError(f'{len(missing)} required historical samples missing')
        t=t.sel(time=expected).transpose('time','lat','lon')
        units=str(t.attrs.get('units','')).lower()
        a=np.asarray(t.load().values,dtype='float32')
        if units in ('k','kelvin'):a=a-273.15
        elif units not in ('degree_celsius','degrees_celsius','degc','celsius','c','°c'):
            raise ValueError(f'Unknown historical units: {units}')
        if not np.isfinite(a).all():raise ValueError('Nonfinite historical temperatures')
    maximum=a.reshape(30,91,4,len(LAT),len(LON)).max(axis=2)
    climates=[];thresholds=[];counts=[]
    for j in range(91):
        lo=max(0,j-halfwindow);hi=min(91,j+halfwindow+1)
        values=maximum[:,lo:hi].reshape(-1,len(LAT),len(LON))
        climates.append(values.mean(axis=0));thresholds.append(np.quantile(values,.95,axis=0,method='linear'))
        counts.append(len(values))
    calendar=pd.date_range('2001-04-01','2001-06-30').strftime('%m-%d')
    ds=xr.Dataset({'climatology_c':(('month_day','lat','lon'),np.asarray(climates,dtype='float32')),
                   'p95_c':(('month_day','lat','lon'),np.asarray(thresholds,dtype='float32')),
                   'historical_samples':('month_day',counts)},coords={'month_day':calendar,'lat':LAT,'lon':LON})
    ds.attrs=dict(baseline_years='1991-2020',season='April-June only',sampling_hours_utc='00,06,12,18',
                  halfwindow_days=halfwindow,edge_handling='Window clipped at April 1 / June 30; no missing months inferred',
                  threshold_definition='pooled local calendar-day window p95; linear quantile')
    ds.climatology_c.attrs['units']='degree_Celsius';ds.p95_c.attrs['units']='degree_Celsius'
    save_nc(ds,out/'derived'/'historical_amj_climatology_p95.nc')
    print('Historical climatology and p95 saved.',flush=True)
    return ds

def calendar_lookup(reference,variable,dates):
    dates=np.asarray(dates)
    shape=dates.shape
    md=pd.DatetimeIndex(dates.ravel()).strftime('%m-%d')
    arr=reference[variable].reindex(month_day=md).values
    return arr.reshape(shape+(len(LAT),len(LON)))

def three_day_windows(hot,axis):
    a=np.moveaxis(np.asarray(hot,dtype=bool),axis,0)
    return np.moveaxis(a[:-2]&a[1:-1]&a[2:],0,axis)

def event_catalog(daily,thresholds,mask,out):
    """Observed spells only. No attempt to match independent forecast runs into a time series."""
    rows=[];areas=[]
    for year in (2025,2026):
        dates=pd.date_range(f'{year}-04-01',f'{year}-06-30')
        obs=daily.tmax_era5.reindex(valid_date=dates).values
        if not np.isfinite(obs[:,mask.values.astype(bool)]).all():raise ValueError('ERA5 AMJ daily series incomplete')
        q=calendar_lookup(thresholds,'p95_c',dates)
        for definition,threshold in [('p95',q),('45C',45.)]:
            hot=obs>threshold if definition=='p95' else obs>=threshold
            for i,j in np.argwhere(mask.values.astype(bool)):
                x=hot[:,i,j]
                edges=np.diff(np.r_[False,x,False].astype(int))
                starts=np.flatnonzero(edges==1);stops=np.flatnonzero(edges==-1)
                for start,stop in zip(starts,stops):
                    if stop-start<3:continue
                    rows.append(dict(year=year,definition=definition,lat=LAT[i],lon=LON[j],
                        start=str(dates[start].date()),end=str(dates[stop-1].date()),duration_days=int(stop-start),
                        peak_sampled_Tmax_C=float(obs[start:stop,i,j].max()),
                        season_edge_censored=bool(start==0 or stop==len(dates))))
    frame=pd.DataFrame(rows,columns=['year','definition','lat','lon','start','end','duration_days','peak_sampled_Tmax_C','season_edge_censored'])
    frame.to_csv(out/'tables'/'observed_amj_heatwave_gridcell_spells.csv',index=False)
    return frame

def heatwave_scores(ds,thresholds,weights,out):
    # Verify three-day hot windows WITHIN each 10-day forecast, leads 1..8.
    # Never combine predictions from different initialization dates into one event.
    valid=ds.valid_date.values
    months=pd.DatetimeIndex(valid.ravel()).month.to_numpy().reshape(valid.shape)
    amj=np.isin(months,[4,5,6])
    splits=split_labels(valid)
    threshold=calendar_lookup(thresholds,'p95_c',valid)
    rows=[]
    country=weights>0
    for definition in ('p95','45C'):
        truth=three_day_windows(ds.tmax_era5.values>threshold if definition=='p95' else ds.tmax_era5.values>=45,axis=1)
        window_amj=three_day_windows(amj,axis=1)
        for model,var in VARIABLES.items():
            pred=three_day_windows(ds[var].values>threshold if definition=='p95' else ds[var].values>=45,axis=1)
            for group in ('all_AMJ','train','validation','test'):
                select=window_amj.copy()
                if group!='all_AMJ':select &= three_day_windows(splits==group,axis=1)
                for lead in range(8):
                    use=select[:,lead]
                    if not use.any():continue
                    p=pred[use,lead];o=truth[use,lead]
                    h=p&o;m=(~p)&o;f=p&(~o);n=(~p)&(~o)
                    counts={key:float(np.sum(v*weights)) for key,v in [('hits',h),('misses',m),('false_alarms',f),('correct_negatives',n)]}
                    H,M,F,N=[counts[k] for k in ('hits','misses','false_alarms','correct_negatives')]
                    divide=lambda a,b:a/b if b else np.nan
                    rows.append(dict(definition=definition,group=group,window_start_lead=lead+1,window_end_lead=lead+3,
                        model=model,forecast_windows=int(use.sum()),**counts,
                        raw_hit_cell_windows=int(h[:,country].sum()),raw_miss_cell_windows=int(m[:,country].sum()),
                        raw_false_alarm_cell_windows=int(f[:,country].sum()),
                        POD=divide(H,H+M),FAR=divide(F,H+F),CSI=divide(H,H+M+F)))
    frame=pd.DataFrame(rows);frame.to_csv(out/'tables'/'heatwave_3day_window_scores.csv',index=False)
    return frame

def training_manifest(ds,out):
    labels=split_labels(ds.valid_date.values)
    rows=[]
    for i,init in enumerate(ds.init_time.values):
        for j,lead in enumerate(ds.lead_day.values):
            rows.append(dict(init_time=str(init)[:10],lead_day=int(lead),valid_date=str(ds.valid_date.values[i,j])[:10],split=labels[i,j]))
    df=pd.DataFrame(rows);df.to_csv(out/'tables'/'training_target_split_manifest.csv',index=False)
    summary=df.groupby(['split','lead_day']).size().rename('target_cases').reset_index()
    summary.to_csv(out/'tables'/'training_split_counts.csv',index=False)
    note={'splits':SPLITS,'target':'tmax_era5 (00/06/12/18 UTC sampled Tmax)',
          'residual':'tmax_era5 - tmax_aifs','normalization':'fit on training targets/features only',
          'lead_convention':'lead day 1 = initialization date',
          'multi_lead_models':'A window with targets from multiple splits must be excluded or target losses masked by split.',
          'rain_alignment':'Verify actual rainfall init_time/lead_day/valid_date and spatial coordinate arrays before merging.'}
    (out/'training_handoff.json').write_text(json.dumps(note,indent=2))
    return summary

def correction_scores(path,ds,weights,out):
    """Optional teammate output: tmax_corrected(init_time,lead_day,lat,lon), Celsius."""
    with xr.open_dataset(path) as f: corrected=grid(f).load()
    if corrected.attrs.get('day_offset')!=0:raise ValueError('Corrected file must declare day_offset=0')
    expected=ds.sel(init_time=corrected.init_time,lead_day=corrected.lead_day)
    xr.align(corrected,expected,join='exact')
    np.testing.assert_array_equal(corrected.valid_date,expected.valid_date)
    if corrected.tmax_corrected.attrs.get('units')!='degree_Celsius':raise ValueError('Corrected units must be Celsius')
    if corrected.tmax_corrected.dims!=('init_time','lead_day','lat','lon'):raise ValueError('Corrected dimension order differs')
    predictions={name:expected[v].values for name,v in VARIABLES.items()}
    predictions['Corrected AIFS']=corrected.tmax_corrected.values
    return scorecards(expected,weights,predictions,out,'corrected_common_cases')

def report_pdf(ds,raw_scores,baseline_scores,climate_scores,gap,heat,out):
    """Report only actual computed results; optional corrected forecasts reported separately."""
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Spacer,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    styles=getSampleStyleSheet();story=[]
    def p(text,style='BodyText'):
        story.append(Paragraph(text,styles[style]));story.append(Spacer(1,6))
    def tab(frame,columns):
        body=[columns]+[[f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x) for x in row]
                        for row in frame[columns].itertuples(index=False,name=None)]
        table=Table(body,repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6edf3')),
            ('FONTSIZE',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),4),
            ('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,0),.5,colors.grey)]))
        story.append(table);story.append(Spacer(1,10))
    p('AI651 C4: Temperature Analysis Progress','Title')
    p('Generated from executed analysis outputs. This document reports baseline forecast evaluation, not trained temperature correction-model results.')
    p('Data and method','Heading2')
    p(f'The aligned dataset contains {ds.sizes["init_time"]} start dates from {str(ds.init_time.values.min())[:10]} to {str(ds.init_time.values.max())[:10]}, with lead days 1-10 over 23-38 N, 60-78 E on a 0.25-degree grid. Lead day 1 is the initialization date. All paired Tmax values use samples at 00, 06, 12 and 18 UTC. Scores use the saved Pakistan mask and cosine-latitude area weights.')
    p('Development splits are assigned by target valid date. Defaults: training March 2025-January 2026; validation February 2026; test March-September 2026. Confirm these defaults with the model-training teammate before model selection.')
    p('Held-out raw forecast scores','Heading2')
    part=raw_scores.query("group_type=='split' and group=='test' and lead_day in [1,5,10]")
    tab(part,['lead_day','model','cases','MAE_C','RMSE_C','bias_C'])
    p('Persistence comparison on common test cases','Heading2')
    part=baseline_scores.query("group_type=='split' and group=='test' and lead_day in [1,5,10]")
    tab(part,['lead_day','model','cases','RMSE_C'])
    p('Persistence repeats the previous completed UTC day\'s ERA5 sampled Tmax. This is a retrospective reference baseline: ERA5 availability at forecast issue time is not assumed operationally.')
    story.append(PageBreak())
    p('Historical climatology comparison: test-period AMJ','Heading2')
    part=climate_scores.query("group_type=='split' and group=='test' and lead_day in [1,5,10]")
    tab(part,['lead_day','model','cases','RMSE_C'])
    p('Climatology and p95 thresholds use 1991-2020 sampled daily maxima within a +/-7-calendar-day window. The historical file covers April-June only; windows are clipped at season edges. Climatology comparisons therefore use AMJ targets only and cannot represent a year-round historical baseline.')
    p('Temporal sampling limitation','Heading2')
    for season,row in gap.iterrows():
        p(f'{season}: mean country-area-weighted hourly-minus-four-sample ERA5 Tmax = {row["mean"]:.3f} C across {int(row["count"])} finite daily values.')
    p('This gap describes ERA5 temporal sampling, not an additive correction that can be transferred directly to AIFS.')
    p('Heatwave evaluation','Heading2')
    part=heat.query("definition=='p95' and group=='test' and window_start_lead in [1,5,8]").copy()
    if not part.empty:tab(part,['window_start_lead','model','forecast_windows','POD','FAR','CSI'])
    p('Heatwave scores above evaluate three consecutive hot days within each forecast run, using a grid-cell calendar-window p95. They are overlapping three-day-window scores, not independent event-episode detection scores. Observed spells and a separate 45 C sensitivity analysis are exported to CSV. Season-edge spells are flagged as censored. Undefined rates with no denominator are left missing.')
    p('Uncertainty and limitations','Heading2')
    p('Paired 14-day moving-block bootstrap intervals for test RMSE differences are stored in the tables folder. Grid cells and overlapping forecasts are not treated as independent replicates. Before/after-upgrade summaries are descriptive and confounded by season. ERA5 is a reanalysis reference, not direct station truth. Four named physical subregions are not invented; agreed region masks are needed for that extension.')
    p('Remaining model work','Heading2')
    p('Temperature U-Net/GNN training, normalization fitted only on training data, hyperparameter selection on validation data, and held-out corrected-forecast evaluation remain pending unless the separate optional corrected forecast file is supplied. The split manifest and training handoff describe the expected data layout.')
    p('References and LLM usage','Heading2')
    p('ECMWF open-data client: https://github.com/ecmwf/ecmwf-opendata . ERA5: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels . Historical window and evaluation definitions above are project implementation choices, not official heatwave warnings.')
    p('An LLM assisted with implementation and report drafting. Numerical results in this report were computed by the executed notebook; the project team is responsible for reviewing definitions, outputs and conclusions.')
    destination=out/'temperature_analysis_progress.pdf'
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.drawRightString(A4[0]-45,23,f'AI651 C4 | {doc.page}')
    SimpleDocTemplate(str(destination),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=38,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer)
    print('Saved results-based report:',destination,flush=True)
    return destination
