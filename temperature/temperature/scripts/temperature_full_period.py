"""Temperature retrieval and matching adapted from Shanzay's supplied rain scripts.
No network access occurs on import. Use the companion notebook to run stages.
"""
from pathlib import Path
import tempfile
import time
import json
import numpy as np
import pandas as pd
import xarray as xr

START = '2025-02-01'
END = '2026-10-31'
AIFS_OPEN_START = pd.Timestamp('2025-02-28')  # supplied rain downloader's archive limit
IFS_UPGRADE = pd.Timestamp('2026-05-13')
LAT = np.arange(23., 38.001, .25)  # ascending, exactly as rainlib.crop
LON = np.arange(60., 78.001, .25)
LEADS = np.arange(1, 11, dtype='int16')
SCHEMA = 'temperature_full_period_v1'

def config(root='/content/drive/MyDrive/AI651_C4/temperature', start=START, end=END,
           day_offset=0, source='google'):
    """offset=0 matches rain; offset=1 reproduces the old temperature pilot."""
    if day_offset not in (0, 1):
        raise ValueError('day_offset must be 0 (rain convention) or 1 (May pilot)')
    c = dict(root=Path(root), start=pd.Timestamp(start).normalize(),
             end=pd.Timestamp(end).normalize(), offset=day_offset, source=source)
    if c['start'] > c['end']:
        raise ValueError('start exceeds end')
    c['base'] = c['root'] / 'data' / 'processed' / f'full_period_offset{day_offset}'
    for folder in ('aifs', 'ifs_cf', 'matched', 'logs'):
        (c['base'] / folder).mkdir(parents=True, exist_ok=True)
    return c

def dates(c):
    return pd.date_range(c['start'], c['end'], freq='D')

def target_dates(init, offset=0):
    return pd.DatetimeIndex(pd.Timestamp(init) + pd.to_timedelta(LEADS - 1 + offset, unit='D'))

def step_hours(offset=0):
    return ((LEADS[:, None] - 1 + offset) * 24 + np.array([0, 6, 12, 18])).ravel().astype(int)

def model_config(model, init):
    if model == 'aifs':
        return dict(model='aifs-single', stream='oper', type='fc')
    if model == 'ifs_cf':
        return dict(model='ifs', stream='oper' if pd.Timestamp(init) >= IFS_UPGRADE else 'enfo',
                    type='fc' if pd.Timestamp(init) >= IFS_UPGRADE else 'cf')
    raise ValueError(model)

def crop(field):
    field = field.rename({a:b for a,b in [('latitude','lat'),('longitude','lon')]
                          if a in field.dims})
    if float(field.lon.max()) > 180:
        field = field.assign_coords(lon=(field.lon + 180) % 360 - 180)
    field = field.sortby('lat').sortby('lon').sel(lat=slice(23,38), lon=slice(60,78))
    # Never silently interpolate or overwrite a shifted grid.
    np.testing.assert_allclose(field.lat.values, LAT, atol=1e-7, rtol=0)
    np.testing.assert_allclose(field.lon.values, LON, atol=1e-7, rtol=0)
    return field.assign_coords(lat=LAT, lon=LON)

def celsius(field):
    units = str(field.attrs.get('units','')).lower().replace(' ','')
    if units in ('k','kelvin'):
        return field - 273.15
    if units in ('c','degc','degree_celsius','degrees_celsius','celsius','°c'):
        return field
    raise ValueError(f'Unrecognized temperature units {units!r}')

def metadata(ds, offset):
    ds.attrs = dict(schema=SCHEMA, day_offset=int(offset), sampling_hours_utc='00,06,12,18',
                    daily_window='00 UTC inclusive to next 00 UTC exclusive',
                    lead_day_definition=f'valid_date = init_time + (lead_day - 1 + {offset}) days',
                    country_mask_applied='false', grid='23..38N, 60..78E, 0.25 degrees; latitude ascending')
    ds.lat.attrs = dict(units='degrees_north')
    ds.lon.attrs = dict(units='degrees_east')
    for v in ds.data_vars:
        ds[v].attrs = dict(units='degree_Celsius', cell_methods='time: maximum (four six-hourly samples)')
    return ds

def forecast_dataset(field, init, model, offset=0):
    """Require all 40 exact instantaneous steps before computing maxima."""
    field = crop(celsius(field))
    if 'time' in field.coords and field.time.size == 1:
        if pd.Timestamp(field.time.values.item() if field.time.ndim else field.time.values) != pd.Timestamp(init):
            raise ValueError('Downloaded forecast initialization does not match request')
    required = step_hours(offset)
    if 'step' not in field.dims:
        raise ValueError('Forecast has no step dimension')
    if not np.issubdtype(field.step.dtype, np.timedelta64):
        raise ValueError('Expected cfgrib timedelta steps')
    field = field.sel(step=pd.to_timedelta(required, unit='h'))
    for dim in list(field.dims):
        if dim not in ('step','lat','lon'):
            if field.sizes[dim] != 1:
                raise ValueError(f'Unexpected non-singleton dimension {dim}')
            field = field.isel({dim:0}, drop=True)
    a = np.asarray(field.transpose('step','lat','lon').values, dtype='float32')
    if a.shape != (40,61,73) or not np.isfinite(a).all():
        raise ValueError(f'Missing/nonfinite forecast samples: {a.shape}')
    if a.min() < -120 or a.max() > 75:
        raise ValueError('Implausible temperature units or values')
    maximum = a.reshape(10,4,61,73).max(axis=1)
    ds = xr.Dataset({f'tmax_{model}': (('init_time','lead_day','lat','lon'), maximum[None])},
                    coords=dict(init_time=[pd.Timestamp(init)], lead_day=LEADS, lat=LAT, lon=LON,
                                valid_date=(('init_time','lead_day'), target_dates(init,offset).values[None])))
    return metadata(ds,offset)

def validate(ds, variables, init, offset):
    if ds.attrs.get('schema') != SCHEMA or ds.attrs.get('day_offset') != offset:
        raise ValueError('File schema/day convention differs')
    np.testing.assert_array_equal(ds.init_time.values, [pd.Timestamp(init).to_datetime64().astype('datetime64[ns]')])
    np.testing.assert_array_equal(ds.lead_day.values, LEADS)
    np.testing.assert_array_equal(ds.valid_date.values, target_dates(init,offset).values[None])
    np.testing.assert_array_equal(ds.lat.values,LAT)
    np.testing.assert_array_equal(ds.lon.values,LON)
    for v in variables:
        if ds[v].dims != ('init_time','lead_day','lat','lon') or ds[v].shape != (1,10,61,73):
            raise ValueError(f'Unexpected dimensions for {v}')
        if ds[v].attrs.get('units') != 'degree_Celsius' or not np.isfinite(ds[v].values).all():
            raise ValueError(f'Invalid units or missing data for {v}')

def atomic_save(ds,path,check=None):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part=path.with_suffix('.partial.nc')
    encoding={v:dict(zlib=True,complevel=2) for v in ds.data_vars if ds[v].dtype.kind == 'f'}
    try:
        ds.to_netcdf(part,engine='netcdf4',encoding=encoding)
        with xr.open_dataset(part) as read:
            if check:
                check(read)
            xr.testing.assert_allclose(ds, read.load())
        part.replace(path)
    finally:
        if part.exists():
            part.unlink()

def existing_ok(path,variables,init,offset):
    if not path.exists():
        return False
    try:
        with xr.open_dataset(path) as ds:
            validate(ds,variables,init,offset)
        return True
    except Exception as exc:
        # Leave damaged or incompatible input for review; do not overwrite it.
        raise ValueError(f'Existing file failed validation: {path}. Move it aside before retrying. {exc}') from exc

def fetch(c,model,init,retries=2):
    init=pd.Timestamp(init).normalize()
    if model == 'aifs' and init < AIFS_OPEN_START:
        return 'unavailable_before_aifs_open_start'
    name=f'tmax_{model}'
    target=c['base']/model/f'tmax_{model}_{init:%Y%m%d}.nc'
    if existing_ok(target,[name],init,c['offset']):
        return 'reused'
    # Same public mirror and stream switch as the supplied rain downloader.
    from ecmwf.opendata import Client
    cfg=model_config(model,init)
    for attempt in range(retries):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                grib=Path(tmp)/'temperature.grib2'
                client=Client(source=c['source'], model=cfg['model'], resol='0p25',
                              infer_stream_keyword=False)
                client.retrieve(date=f'{init:%Y%m%d}', time=0, stream=cfg['stream'], type=cfg['type'],
                                step=step_hours(c['offset']).tolist(), param='2t', target=str(grib))
                with xr.open_dataset(grib,engine='cfgrib',backend_kwargs={'indexpath':''}) as raw:
                    variables=[v for v in ('t2m','2t') if v in raw]
                    if len(variables) != 1:
                        raise ValueError(f'Cannot identify t2m: {list(raw.data_vars)}')
                    ds=forecast_dataset(raw[variables[0]],init,model,c['offset'])
            ds.attrs.update(source=c['source'], **cfg)
            atomic_save(ds,target,lambda x:validate(x,[name],init,c['offset']))
            return 'saved'
        except Exception:
            if attempt+1 == retries:
                raise
            time.sleep(3)

def download(c, selected_dates=None, models=('aifs','ifs_cf')):
    """Sequential retrieval keeps global GRIB memory bounded and Ctrl+C usable."""
    selected=dates(c) if selected_dates is None else pd.DatetimeIndex(selected_dates)
    report=[]
    begun=time.monotonic()
    for init in selected:
        for model in models:
            t=time.monotonic()
            try:
                status=fetch(c,model,init)
                error=''
            except Exception as exc:
                status='failed'
                error=f'{type(exc).__name__}: {exc}'
            report.append(dict(init_time=str(init.date()),model=model,status=status,
                               seconds=round(time.monotonic()-t,2),error=error))
            print(f'{init:%Y-%m-%d} {model}: {status} ({report[-1]["seconds"]:.1f}s)',flush=True)
            # A checkpoint after every job, including failures.
            pd.DataFrame(report).to_csv(c['base']/'logs'/'last_download_run.csv',index=False)
    frame=pd.DataFrame(report)
    saved=frame[frame.status=='saved'] if len(frame) else frame
    print(f'Run finished in {(time.monotonic()-begun)/60:.1f} minutes. Saved {len(saved)} model-date files.')
    if len(saved):
        print(f'Mean seconds per newly saved model-date: {saved.seconds.mean():.1f}')
    return frame

def era5_daily(c,era5_path):
    """Create a local cache and timestamp audit, never infer absent hours."""
    path=Path(era5_path)
    if not path.is_file():
        raise FileNotFoundError(f'Set ERA5_PATH to your actual study-period file: {path}')
    kwargs=dict(engine='cfgrib',backend_kwargs={'indexpath':''}) if path.suffix.lower() in ('.grib','.grib2','.grb') else {}
    start=c['start']+pd.Timedelta(days=c['offset'])
    stop=c['end']+pd.Timedelta(days=9+c['offset'],hours=23)
    expected=pd.date_range(start,stop,freq='h')
    rows=[]
    with xr.open_dataset(path,**kwargs) as raw:
        if 't2m' not in raw:
            raise ValueError(f'Expected ERA5 t2m variable, found {list(raw.data_vars)}')
        field=raw.t2m
        td='valid_time' if 'valid_time' in field.dims else 'time'
        field=crop(field).rename({td:'obs_time'})
        for dim in list(field.dims):
            if dim not in ('obs_time','lat','lon'):
                if field.sizes[dim] != 1:
                    raise ValueError(f'Resolve ERA5 dimension {dim} explicitly before use')
                field=field.isel({dim:0},drop=True)
        available=pd.DatetimeIndex(field.obs_time.values)
        if available.has_duplicates:
            raise ValueError('ERA5 contains duplicate timestamps; resolve before matching')
        missing=expected.difference(available)
        pd.DataFrame({'missing_hour_utc':missing}).to_csv(c['base']/'logs'/'era5_missing_hours.csv',index=False)
        print(f'ERA5 required: {start} through {stop}; {len(missing)} missing hours.')
        selected=field.sortby('obs_time').sel(obs_time=slice(start,stop))
        selected=celsius(selected).reindex(obs_time=expected)
        for day in pd.date_range(start.normalize(),stop.normalize(),freq='D'):
            block=selected.sel(obs_time=pd.date_range(day,periods=24,freq='h')).transpose('obs_time','lat','lon').load()
            a=np.asarray(block.values,dtype='float32')
            six=a[[0,6,12,18]]
            # Strict maxima: any missing constituent gives a missing target for that cell.
            rows.append(xr.Dataset(
                {'tmax_era5':(('valid_date','lat','lon'),np.max(six,axis=0)[None]),
                 'tmax_era5_hourly':(('valid_date','lat','lon'),np.max(a,axis=0)[None])},
                coords={'valid_date':[day],'lat':LAT,'lon':LON}))
    result=xr.concat(rows,dim='valid_date')
    result.attrs=dict(schema=SCHEMA, day_offset=c['offset'], source_file=str(path),
                      source_bytes=path.stat().st_size, source_mtime_ns=str(path.stat().st_mtime_ns))
    result.tmax_era5.attrs=dict(units='degree_Celsius',sampling_hours_utc='00,06,12,18')
    result.tmax_era5_hourly.attrs=dict(units='degree_Celsius',sampling_hours_utc='00 through 23, all 24 hours')
    atomic_save(result,c['base']/'era5_daily_reference.nc')
    print('Saved both ERA5 definitions. Missing dates stay NaN and will be reported during matching.')
    return result

def match_and_combine(c):
    """Only combine complete pairs; retain an explicit coverage row for every start date."""
    reference=c['base']/'era5_daily_reference.nc'
    if not reference.exists():
        raise FileNotFoundError('Run the ERA5 daily cache cell first')
    rows=[]
    matched=[]
    with xr.open_dataset(reference) as daily:
        if daily.attrs.get('day_offset') != c['offset']:
            raise ValueError('ERA5 cache convention differs')
        for init in dates(c):
            paths={m:c['base']/m/f'tmax_{m}_{init:%Y%m%d}.nc' for m in ('aifs','ifs_cf')}
            reason=[]
            if init < AIFS_OPEN_START:
                reason.append('before_aifs_open_start_in_supplied_rain_script')
            for m,p in paths.items():
                if not p.exists():
                    reason.append(f'missing_{m}')
            targets=target_dates(init,c['offset'])
            obs=daily.reindex(valid_date=targets)
            if not np.isfinite(obs.tmax_era5.values).all():
                reason.append('missing_era5_six_hourly_samples')
            if reason:
                rows.append(dict(init_time=str(init.date()),status='excluded',reason='; '.join(reason)))
                continue
            fields={}
            for m,p in paths.items():
                with xr.open_dataset(p) as fc:
                    validate(fc,[f'tmax_{m}'],init,c['offset'])
                    fields[f'tmax_{m}']=fc[f'tmax_{m}'].values
            fields['tmax_era5']=obs.tmax_era5.values[None]
            ds=xr.Dataset({v:(('init_time','lead_day','lat','lon'),a) for v,a in fields.items()},
                          coords=dict(init_time=[init],lead_day=LEADS,lat=LAT,lon=LON,
                                      valid_date=(('init_time','lead_day'),targets.values[None])))
            ds=metadata(ds,c['offset'])
            path=c['base']/'matched'/f'temperature_matched_{init:%Y%m%d}.nc'
            variables=['tmax_aifs','tmax_ifs_cf','tmax_era5']
            # Rebuild derived matches so an updated ERA5 cache cannot leave stale targets.
            atomic_save(ds,path,lambda x:validate(x,variables,init,c['offset']))
            matched.append(path)
            rows.append(dict(init_time=str(init.date()),status='complete',reason=''))
    coverage=pd.DataFrame(rows)
    coverage.to_csv(c['base']/'coverage.csv',index=False)
    print(coverage.status.value_counts().to_string())
    if not matched:
        print('No complete cases yet. Inspect coverage.csv and retry missing sources.')
        return coverage
    # Regional Tmax cubes are small enough to concatenate in RAM (about 330 MB for 611 dates).
    loaded=[]
    for path in matched:
        with xr.open_dataset(path) as ds:
            loaded.append(ds.load())
    combined=xr.concat(loaded,dim='init_time',data_vars='all',coords='minimal',compat='equals',join='exact')
    combined.attrs.update(requested_start=str(c['start'].date()),requested_end=str(c['end'].date()),
                          requested_start_dates=len(dates(c)),complete_start_dates=len(matched),
                          coverage_report='coverage.csv; missing dates excluded, never filled')
    output=c['base']/'temperature_aligned_complete_cases.nc'
    atomic_save(combined,output)
    print(f'Saved {len(matched)} complete start dates: {output}')
    print('Use valid_date to split train/validation/test. Do not let target dates cross split boundaries.')
    return coverage
