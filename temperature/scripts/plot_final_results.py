"""Regenerate report figures from the final shared-mask CSVs (no raw data required)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
COLORS = {"AIFS": "#087F8C", "IFS control": "#D16A37", "Persistence": "#71717A", "Climatology": "#7253A2"}
LABELS = {"pakistan":"Pakistan","indus_plains":"Indus Plains","coastal_sindh":"Coastal Sindh","balochistan":"Balochistan","northern_mountains":"Northern Mountains"}
REGIONS = list(LABELS)
plt.rcParams.update({"figure.dpi":130,"savefig.dpi":180,"font.size":11,"axes.titlesize":12,"axes.labelsize":11,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"grid.alpha":.22})

def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def model_lines(ax, frame, metric, group_col="lead_day"):
    for model in frame.model.unique():
        f=frame[frame.model==model].sort_values(group_col)
        ax.plot(f[group_col],f[metric], marker="o", ms=4, lw=2,
                color=COLORS[model],label=model)
    ax.grid(axis="y")
    ax.set_xticks(sorted(frame[group_col].unique()))

def horizontal_labels(ax, bars):
    ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)

raw=pd.read_csv(RES/"regional_forecast_scores.csv")
test=raw[raw.group=="test"]
nat=test[test.region=="pakistan"]
fig, axs=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
for ax,metric,title in zip(axs,["RMSE_C","bias_C"],["Root mean squared error","Signed bias"]):
    model_lines(ax,nat,metric)
    ax.set(title=title,xlabel="Forecast lead day",ylabel="Temperature error (°C)")
    if metric=="bias_C":ax.axhline(0,color="black",lw=.8)
axs[0].legend()
fig.suptitle("National test forecast verification · 1,306 grid cells, 214 cases per lead",fontsize=14)
save(fig,"national_forecast_scores.png")

fig, axs=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
for ax,region in zip(axs.flat,REGIONS[1:]):
    model_lines(ax,test[test.region==region],"RMSE_C")
    n=int(test[test.region==region].grid_cells.iloc[0])
    ax.set(title=f"{LABELS[region]} ({n} cells)",xlabel="Lead day",ylabel="RMSE (°C)")
axs.flat[0].legend()
fig.suptitle("Regional test RMSE · AIFS versus IFS control",fontsize=15)
save(fig,"regional_rmse_by_lead.png")

first=test[test.lead_day==1].pivot(index="region",columns="model",values="RMSE_C").loc[REGIONS]
fig,ax=plt.subplots(figsize=(10,4.8),layout="constrained")
x=np.arange(len(REGIONS)); width=.36
for j,model in enumerate(["AIFS","IFS control"]):
    bars=ax.bar(x+(j-.5)*width,first[model],width,label=model,color=COLORS[model])
    horizontal_labels(ax,bars)
ax.set_xticks(x,[LABELS[r].replace(" ","\n",1) if r in ("northern_mountains","coastal_sindh","indus_plains") else LABELS[r] for r in REGIONS])
ax.set(title="Regional test RMSE at lead day 1",ylabel="RMSE (°C)")
ax.set_ylim(0,float(first.max().max())*1.17)
ax.legend();ax.grid(axis="y")
save(fig,"regional_day1_rmse.png")

boot=pd.read_csv(RES/"regional_bootstrap_5day.csv")
fig, ax=plt.subplots(figsize=(9,4.5),layout="constrained")
b=boot[boot.region=="pakistan"].sort_values("lead_day")
v=b.RMSE_AIFS_minus_IFS_C.to_numpy()
ax.errorbar(b.lead_day,v,yerr=np.vstack((v-b.lower_95_C,b.upper_95_C-v)),fmt="o-",capsize=4,lw=1.7,color=COLORS["AIFS"])
ax.axhline(0,ls="--",color="#555555",lw=1)
ax.set(title="National paired 5-day block bootstrap",xlabel="Forecast lead day",ylabel="RMSE difference: AIFS − IFS (°C)",xticks=range(1,11))
ax.text(.02,.88,"95% intervals · 1,000 replicates · negative favours AIFS",transform=ax.transAxes,va="top",fontsize=10)
ax.grid(axis="y")
save(fig,"national_bootstrap_5day.png")

base=pd.read_csv(RES/"regional_baseline_scores.csv")
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
for ax,g,title in zip(axs,["test","test_AMJ"],["March–September 2026 test (214 cases/lead)","April–June 2026 test (91 cases/lead)"]):
    f=base[(base.region=="pakistan")&(base.group==g)]
    model_lines(ax,f,"RMSE_C");ax.set(title=title,xlabel="Forecast lead day",ylabel="RMSE (°C)")
    ax.legend(fontsize=9)
fig.suptitle("National forecast skill against persistence and climatology",fontsize=14)
save(fig,"national_baselines.png")

gap=pd.read_csv(RES/"regional_sampling_gap_overall.csv").set_index("region").loc[REGIONS]
season=pd.read_csv(RES/"regional_sampling_gap_by_season.csv")
season=season[season.region=="pakistan"].set_index("season").loc[["DJF","AMJ","JAS","Other"]]
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
for ax,frame,labels,title in [(axs[0],gap,[LABELS[r] for r in REGIONS],"Regional mean (647 days each)"),(axs[1],season,list(season.index),"Pakistan mean by season")]:
    bars=ax.barh(labels,frame["mean"],color="#328C91")
    ax.invert_yaxis();horizontal_labels(ax,bars)
    ax.set(title=title,xlabel="Hourly minus four-sample Tmax (°C)")
    ax.set_xlim(0,float(frame["mean"].max())*1.19);ax.grid(axis="x")
fig.suptitle("ERA5 temporal-sampling gap",fontsize=15)
save(fig,"era5_sampling_gap.png")

hw=pd.read_csv(RES/"regional_heatwave_3day_window_scores.csv")
fig,axs=plt.subplots(2,3,figsize=(13,7.5),layout="constrained",sharex=True,sharey=True)
for row,definition in enumerate(["p95","45C"]):
    f=hw[(hw.region=="pakistan")&(hw.group=="test")&(hw.definition==definition)]
    for j,metric in enumerate(["POD","FAR","CSI"]):
        ax=axs[row,j];model_lines(ax,f,metric,"window_start_lead")
        ax.set(title=f"{'Local P95' if row==0 else '≥45°C'} · {metric}",ylim=(0,1),ylabel=metric if j==0 else "")
        ax.set_xticks(range(1,9),[f"{i}–{i+2}" for i in range(1,9)],rotation=30)
        if row==1:ax.set_xlabel("Three-day lead window")
axs[0,0].legend(fontsize=9)
fig.suptitle("National held-out heatwave verification · 89 windows per lead window",fontsize=14)
save(fig,"national_heatwave_metrics.png")
print(f"Saved {len(list(FIG.glob('*.png')))} figures in {FIG}")
