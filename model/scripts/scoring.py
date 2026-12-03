"""Scoring shared by the model scripts (baselines, U-Net, graph network).

Every method is scored on the same cases, regions, periods and bootstrap draws with the
shared c4.metrics code, so results from different scripts can be compared directly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import xarray as xr

from c4.masks import region_masks
from c4.metrics import (area_weights, block_bootstrap_indices, categorical_scores,
                        contingency, continuous_from_sums, continuous_sums, interval,
                        resample_sums)

RESULTS = Path(__file__).resolve().parents[2] / "results" / "model"
GRID = ("lat", "lon")
THRESHOLDS = [1.0, 10.0, 25.0, 50.0]
N_BOOT = 1000


def region_weights(ds: xr.Dataset) -> xr.DataArray:
    """cos(lat) x mask for Pakistan and the four sub-regions, stacked on a `region` dim."""
    masks = region_masks(ds["lat"], ds["lon"])
    w = [area_weights(ds["lat"], m).broadcast_like(m).expand_dims(region=[name])
         for name, m in masks.items()]
    return xr.concat(w, "region")


def score(methods, obs, weights, periods) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sums = {k: continuous_sums(f, obs, GRID, weights) for k, f in methods.items()}
    cont_rows, cat_rows, summary_rows = [], [], []
    for pname, pmask in periods.items():
        inits = pmask["init_time"][pmask.values]
        if inits.size < 10:
            continue
        idx = block_bootstrap_indices(inits.size, block=5, n_boot=N_BOOT)
        ref_boot = continuous_from_sums(resample_sums(sums["AIFS"].sel(init_time=inits), idx))
        for k, s in sums.items():
            s = s.sel(init_time=inits)
            est = continuous_from_sums(s, "init_time")
            boot = continuous_from_sums(resample_sums(s, idx))
            ci = interval(boot["rmse"] - ref_boot["rmse"])
            ref = continuous_from_sums(sums["AIFS"].sel(init_time=inits), "init_time")
            df = xr.Dataset({**{c: est[c] for c in ("n", "bias", "mae", "rmse", "corr")},
                             "rmse_minus_aifs": est["rmse"] - ref["rmse"],
                             "rmse_minus_aifs_lo": ci["lo"],
                             "rmse_minus_aifs_hi": ci["hi"]}).to_dataframe().reset_index()
            df.insert(0, "period", pname)
            df.insert(0, "method", k)
            cont_rows.append(df)
            # the same numbers averaged over lead days 1-10, with the interval of that average
            # (each bootstrap draw is averaged over leads first, then the 95% range is taken)
            diff_mean = (boot["rmse"] - ref_boot["rmse"]).mean("lead_day")
            ci_mean = interval(diff_mean)
            sm = xr.Dataset({"rmse": est["rmse"].mean("lead_day"),
                             "bias": est["bias"].mean("lead_day"),
                             "rmse_minus_aifs": (est["rmse"] - ref["rmse"]).mean("lead_day"),
                             "rmse_minus_aifs_lo": ci_mean["lo"],
                             "rmse_minus_aifs_hi": ci_mean["hi"]}).to_dataframe().reset_index()
            sm.insert(0, "period", pname)
            sm.insert(0, "method", k)
            summary_rows.append(sm)
        for k, f in methods.items():
            f, o = f.sel(init_time=inits), obs.sel(init_time=inits)
            for thr in THRESHOLDS:
                t = contingency(f, o, thr, ("init_time",) + GRID, weights)
                sc = xr.merge([categorical_scores(t), t]).to_dataframe().reset_index()
                sc.insert(0, "threshold_mm", thr)
                sc.insert(0, "period", pname)
                sc.insert(0, "method", k)
                cat_rows.append(sc)
    keep = lambda d: d.drop(columns=[c for c in d.columns if c not in KEEP_COLS], errors="ignore")  # noqa: E731
    return (pd.concat(cont_rows, ignore_index=True), keep(pd.concat(cat_rows, ignore_index=True)),
            pd.concat(summary_rows, ignore_index=True))


KEEP_COLS = ["method", "period", "threshold_mm", "region", "lead_day", "base_rate", "hit_rate",
             "false_alarm_rate", "far", "freq_bias", "csi", "sedi", "hits", "misses",
             "false_alarms", "correct_negatives"]


def figure(cont: pd.DataFrame, path: Path, obs_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = cont[(cont.region == "pakistan") & (cont.period == "all")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, g in d.groupby("method", sort=False):
        ax[0].plot(g.lead_day, g.rmse, marker="o", label=k)
        ax[1].plot(g.lead_day, g.bias, marker="o", label=k)
    ax[0].set(title=f"RMSE vs {obs_name}, Pakistan, test Mar-Sep 2026", xlabel="lead day",
              ylabel="mm / 24 h")
    ax[1].set(title="Bias (forecast - observed)", xlabel="lead day", ylabel="mm / 24 h")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def common_cases(methods: dict[str, xr.DataArray], obs: xr.DataArray) -> dict[str, xr.DataArray]:
    """Keep only the cases every method and the observations have, so all are scored alike."""
    common = obs.notnull()
    for f in methods.values():
        common = common & f.notnull()
    return {k: f.where(common) for k, f in methods.items()}


def print_summary(summary: pd.DataFrame, cat: pd.DataFrame, obs_name: str) -> None:
    show = summary[summary.region == "pakistan"].set_index(["period", "method"])
    print(f"\nPakistan, test split, mean over lead days 1-10 (vs {obs_name}),")
    print("with the 95% interval of the RMSE change for that 10-day mean:")
    print(show[["rmse", "bias", "rmse_minus_aifs", "rmse_minus_aifs_lo", "rmse_minus_aifs_hi"]]
          .round(3).to_string())
    e = cat[(cat.region == "pakistan") & (cat.period == "all") & (cat.threshold_mm.isin([25.0, 50.0]))]
    print("\nHeavy rain, Pakistan, whole test split, mean over lead days 1-10:")
    print(e.groupby(["threshold_mm", "method"], sort=False)[["freq_bias", "hit_rate", "far", "sedi"]]
          .mean().round(3).to_string())
