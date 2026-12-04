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


def events_for(variable: str, train: xr.Dataset | None = None, obs_var: str | None = None) -> dict:
    """Event definitions for the categorical scores.

    rain:        >= 1, 10, 25, 50 mm/day (column threshold_mm); headline 25 and 50 mm.
    temperature: daily maximum >= 40 C, >= 45 C, and >= the grid point's own 95th percentile
                 of ERA5 daily maximum over the training split ("p95": its hottest 5% of
                 days). The proposal's 1991-2020 heatwave thresholds are not in the aligned
                 file, so the local threshold comes from the training period instead.
    """
    if variable == "rain":
        return {"thresholds": {t: t for t in THRESHOLDS}, "col": "threshold_mm",
                "headline": [25.0, 50.0], "title": "Heavy rain"}
    p95 = train[obs_var].quantile(0.95, dim=("init_time", "lead_day"), skipna=True).drop_vars("quantile")
    return {"thresholds": {"40C": 40.0, "45C": 45.0, "p95": p95}, "col": "threshold",
            "headline": ["40C", "45C", "p95"], "title": "Hot days (daily maximum)"}


def region_weights(ds: xr.Dataset) -> xr.DataArray:
    """cos(lat) x mask for Pakistan and the four sub-regions, stacked on a `region` dim."""
    masks = region_masks(ds["lat"], ds["lon"])
    w = [area_weights(ds["lat"], m).broadcast_like(m).expand_dims(region=[name])
         for name, m in masks.items()]
    return xr.concat(w, "region")


def score(methods, obs, weights, periods, events: dict | None = None, reference: str | None = None
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scores per lead day, region and period, with the RMSE change versus raw AIFS and its
    95% interval. With `reference` (another method's name, e.g. "AIFS + bias correction"),
    also the RMSE change versus that method (rmse_minus_ref, _lo, _hi), from the same draws."""
    events = events or events_for("rain")
    if reference is not None and reference not in methods:
        raise ValueError(f"reference {reference!r} is not among the scored methods")
    sums = {k: continuous_sums(f, obs, GRID, weights) for k, f in methods.items()}
    cont_rows, cat_rows, summary_rows = [], [], []
    for pname, pmask in periods.items():
        inits = pmask["init_time"][pmask.values]
        if inits.size < 10:
            continue
        idx = block_bootstrap_indices(inits.size, block=5, n_boot=N_BOOT)
        ref_boot = continuous_from_sums(resample_sums(sums["AIFS"].sel(init_time=inits), idx))
        if reference is not None:
            cmp = continuous_from_sums(sums[reference].sel(init_time=inits), "init_time")
            cmp_boot = continuous_from_sums(resample_sums(sums[reference].sel(init_time=inits), idx))
        for k, s in sums.items():
            s = s.sel(init_time=inits)
            est = continuous_from_sums(s, "init_time")
            boot = continuous_from_sums(resample_sums(s, idx))
            ci = interval(boot["rmse"] - ref_boot["rmse"])
            ref = continuous_from_sums(sums["AIFS"].sel(init_time=inits), "init_time")
            cols = {**{c: est[c] for c in ("n", "bias", "mae", "rmse", "corr")},
                    "rmse_minus_aifs": est["rmse"] - ref["rmse"],
                    "rmse_minus_aifs_lo": ci["lo"],
                    "rmse_minus_aifs_hi": ci["hi"]}
            if reference is not None:
                ci_r = interval(boot["rmse"] - cmp_boot["rmse"])
                cols.update({"rmse_minus_ref": est["rmse"] - cmp["rmse"],
                             "rmse_minus_ref_lo": ci_r["lo"], "rmse_minus_ref_hi": ci_r["hi"]})
            df = xr.Dataset(cols).to_dataframe().reset_index()
            df.insert(0, "period", pname)
            df.insert(0, "method", k)
            cont_rows.append(df)
            # the same numbers averaged over lead days 1-10, with the interval of that average
            # (each bootstrap draw is averaged over leads first, then the 95% range is taken)
            diff_mean = (boot["rmse"] - ref_boot["rmse"]).mean("lead_day")
            ci_mean = interval(diff_mean)
            cols = {"rmse": est["rmse"].mean("lead_day"),
                    "bias": est["bias"].mean("lead_day"),
                    "rmse_minus_aifs": (est["rmse"] - ref["rmse"]).mean("lead_day"),
                    "rmse_minus_aifs_lo": ci_mean["lo"],
                    "rmse_minus_aifs_hi": ci_mean["hi"]}
            if reference is not None:
                ci_rm = interval((boot["rmse"] - cmp_boot["rmse"]).mean("lead_day"))
                cols.update({"rmse_minus_ref": (est["rmse"] - cmp["rmse"]).mean("lead_day"),
                             "rmse_minus_ref_lo": ci_rm["lo"], "rmse_minus_ref_hi": ci_rm["hi"]})
            sm = xr.Dataset(cols).to_dataframe().reset_index()
            if reference is not None:
                sm.insert(0, "reference", reference)
            sm.insert(0, "period", pname)
            sm.insert(0, "method", k)
            summary_rows.append(sm)
        for k, f in methods.items():
            f, o = f.sel(init_time=inits), obs.sel(init_time=inits)
            for label, thr in events["thresholds"].items():
                t = contingency(f, o, thr, ("init_time",) + GRID, weights)
                sc = xr.merge([categorical_scores(t), t]).to_dataframe().reset_index()
                sc.insert(0, events["col"], label)
                sc.insert(0, "period", pname)
                sc.insert(0, "method", k)
                cat_rows.append(sc)
    keep = lambda d: d.drop(columns=[c for c in d.columns if c not in KEEP_COLS], errors="ignore")  # noqa: E731
    return (pd.concat(cont_rows, ignore_index=True), keep(pd.concat(cat_rows, ignore_index=True)),
            pd.concat(summary_rows, ignore_index=True))


KEEP_COLS = ["method", "period", "threshold_mm", "threshold", "region", "lead_day", "base_rate", "hit_rate",
             "false_alarm_rate", "far", "freq_bias", "csi", "sedi", "hits", "misses",
             "false_alarms", "correct_negatives"]


def figure(cont: pd.DataFrame, path: Path, obs_name: str, units: str = "mm / 24 h") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = cont[(cont.region == "pakistan") & (cont.period == "all")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, g in d.groupby("method", sort=False):
        ax[0].plot(g.lead_day, g.rmse, marker="o", label=k)
        ax[1].plot(g.lead_day, g.bias, marker="o", label=k)
    ax[0].set(title=f"RMSE vs {obs_name}, Pakistan, test Mar-Sep 2026", xlabel="lead day",
              ylabel=units)
    ax[1].set(title="Bias (forecast - observed)", xlabel="lead day", ylabel=units)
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


def print_summary(summary: pd.DataFrame, cat: pd.DataFrame, obs_name: str, events: dict | None = None) -> None:
    events = events or events_for("rain")
    show = summary[summary.region == "pakistan"].set_index(["period", "method"])
    print(f"\nPakistan, test split, mean over lead days 1-10 (vs {obs_name}),")
    print("with the 95% interval of the RMSE change for that 10-day mean:")
    print(show[["rmse", "bias", "rmse_minus_aifs", "rmse_minus_aifs_lo", "rmse_minus_aifs_hi"]]
          .round(3).to_string())
    col = events["col"]
    e = cat[(cat.region == "pakistan") & (cat.period == "all") & (cat[col].isin(events["headline"]))]
    print(f"\n{events['title']}, Pakistan, whole test split, mean over lead days 1-10:")
    print(e.groupby([col, "method"], sort=False)[["freq_bias", "hit_rate", "far", "sedi"]]
          .mean().round(3).to_string())
