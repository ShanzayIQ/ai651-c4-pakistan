"""O4 step 1: fit the two baselines on the training split and score them on the test split.

    python model/scripts/01_baselines.py            # rain, scored against ERA5
    python model/scripts/01_baselines.py --obs imerg   # same, scored against IMERG

Fits linear scaling, quantile mapping and seasonal quantile mapping of AIFS rain to ERA5
on Mar 2025 - Jan 2026 (see modeldata.py), applies them to the test split (Mar - Sep 2026), and scores raw AIFS,
raw IFS and the three corrected AIFS versions with the shared c4.metrics code:

  results/model/baselines_continuous.csv   bias, MAE, RMSE, correlation per lead day,
                                           region and period, with the change in RMSE
                                           versus raw AIFS and its 95% interval
  results/model/baselines_categorical.csv  hit rate ... SEDI at 1, 10, 25, 50 mm/day
  results/model/baselines_summary.csv      the same continuous scores averaged over lead days
                                           1-10, with the interval of that average
  results/model/fig_baselines_lead.png     RMSE and bias by lead day (Pakistan)

Periods: the whole test split, and start dates before / from the 13 May 2026 upgrade.
Intervals: 5-day moving-block bootstrap over start dates, the same draws for every
method, so differences are paired.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import LinearScaling, QuantileMapping  # noqa: E402
from modeldata import VARS, load_aligned, select, test_periods  # noqa: E402

from c4.masks import region_masks  # noqa: E402
from c4.metrics import (area_weights, block_bootstrap_indices, categorical_scores,  # noqa: E402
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


def corrected_forecasts(ds: xr.Dataset, obs_var: str, fit_on: xr.Dataset) -> dict[str, xr.DataArray]:
    v = VARS["rain"]
    t0 = time.time()
    ls = LinearScaling().fit(fit_on, v["aifs"], v["era5"])
    qm = QuantileMapping().fit(fit_on, v["aifs"], v["era5"])
    sqm = QuantileMapping(by_season=True, lead_window=1).fit(fit_on, v["aifs"], v["era5"])
    out = {
        "AIFS": ds[v["aifs"]],
        "IFS": ds[v["ifs"]],
        "AIFS + linear scaling": ls.apply(ds, v["aifs"]),
        "AIFS + quantile mapping": qm.apply(ds, v["aifs"]),
        "AIFS + seasonal QM": sqm.apply(ds, v["aifs"]),
    }
    print(f"  fitted and applied baselines in {time.time() - t0:.0f} s")
    # score every method on exactly the same cases
    common = ds[obs_var].notnull()
    for f in out.values():
        common = common & f.notnull()
    return {k: f.where(common) for k, f in out.items()}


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


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--obs", choices=["era5", "imerg"], default="era5",
                   help="observations to score against (fitting always uses ERA5)")
    p.add_argument("--data", default=None, help="path to the aligned zarr (default: $C4_DATA/shared)")
    p.add_argument("--out", default=str(RESULTS))
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("loading aligned rain ...")
    ds = load_aligned("rain", a.data)
    train, test = select(ds, "train"), select(ds, "test")
    print(f"  train: {train.sizes['init_time']} start dates, test: {test.sizes['init_time']}")

    obs_var = VARS["rain"][a.obs]
    methods = corrected_forecasts(test, obs_var, fit_on=train)
    weights = region_weights(test)
    cont, cat, summary = score(methods, test[obs_var].where(methods["AIFS"].notnull()), weights,
                               test_periods(test))

    suffix = "" if a.obs == "era5" else f"_vs_{a.obs}"
    cont.to_csv(out / f"baselines_continuous{suffix}.csv", index=False)
    cat.to_csv(out / f"baselines_categorical{suffix}.csv", index=False)
    summary.to_csv(out / f"baselines_summary{suffix}.csv", index=False)
    figure(cont, out / f"fig_baselines_lead{suffix}.png", a.obs.upper())

    show = summary[summary.region == "pakistan"].set_index(["period", "method"])
    print(f"\nPakistan, test split, mean over lead days 1-10 (vs {a.obs.upper()}),")
    print("with the 95% interval of the RMSE change for that 10-day mean:")
    print(show[["rmse", "bias", "rmse_minus_aifs", "rmse_minus_aifs_lo", "rmse_minus_aifs_hi"]]
          .round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
