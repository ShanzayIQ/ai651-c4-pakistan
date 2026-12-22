"""AIFS vs IFS differences with 95% confidence intervals, and H3.

    python rain/scripts/09_differences_h3.py

H3: does the AIFS vs IFS ranking change when rain is verified against IMERG
instead of ERA5? AIFS learned from ERA5, so ERA5 may flatter it.

Confidence intervals: 5-day moving-block bootstrap over start dates (1000 draws).
The same draws are used for both models and both observation sets, so every
difference is paired. ERA5 and IMERG are scored on the same days and points.

Writes to results/rain/:
  o1_differences.csv   per obs, region, season, period, lead day and score:
                       AIFS, IFS, difference, 95% interval, share of draws where AIFS wins
  h3_ranking.csv       the AIFS - IFS difference against ERA5 and against IMERG, and the
                       gap between them with its 95% interval
  fig_h3_*.png
Differences: RMSE and MAE in % of IFS, (AIFS - IFS) / IFS, so negative = AIFS better;
correlation and CSI as AIFS - IFS, so positive = AIFS better.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from rainverify import RESULTS, load_aligned, obs_names, region_masks, samples
from scorelib import (block_bootstrap_indices, categorical_scores, contingency,
                      continuous_from_sums, continuous_sums, interval, resample_sums)

CSI_MM = 10.0
# score -> (where it comes from, True if lower is better, relative difference?)
SCORES = {"rmse": ("cont", True, True), "mae": ("cont", True, True),
          "corr": ("cont", False, False), "csi10": ("cat", False, False)}


def scores_from(c_sums, t_sums) -> dict[str, xr.DataArray]:
    c = continuous_from_sums(c_sums)
    s = categorical_scores(t_sums)
    return {"rmse": c["rmse"], "mae": c["mae"], "corr": c["corr"], "csi10": s["csi"]}


def difference(a, b, relative):
    return 100 * (a - b) / b if relative else a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--block", type=int, default=5)
    args = parser.parse_args()

    ds = load_aligned(args.region, "common")
    obs_list = obs_names(ds)
    regions = region_masks(ds["lat"], ds["lon"])
    groups = samples(ds, seasons=["JJAS"])
    idx = block_bootstrap_indices(ds.sizes["init_time"], args.block, args.n_boot)
    coslat = np.cos(np.deg2rad(ds["lat"]))
    print(f"{ds.sizes['init_time']} start dates, observations: {obs_list}, "
          f"{args.n_boot} draws of {args.block}-day blocks")

    rows, h3_rows = [], []
    for region, mask in regions.items():
        w = mask * coslat
        sums = {}  # (model, obs) -> per start date and lead day, summed over the map
        for model in ("aifs", "ifs_cf"):
            for obs in obs_list:
                fc, ob = ds[f"tp24_{model}"], ds[f"tp24_{obs}"]
                sums[model, obs] = (continuous_sums(fc, ob, ["lat", "lon"], weights=w),
                                    contingency(fc, ob, CSI_MM, ["lat", "lon"], weights=w))
        for season, period, sample in groups:
            key = dict(region=region, season=season, period=period)
            point, boot = {}, {}
            for (model, obs), (c, t) in sums.items():
                c, t = c.where(sample, 0), t.where(sample, 0)
                point[model, obs] = scores_from(c.sum("init_time"), t.sum("init_time"))
                boot[model, obs] = scores_from(resample_sums(c, idx), resample_sums(t, idx))
            diffs = {}
            for obs in obs_list:
                for score, (_, lower_better, rel) in SCORES.items():
                    a, b = point["aifs", obs][score], point["ifs_cf", obs][score]
                    d = difference(a, b, rel)
                    db = difference(boot["aifs", obs][score], boot["ifs_cf", obs][score], rel)
                    diffs[obs, score] = (d, db)
                    ci = interval(db)
                    wins = ((db < 0) if lower_better else (db > 0)).mean("boot")
                    rows.append(pd.DataFrame({
                        "lead_day": a.lead_day.values, "aifs": a.values, "ifs": b.values,
                        "diff": d.values, "lo": ci.lo.values, "hi": ci.hi.values,
                        "share_aifs_better": wins.values}).assign(obs=obs, score=score, **key))
            if {"era5", "imerg"} <= set(obs_list):
                for score in SCORES:
                    (de, dbe), (di, dbi) = diffs["era5", score], diffs["imerg", score]
                    gap = interval(dbi - dbe)
                    h3_rows.append(pd.DataFrame({
                        "lead_day": de.lead_day.values, "diff_era5": de.values,
                        "diff_imerg": di.values, "gap": (di - de).values,
                        "gap_lo": gap.lo.values, "gap_hi": gap.hi.values}).assign(score=score, **key))
        print(f"  {region} done", flush=True)

    first = ["obs", "region", "season", "period", "score", "lead_day"]
    table = pd.concat(rows, ignore_index=True)
    table = table[first + [c for c in table.columns if c not in first]]
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "o1_differences.csv", index=False, float_format="%.4g")
    if h3_rows:
        h3 = pd.concat(h3_rows, ignore_index=True)
        h3 = h3[first[1:] + [c for c in h3.columns if c not in first]]
        h3.to_csv(RESULTS / "h3_ranking.csv", index=False, float_format="%.4g")
    print(f"tables -> {RESULTS}")

    from rainfigs import difference_figure
    difference_figure(table, RESULTS / "fig_h3_aifs_minus_ifs.png")
    print(f"figure -> {RESULTS / 'fig_h3_aifs_minus_ifs.png'}")


if __name__ == "__main__":
    main()
