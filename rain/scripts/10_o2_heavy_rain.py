"""O2: heavy-rain event scores for AIFS and IFS, with 95% confidence intervals.

    python rain/scripts/10_o2_heavy_rain.py

Events at each grid point and day:
  p95    above the wet-day 95th percentile (07_heavy_rain_labels.py). Uses the ERA5
         1991-2020 thresholds when they exist, otherwise the provisional ones
  25mm, 50mm  fixed amounts, as a check that does not depend on the thresholds
The same ERA5 thresholds are used when verifying against IMERG.

Scores: base rate, hit rate, false alarm ratio, frequency bias, CSI and SEDI (stays
fair for rare events), pooled over the region's grid points (cos-latitude weighted)
and start dates, per lead day. 95% intervals: 5-day moving-block bootstrap over start
dates (1000 draws), paired between AIFS and IFS.

Writes results/rain/o2_heavy_rain.csv (one row per obs, region, season, event,
lead day, score and model, where model "aifs-ifs" is the difference) and
fig_o2_heavy_rain_*.png.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from rainverify import RESULTS, load_aligned, obs_names, region_masks, samples
from scorelib import block_bootstrap_indices, categorical_scores, contingency, interval, \
    resample_sums
from c4.paths import CLIM_END_YEAR, CLIM_START_YEAR, shared_dir

SCORES = ["base_rate", "hit_rate", "far", "freq_bias", "csi", "sedi"]
FIXED_MM = {"25mm": 25.0, "50mm": 50.0}


def load_thresholds(region: str) -> tuple[xr.DataArray, str]:
    for period in (f"{CLIM_START_YEAR}-{CLIM_END_YEAR}", "provisional"):
        path = shared_dir() / f"tp24_p95wet_era5_{region}_{period}.nc"
        if path.exists():
            with xr.open_dataarray(path) as da:
                return da.load(), period
    raise SystemExit("no thresholds: run 07_heavy_rain_labels.py (or with --provisional)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--block", type=int, default=5)
    args = parser.parse_args()

    ds = load_aligned(args.region, "common")
    p95, period = load_thresholds(args.region)
    events = {"p95": p95, **FIXED_MM}
    obs_list = obs_names(ds)
    regions = region_masks(ds["lat"], ds["lon"])
    groups = samples(ds, seasons=["JJAS"], periods=False)
    idx = block_bootstrap_indices(ds.sizes["init_time"], args.block, args.n_boot)
    coslat = np.cos(np.deg2rad(ds["lat"]))
    print(f"{ds.sizes['init_time']} start dates, thresholds: {period}, obs: {obs_list}")

    rows = []
    for region, mask in regions.items():
        w = mask * coslat
        for obs in obs_list:
            for event, thr in events.items():
                w_event = w * thr.notnull() if isinstance(thr, xr.DataArray) else w
                tables = {m: contingency(ds[f"tp24_{m}"], ds[f"tp24_{obs}"], thr,
                                         ["lat", "lon"], weights=w_event)
                          for m in ("aifs", "ifs_cf")}
                for season, _, sample in groups:
                    point, boot = {}, {}
                    for m, t in tables.items():
                        t = t.where(sample, 0)
                        point[m] = categorical_scores(t.sum("init_time"))
                        boot[m] = categorical_scores(resample_sums(t, idx))
                    point["aifs-ifs"] = point["aifs"] - point["ifs_cf"]
                    boot["aifs-ifs"] = boot["aifs"] - boot["ifs_cf"]
                    for m in point:
                        for score in SCORES:
                            if m == "aifs-ifs" and score == "base_rate":
                                continue
                            ci = interval(boot[m][score])
                            rows.append(pd.DataFrame({
                                "lead_day": point[m].lead_day.values,
                                "value": point[m][score].values,
                                "lo": ci.lo.values, "hi": ci.hi.values,
                            }).assign(obs=obs, region=region, season=season, event=event,
                                      score=score, model=m.replace("ifs_cf", "ifs")))
        print(f"  {region} done", flush=True)

    table = pd.concat(rows, ignore_index=True)
    first = ["obs", "region", "season", "event", "score", "model", "lead_day"]
    table = table[first + [c for c in table.columns if c not in first]]
    table.attrs["thresholds"] = period
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "o2_heavy_rain.csv", index=False, float_format="%.4g")
    print(f"table -> {RESULTS / 'o2_heavy_rain.csv'}")

    from rainfigs import o2_figure
    for season in ("all", "JJAS"):
        out = RESULTS / f"fig_o2_heavy_rain_{season.lower()}.png"
        o2_figure(table, out, season=season, thresholds=period)
    print(f"figures -> {RESULTS}")


if __name__ == "__main__":
    main()
