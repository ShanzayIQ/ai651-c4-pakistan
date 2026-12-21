"""Wet-day 95th percentile climatology and heavy-rain labels.

    python rain/scripts/07_heavy_rain_labels.py
    python rain/scripts/07_heavy_rain_labels.py --provisional

Threshold: per grid point, the 95th percentile of wet-day (>= 1 mm) daily totals
in ERA5 1991-2020 (the same idea as the ETCCDI R95p index).
A "heavy-rain day" at a grid point is a day above that threshold.
Points with fewer than MIN_WET_DAYS wet days get no threshold (NaN).

--provisional takes the thresholds from ERA5 of the verification period instead,
for use until the 1991-2020 download is done. They come from fewer years and from
the same days that are scored, so results with them are only a first look.

Writes:
  $C4_DATA/shared/tp24_p95wet_era5_<region>_<1991-2020|provisional>.nc    thresholds (mm)
  $C4_DATA/shared/rain_labels_<region>.zarr                 labels for forecasts and
        observations (1 = heavy, 0 = not, NaN = missing), same shape as
        rain_aligned_<region>.zarr
  results/rain/heavy_rain_event_counts.csv                  events per season
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

from rainlib import WET_DAY_MM, season_of, wet_day_percentile
from c4.paths import CLIM_END_YEAR, CLIM_START_YEAR, processed_dir, shared_dir

RESULTS = Path(__file__).resolve().parents[2] / "results" / "rain"
MIN_WET_DAYS = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--q", type=float, default=0.95)
    parser.add_argument("--provisional", action="store_true",
                        help="thresholds from ERA5 of the verification period (see above)")
    args = parser.parse_args()
    r = args.region
    if args.provisional:
        period, store = "provisional", processed_dir() / f"tp24_era5_{r}_recent.zarr"
    else:
        period = f"{CLIM_START_YEAR}-{CLIM_END_YEAR}"
        store = processed_dir() / f"tp24_era5_{r}_{period}.zarr"

    clim = xr.open_zarr(store)["tp24"].load()
    wet_days = (clim >= WET_DAY_MM).sum("valid_date")
    threshold = wet_day_percentile(clim, q=args.q).where(wet_days >= MIN_WET_DAYS).rename("p95wet")
    first, last = (str(v)[:10] for v in clim.valid_date.values[[0, -1]])
    threshold.attrs = {"units": "mm", "description":
                       f"{int(args.q * 100)}th percentile of wet-day (>=1 mm) totals, ERA5 "
                       f"{first} to {last} ({clim.sizes['valid_date']} days); NaN where fewer "
                       f"than {MIN_WET_DAYS} wet days"}
    threshold.to_netcdf(shared_dir() / f"tp24_p95wet_era5_{r}_{period}.nc")
    print(f"threshold from {clim.sizes['valid_date']} days ({first} .. {last}); "
          f"median {float(threshold.median()):.1f} mm, "
          f"{int(threshold.isnull().sum())} of {threshold.size} points without one")

    aligned = xr.open_zarr(shared_dir() / f"rain_aligned_{r}.zarr").load()
    labels = xr.Dataset({
        name.replace("tp24_", "heavy_"):
            (aligned[name] > threshold).where(aligned[name].notnull() & threshold.notnull())
        for name in aligned.data_vars
    })
    labels.attrs["threshold_file"] = f"tp24_p95wet_era5_{r}_{period}.nc"
    labels.attrs["provisional"] = int(args.provisional)
    labels.to_zarr(shared_dir() / f"rain_labels_{r}.zarr", mode="w")

    # Event counts: grid-point days above threshold, by season (lead day 1 = each date once)
    day1 = labels.sel(lead_day=1)
    seasons = season_of(day1["valid_date"].values)
    rows = []
    for obs in [v for v in ("heavy_era5", "heavy_imerg") if v in day1]:
        counts = day1[obs].sum(["lat", "lon"]).to_series()
        for season, n in counts.groupby(seasons).sum().items():
            rows.append({"observations": obs.replace("heavy_", ""), "season": season,
                         "grid_point_days": int(n)})
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "heavy_rain_event_counts.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
