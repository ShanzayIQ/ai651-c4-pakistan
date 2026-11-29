"""O1 scorecards: AIFS vs IFS daily rain over Pakistan, against ERA5 and IMERG.

    python rain/scripts/08_scorecards.py

Reads $C4_DATA/shared/rain_aligned_<region>.zarr (from 06_align.py) and writes to
results/rain/:
  o1_continuous.csv    n, mean, bias, MAE, RMSE, correlation (mm/day)
  o1_categorical.csv   hit rate, false alarm rate/ratio, frequency bias, CSI, SEDI
                       for daily rain >= 1, 10 and 25 mm
  o1_fss.csv           Fractions Skill Score, Pakistan only
  fig_o1_*.png         figures (see make_figures)
Every table has one row per model, observations, region, season, period and lead day.

Samples
  - Only start dates with both models (06_align.py), so AIFS and IFS see the same days.
  - By default ERA5 and IMERG are scored on the same days and points (--sample common),
    so a change in the ranking between them (H3) is not just a change in sample.
  - Seasons go by the valid date (the day being forecast); periods by the start date:
    before / from the IFS 50r1 + AIFS v2 upgrade (rainlib.UPGRADE_FIRST_RUN).
Regions are the Pakistan land mask (Natural Earth) and three latitude bands inside it.
They are placeholders until the shared masks in src/c4 exist.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from rainlib import UPGRADE_FIRST_RUN, season_of
from scorelib import (categorical_scores, contingency, continuous_from_sums, continuous_sums,
                      fractions, fss_from_sums, fss_sums)
from c4.paths import shared_dir

RESULTS = Path(__file__).resolve().parents[2] / "results" / "rain"
MODELS = {"aifs": "AIFS", "ifs_cf": "IFS"}
OBS = {"era5": "ERA5", "imerg": "IMERG"}
THRESHOLDS_MM = [1.0, 10.0, 25.0]
FSS_WINDOWS = [1, 5, 11]  # grid points; 0.25 deg ~ 25 km, so ~25, 125, 275 km
SEASONS = ["DJF", "MAM", "JJAS", "ON"]
BANDS = {"north": (32.0, 90.0), "central": (28.0, 32.0), "south": (-90.0, 28.0)}
KEYS = ["model", "obs", "region", "season", "period", "lead_day"]


def region_masks(lat: xr.DataArray, lon: xr.DataArray) -> dict[str, xr.DataArray]:
    """Pakistan land mask and latitude bands inside it (True inside)."""
    # conda on Windows does not always set GDAL_DATA, which regionmask's reader wants
    os.environ.setdefault("GDAL_DATA", str(Path(sys.prefix) / "Library" / "share" / "gdal"))
    import regionmask

    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    pakistan = countries.mask(lon, lat) == countries.map_keys("Pakistan")
    masks = {"pakistan": pakistan}
    for name, (south, north) in BANDS.items():
        masks[name] = pakistan & (lat >= south) & (lat < north)
    return masks


def samples(ds: xr.Dataset) -> list[tuple[str, str, xr.DataArray]]:
    """(season, period, mask over init_time x lead_day) for every row group."""
    valid = ds["valid_date"]
    season = xr.DataArray(season_of(valid.values.ravel()).reshape(valid.shape), dims=valid.dims)
    new = ds["init_time"] >= UPGRADE_FIRST_RUN
    every = xr.ones_like(valid, dtype=bool)
    out = [("all", "all", every)]
    out += [(s, "all", season == s) for s in SEASONS]
    out += [("all", "before-upgrade", every & ~new), ("all", "after-upgrade", every & new)]
    return out


def score_tables(ds: xr.Dataset, regions: dict, groups: list):
    """Sum over the map once per region, then pool the start dates of each group."""
    coslat = np.cos(np.deg2rad(ds["lat"]))
    space = ["lat", "lon"]
    cont, cat, fss_rows = [], [], []
    for model in MODELS:
        fc = ds[f"tp24_{model}"]
        for obs_name in OBS:
            if f"tp24_{obs_name}" not in ds:
                continue
            obs = ds[f"tp24_{obs_name}"]
            # FSS compares only points where both exist (IMERG lacks the box-edge cells)
            both = fc.notnull() & obs.notnull()
            fracs = {(t, n): (fractions(fc.fillna(0.0) >= t, n),
                              fractions(obs.fillna(0.0) >= t, n))
                     for t in THRESHOLDS_MM for n in FSS_WINDOWS}
            for region, mask in regions.items():
                w = mask * coslat
                c_sums = continuous_sums(fc, obs, space, weights=w)
                tables = {t: contingency(fc, obs, t, space, weights=w) for t in THRESHOLDS_MM}
                f_sums = {} if region != "pakistan" else {
                    k: fss_sums(pf, po, w * both, space) for k, (pf, po) in fracs.items()}
                for season, period, sample in groups:
                    key = dict(model=model, obs=obs_name, region=region, season=season,
                               period=period)
                    c = continuous_from_sums(c_sums.where(sample, 0), "init_time")
                    cont.append(c.to_dataframe().reset_index().assign(**key))
                    for t, table in tables.items():
                        s = categorical_scores(table.where(sample, 0).sum("init_time"))
                        cat.append(s.to_dataframe().reset_index().assign(threshold_mm=t, **key))
                    for (t, n), sums in f_sums.items():
                        f = fss_from_sums(sums.where(sample, 0), "init_time")
                        fss_rows.append(f.rename("fss").to_dataframe().reset_index()
                                        .assign(threshold_mm=t, window_km=25 * n, **key))
            print(f"  scored {MODELS[model]} vs {OBS[obs_name]}", flush=True)

    def tidy(frames, extra=()):
        df = pd.concat(frames, ignore_index=True)
        first = KEYS[:-1] + list(extra) + ["lead_day"]
        return df[first + [c for c in df.columns if c not in first]]

    return (tidy(cont), tidy(cat, ["threshold_mm"]),
            tidy(fss_rows, ["threshold_mm", "window_km"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--sample", choices=["common", "each"], default="common",
                        help="score ERA5 and IMERG on the same days/points, or each on all it has")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--figures-only", action="store_true",
                        help="redraw figures from the saved tables")
    args = parser.parse_args()

    if args.figures_only:
        from rainfigs import make_o1_figures
        ds = xr.open_zarr(shared_dir() / f"rain_aligned_{args.region}.zarr").load()
        tables = [pd.read_csv(RESULTS / f"o1_{k}.csv") for k in ("continuous", "categorical", "fss")]
        make_o1_figures(ds, region_masks(ds["lat"], ds["lon"]), *tables, RESULTS)
        return

    ds = xr.open_zarr(shared_dir() / f"rain_aligned_{args.region}.zarr").load()
    if args.sample == "common" and {"tp24_era5", "tp24_imerg"} <= set(ds):
        both = ds["tp24_era5"].notnull() & ds["tp24_imerg"].notnull()
        ds["tp24_era5"] = ds["tp24_era5"].where(both)
        ds["tp24_imerg"] = ds["tp24_imerg"].where(both)
    print(f"{ds.sizes['init_time']} start dates "
          f"({str(ds.init_time.values[0])[:10]} .. {str(ds.init_time.values[-1])[:10]}), "
          f"sample: {args.sample}")

    regions = region_masks(ds["lat"], ds["lon"])
    cont, cat, fss_table = score_tables(ds, regions, samples(ds))

    RESULTS.mkdir(parents=True, exist_ok=True)
    cont.to_csv(RESULTS / "o1_continuous.csv", index=False, float_format="%.4g")
    cat.to_csv(RESULTS / "o1_categorical.csv", index=False, float_format="%.4g")
    fss_table.to_csv(RESULTS / "o1_fss.csv", index=False, float_format="%.4g")
    print(f"tables -> {RESULTS}")

    if not args.no_figures:
        from rainfigs import make_o1_figures
        make_o1_figures(ds, regions, cont, cat, fss_table, RESULTS)


if __name__ == "__main__":
    main()
