"""Daily (00-24 UTC) observed precipitation on the ERA5 0.25 degree grid.

    python rain/scripts/05_obs_daily.py

Writes to $C4_DATA/processed/:
  tp24_era5_<region>_1991-2020.zarr       climatology period
  tp24_era5_<region>_recent.zarr          Feb 2025 - Oct 2026
  tp24_imerg_<region>_recent.zarr         IMERG regridded (conservative) to ERA5
The IMERG store keeps a `run` coordinate ("final" / "late") for every day.
"""
from __future__ import annotations

import argparse

import pandas as pd
import xarray as xr

from rainlib import era5_hourly_to_daily, standardise_coords
from c4.paths import (CLIM_END_YEAR, CLIM_START_YEAR, FORECAST_END,
                      FORECAST_START, processed_dir, raw_dir)


def era5_daily(region: str, start: str, end: str) -> xr.DataArray:
    files = sorted(raw_dir("era5", region).glob("era5_tp_hourly_*.nc"))
    if not files:
        raise SystemExit("no ERA5 files: run 01_download_era5.py first")
    ds = xr.open_mfdataset(files, combine="by_coords")
    ds = ds.drop_vars(["number", "expver"], errors="ignore")
    daily = era5_hourly_to_daily(standardise_coords(ds["tp"]))
    return daily.sel(valid_date=slice(start, end)).astype("float32")


def imerg_daily(region: str, target: xr.DataArray) -> xr.DataArray:
    import xarray_regrid  # noqa: F401  (adds the .regrid accessor)

    folder = raw_dir("imerg", region)
    by_date = {}
    for run in ("late", "final"):  # final overwrites late for the same day
        for path in folder.glob(f"imerg_{run}_*.nc"):
            by_date[path.stem.split("_")[-1]] = (run, path)
    if not by_date:
        raise SystemExit("no IMERG files: run 02_download_imerg.py first")
    dates = sorted(by_date)
    ds = xr.open_mfdataset([by_date[d][1] for d in dates],
                           combine="nested", concat_dim="valid_date")
    ds = ds.assign_coords(run=("valid_date", [by_date[d][0] for d in dates]))
    regridded = ds.regrid.conservative(target.isel(valid_date=0, drop=True).to_dataset(),
                                       latitude_coord="lat")
    out = regridded["tp24"].astype("float32")
    out.attrs = {"units": "mm", "source": "IMERG V07 daily, conservative regrid to ERA5 0.25"}
    return out


def save(da: xr.DataArray, name: str):
    out = processed_dir() / name
    ds = da.to_dataset(name="tp24")
    for var in ds.variables.values():  # drop chunking inherited from the NetCDF files
        var.encoding.pop("chunks", None)
        var.encoding.pop("preferred_chunks", None)
    ds.chunk({"valid_date": 365, "lat": -1, "lon": -1}).to_zarr(out, mode="w")
    print(f"{da.sizes['valid_date']} days -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="pakistan")
    parser.add_argument("--skip-clim", action="store_true")
    parser.add_argument("--skip-imerg", action="store_true")
    args = parser.parse_args()
    r = args.region

    if not args.skip_clim:
        clim = era5_daily(r, f"{CLIM_START_YEAR}-01-01", f"{CLIM_END_YEAR}-12-31")
        save(clim, f"tp24_era5_{r}_{CLIM_START_YEAR}-{CLIM_END_YEAR}.zarr")

    recent = era5_daily(r, FORECAST_START, str(pd.Timestamp(FORECAST_END)
                                                + pd.Timedelta(days=9))[:10])
    save(recent, f"tp24_era5_{r}_recent.zarr")

    if not args.skip_imerg:
        imerg = imerg_daily(r, recent)
        save(imerg, f"tp24_imerg_{r}_recent.zarr")


if __name__ == "__main__":
    main()
