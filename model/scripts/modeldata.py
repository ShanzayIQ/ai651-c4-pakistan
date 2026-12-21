"""Data for the correction model (O4): load the aligned files and split them.

Split (from the proposal), by forecast start date:
    train  2025-03-01 .. 2026-01-31
    val    2026-02-01 .. 2026-02-28
    test   2026-03-01 .. 2026-09-30
A forecast case (start date, lead day) is kept in a split only if its valid date also
falls inside that split, so no day is used for training and then scored again in
validation or test (a start on 28 Jan has lead days that verify in February).

Validation for the U-Net (`select_blocked`): February alone is one of the driest months, so
early stopping on it rewards removing drizzle and says nothing about monsoon rain. Instead,
Mar 2025 - Feb 2026 is cut into 14-day blocks by start date and every fifth block is held
out for validation: 29 Mar - 11 Apr, 7 - 20 Jun, 16 - 29 Aug, 25 Oct - 7 Nov 2025 and
3 - 16 Jan 2026, one in each kind of weather. As above, no observed day is used by both:
a validation case must verify inside its own block, and a training case must not verify
inside any validation block. The test split is unchanged.

ECMWF upgraded both models on 13 May 2026 (AIFS Single v2, IFS Cycle 50r1). Training is
all before it, the test period mostly after it, so test scores are also reported
separately for start dates before and from that day (`test_periods`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from pathlib import Path

from c4.paths import shared_dir

SPLITS = {
    "train": ("2025-03-01", "2026-01-31"),
    "val": ("2026-02-01", "2026-02-28"),
    "test": ("2026-03-01", "2026-09-30"),
}
UPGRADE_FIRST_RUN = np.datetime64("2026-05-13")  # same date as rain/scripts/rainlib.py

# Aligned files in $C4_DATA/shared/ (the first name found is used)
FILES = {
    "rain": ["rain_aligned_pakistan.zarr"],
    "temperature": ["temperature_aligned_pakistan.nc", "temperature_aligned_complete_cases.nc",
                    "temperature_aligned_pakistan.zarr"],
}
VARS = {
    "rain": {"aifs": "tp24_aifs", "ifs": "tp24_ifs_cf", "era5": "tp24_era5", "imerg": "tp24_imerg"},
    "temperature": {"aifs": "tmax_aifs", "ifs": "tmax_ifs_cf", "era5": "tmax_era5"},
}
UNITS = {"rain": "mm / 24 h", "temperature": "\u00b0C"}


def find_aligned(variable: str = "rain", path=None) -> Path:
    if path:
        return Path(path)
    for name in FILES[variable]:
        p = shared_dir() / name
        if p.exists():
            return p
    raise SystemExit(f"no aligned {variable} file in {shared_dir()}: expected one of {FILES[variable]}")


def load_aligned(variable: str = "rain", path=None) -> xr.Dataset:
    """The aligned file for a variable (Zarr or NetCDF), in memory, in the agreed layout:
    dims (init_time, lead_day, lat, lon), latitude ascending, a valid_date coordinate."""
    p = find_aligned(variable, path)
    ds = xr.open_zarr(p) if (p.suffix == ".zarr" or p.is_dir()) else xr.open_dataset(p)
    return standardise(ds.load())


def standardise(ds: xr.Dataset) -> xr.Dataset:
    """Accept latitude/longitude names, descending latitude and a missing valid_date."""
    ds = ds.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in ds.dims or k in ds.coords})
    if ds["lat"].values[0] > ds["lat"].values[-1]:
        ds = ds.sortby("lat")
    if "valid_date" not in ds.coords and "valid_date" not in ds:
        # lead_day k covers day k counted from the start date (lead day 1 = start date)
        offset = (ds["lead_day"].astype("int64") - 1).astype("timedelta64[D]")
        ds = ds.assign_coords(valid_date=ds["init_time"] + offset)
    elif "valid_date" in ds.data_vars:
        ds = ds.set_coords("valid_date")
    return ds


def season_of(dates) -> np.ndarray:
    """DJF, MAM, JJAS, ON by month, as in the rain scorecards."""
    month = pd.DatetimeIndex(np.asarray(dates).ravel()).month
    out = np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
                     np.isin(month, [6, 7, 8, 9])], ["DJF", "MAM", "JJAS"], "ON")
    return out.reshape(np.shape(dates))


def season_grid(ds: xr.Dataset) -> xr.DataArray:
    """Season of the valid date for every (init_time, lead_day)."""
    v = ds["valid_date"]
    return xr.DataArray(season_of(v.values), dims=v.dims, coords=v.coords)


def split_mask(ds: xr.Dataset, name: str) -> xr.DataArray:
    """True for (init_time, lead_day) cases whose start AND valid date lie in the split."""
    start, end = (np.datetime64(d) for d in SPLITS[name])
    end = end + np.timedelta64(1, "D")  # end date inclusive
    init_ok = (ds["init_time"] >= start) & (ds["init_time"] < end)
    valid_ok = (ds["valid_date"] >= start) & (ds["valid_date"] < end)
    return init_ok & valid_ok


def select(ds: xr.Dataset, name: str) -> xr.Dataset:
    """The split's start dates, with cases outside the split set to NaN."""
    return _apply(ds, split_mask(ds, name))


def _apply(ds: xr.Dataset, m: xr.DataArray) -> xr.Dataset:
    keep = m.any("lead_day")
    sub = ds.sel(init_time=ds["init_time"][keep.values])
    m = m.sel(init_time=sub["init_time"])
    data = [v for v in sub.data_vars if {"init_time", "lead_day"} <= set(sub[v].dims)]
    for v in data:
        sub[v] = sub[v].where(m)
    return sub


POOL = ("2025-03-01", "2026-02-28")   # training + validation for select_blocked
BLOCK_DAYS, EVERY, OFFSET = 14, 5, 2


def _block(dates) -> np.ndarray:
    days = (np.asarray(dates, dtype="datetime64[D]") - np.datetime64(POOL[0])).astype(int)
    return np.floor_divide(days, BLOCK_DAYS)


def blocked_mask(ds: xr.Dataset, name: str) -> xr.DataArray:
    """True for (init_time, lead_day) cases in the blocked train or val split."""
    if name == "test":
        return split_mask(ds, "test")
    start, end = np.datetime64(POOL[0]), np.datetime64(POOL[1]) + np.timedelta64(1, "D")
    init = ds["init_time"].broadcast_like(ds["valid_date"])
    valid = ds["valid_date"]
    in_pool = (init >= start) & (init < end) & (valid >= start) & (valid < end)
    bi = xr.apply_ufunc(_block, init)
    bv = xr.apply_ufunc(_block, valid)
    is_val = lambda b: (b % EVERY) == OFFSET  # noqa: E731
    if name == "val":
        return in_pool & is_val(bi) & (bv == bi)
    if name == "train":
        return in_pool & ~is_val(bi) & ~is_val(bv)
    raise ValueError(name)


def select_blocked(ds: xr.Dataset, name: str) -> xr.Dataset:
    """Like `select`, but with the 14-day block validation described above."""
    return _apply(ds, blocked_mask(ds, name))


def test_periods(ds_test: xr.Dataset) -> dict[str, xr.DataArray]:
    """Start-date masks over the test split: all, before and after the 13 May 2026 upgrade."""
    t = ds_test["init_time"]
    return {"all": xr.ones_like(t, dtype=bool),
            "before-upgrade": t < UPGRADE_FIRST_RUN,
            "after-upgrade": t >= UPGRADE_FIRST_RUN}
