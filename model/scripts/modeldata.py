"""Data for the correction model (O4): load the aligned files and split them.

Split (from the proposal), by forecast start date:
    train  2025-03-01 .. 2026-01-31
    val    2026-02-01 .. 2026-02-28
    test   2026-03-01 .. 2026-09-30
A forecast case (start date, lead day) is kept in a split only if its valid date also
falls inside that split, so no day is used for training and then scored again in
validation or test (a start on 28 Jan has lead days that verify in February).

ECMWF upgraded both models on 13 May 2026 (AIFS Single v2, IFS Cycle 50r1). Training is
all before it, the test period mostly after it, so test scores are also reported
separately for start dates before and from that day (`test_periods`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from c4.paths import shared_dir

SPLITS = {
    "train": ("2025-03-01", "2026-01-31"),
    "val": ("2026-02-01", "2026-02-28"),
    "test": ("2026-03-01", "2026-09-30"),
}
UPGRADE_FIRST_RUN = np.datetime64("2026-05-13")  # same date as rain/scripts/rainlib.py

FILES = {"rain": "rain_aligned_pakistan.zarr"}
VARS = {"rain": {"aifs": "tp24_aifs", "ifs": "tp24_ifs_cf", "era5": "tp24_era5", "imerg": "tp24_imerg"}}


def load_aligned(variable: str = "rain", path=None) -> xr.Dataset:
    """The aligned file for a variable, in memory (437 MB for rain)."""
    path = path or shared_dir() / FILES[variable]
    return xr.open_zarr(path).load()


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
    m = split_mask(ds, name)
    keep = m.any("lead_day")
    sub = ds.sel(init_time=ds["init_time"][keep.values])
    m = m.sel(init_time=sub["init_time"])
    data = [v for v in sub.data_vars if {"init_time", "lead_day"} <= set(sub[v].dims)]
    for v in data:
        sub[v] = sub[v].where(m)
    return sub


def test_periods(ds_test: xr.Dataset) -> dict[str, xr.DataArray]:
    """Start-date masks over the test split: all, before and after the 13 May 2026 upgrade."""
    t = ds_test["init_time"]
    return {"all": xr.ones_like(t, dtype=bool),
            "before-upgrade": t < UPGRADE_FIRST_RUN,
            "after-upgrade": t >= UPGRADE_FIRST_RUN}
