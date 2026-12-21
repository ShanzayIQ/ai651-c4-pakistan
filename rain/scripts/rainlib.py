"""Small helpers shared by the rain scripts.

Kept free of download code so they can be tested on fake data
(see rain/tests/test_rainlib.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Let scripts run even if `pip install -e .` was skipped
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from c4.paths import REGIONS  # noqa: E402

WET_DAY_MM = 1.0  # a day with >= 1 mm counts as wet

# IFS Cycle 50r1 and AIFS Single v2 went live on 12 May 2026 (from the 06 UTC run),
# so the first 00 UTC run of the new models is 13 May 2026.
UPGRADE_FIRST_RUN = pd.Timestamp("2026-05-13")


def standardise_coords(ds: xr.Dataset | xr.DataArray):
    """Rename to lat/lon, put longitude in -180..180 and sort latitude ascending."""
    rename = {}
    for old, new in (("latitude", "lat"), ("longitude", "lon")):
        if old in ds.coords:
            rename[old] = new
    if rename:
        ds = ds.rename(rename)
    if float(ds["lon"].max()) > 180:
        ds = ds.assign_coords(lon=((ds["lon"] + 180) % 360) - 180)
    return ds.sortby("lon").sortby("lat")


def crop(ds, region: str = "pakistan"):
    """Cut a dataset down to a named box from c4.paths.REGIONS."""
    south, north, west, east = REGIONS[region]
    ds = standardise_coords(ds)
    return ds.sel(lat=slice(south, north), lon=slice(west, east))


def cds_area(region: str = "pakistan") -> list[float]:
    """Box in the order the CDS API wants: [north, west, south, east]."""
    south, north, west, east = REGIONS[region]
    return [north, west, south, east]


def era5_hourly_to_daily(tp_hourly: xr.DataArray) -> xr.DataArray:
    """ERA5 hourly precipitation (m) -> 00-24 UTC daily totals (mm).

    Each ERA5 hourly value covers the hour *before* its time stamp, so the
    total for day D is the sum of values stamped 01:00 on D ... 00:00 on D+1.
    Shifting the stamps back by one hour puts every value in the right day.
    Days without all 24 hours are dropped.
    """
    time_dim = "valid_time" if "valid_time" in tp_hourly.dims else "time"
    shifted = tp_hourly.assign_coords(
        {time_dim: tp_hourly[time_dim] - np.timedelta64(1, "h")}
    )
    grouped = shifted.resample({time_dim: "1D"})
    total = grouped.sum() * 1000.0
    count = grouped.count()
    total = total.where(count == 24).dropna(time_dim, how="all")
    total = total.rename({time_dim: "valid_date"})
    total.attrs = {"units": "mm", "long_name": "24 h precipitation, 00-24 UTC"}
    return total.rename("tp24")


def forecast_accum_to_daily(tp_accum: xr.DataArray, step_dim: str = "step") -> xr.DataArray:
    """Forecast precipitation accumulated since start (m) -> 24 h totals (mm).

    Input must hold steps 24 h, 48 h, ..., 240 h. Output has `lead_day` 1..10,
    where lead_day k covers hours 24(k-1)..24k after the start.
    """
    steps_h = (tp_accum[step_dim] / np.timedelta64(1, "h")).astype(int).values \
        if np.issubdtype(tp_accum[step_dim].dtype, np.timedelta64) \
        else np.asarray(tp_accum[step_dim].values, dtype=int)
    tp = tp_accum.assign_coords({step_dim: steps_h}).sortby(step_dim)
    tp = tp.sel({step_dim: [s for s in tp[step_dim].values if s % 24 == 0 and s > 0]})
    previous = tp.shift({step_dim: 1}, fill_value=0.0)
    if int(tp[step_dim].values[0]) != 24:
        raise ValueError("first step must be 24 h so the first day can be computed")
    daily = (tp - previous) * 1000.0
    daily = daily.clip(min=0.0)  # tiny negative values from GRIB packing
    daily = daily.assign_coords({step_dim: (daily[step_dim] // 24).astype(int)})
    daily = daily.rename({step_dim: "lead_day"})
    daily.attrs = {"units": "mm", "long_name": "24 h precipitation, 00-24 UTC"}
    return daily.rename("tp24")


def add_valid_date(fc: xr.DataArray) -> xr.DataArray:
    """valid_date = init_time + (lead_day - 1) days, as a 2-D coordinate."""
    valid = fc["init_time"] + (fc["lead_day"] - 1) * np.timedelta64(1, "D")
    return fc.assign_coords(valid_date=valid)


def obs_at_forecast_dates(obs: xr.DataArray, fc: xr.DataArray) -> xr.DataArray:
    """Pick observed daily totals for every (init_time, lead_day) of a forecast."""
    fc = add_valid_date(fc)
    picked = obs.reindex(valid_date=pd.DatetimeIndex(fc["valid_date"].values.ravel()))
    shape = fc["valid_date"].shape
    data = picked.values.reshape(shape + picked.shape[1:])
    return xr.DataArray(
        data,
        dims=("init_time", "lead_day") + picked.dims[1:],
        coords={
            "init_time": fc["init_time"],
            "lead_day": fc["lead_day"],
            "valid_date": fc["valid_date"],
            **{d: picked[d] for d in picked.dims[1:]},
        },
        name=obs.name,
        attrs=obs.attrs,
    )


def wet_day_percentile(daily: xr.DataArray, q: float = 0.95,
                       wet_mm: float = WET_DAY_MM) -> xr.DataArray:
    """Per-grid-point percentile of wet-day totals (default 95th)."""
    wet = daily.where(daily >= wet_mm)
    return wet.quantile(q, dim="valid_date", skipna=True).drop_vars("quantile")


def season_of(dates) -> np.ndarray:
    """Pakistan seasons: DJF winter, MAM pre-monsoon, JJAS monsoon, ON post-monsoon."""
    months = pd.DatetimeIndex(dates).month
    out = np.full(len(months), "JJAS", dtype=object)
    out[np.isin(months, [12, 1, 2])] = "DJF"
    out[np.isin(months, [3, 4, 5])] = "MAM"
    out[np.isin(months, [10, 11])] = "ON"
    return out
