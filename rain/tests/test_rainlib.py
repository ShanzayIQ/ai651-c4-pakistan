"""Checks of the rain helpers on small fake data (no downloads needed).

    pytest rain/tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rainlib import (crop, era5_hourly_to_daily, forecast_accum_to_daily,  # noqa: E402
                     obs_at_forecast_dates, season_of, standardise_coords,
                     wet_day_percentile)


def grid():
    return {"latitude": np.arange(40.0, 20.0, -5.0), "longitude": np.arange(55.0, 80.0, 5.0)}


def test_standardise_and_crop():
    da = xr.DataArray(np.zeros((4, 5)), dims=("latitude", "longitude"), coords=grid())
    out = standardise_coords(da)
    assert list(out.dims) == ["lat", "lon"]
    assert np.all(np.diff(out.lat.values) > 0)
    cropped = crop(da)  # pakistan box 23-38N, 60-78E
    assert cropped.lat.values.tolist() == [25.0, 30.0, 35.0]
    assert cropped.lon.values.tolist() == [60.0, 65.0, 70.0, 75.0]


def test_lon_0_360_converted():
    da = xr.DataArray(np.zeros(4), dims="lon", coords={"lon": [0.0, 90.0, 180.0, 270.0]})
    da = da.expand_dims(lat=[30.0])
    out = standardise_coords(da)
    assert out.lon.values.tolist() == [-180.0, -90.0, 0.0, 90.0]


def test_era5_daily_uses_previous_hour():
    # 1 mm in every hour stamped 01:00 day 1 ... 00:00 day 2 -> day 1 = 24 mm
    times = pd.date_range("2025-07-01 00:00", "2025-07-03 00:00", freq="h")
    values = np.zeros(len(times))
    values[1:25] = 0.001  # 01:00 on 1 Jul to 00:00 on 2 Jul
    da = xr.DataArray(values, dims="valid_time", coords={"valid_time": times})
    daily = era5_hourly_to_daily(da)
    # 30 Jun only has its 00:00 value -> dropped; 2 Jul is complete only through 3 Jul 00:00
    assert daily.valid_date.dt.strftime("%Y-%m-%d").values.tolist() == ["2025-07-01", "2025-07-02"]
    assert daily.sel(valid_date="2025-07-01").item() == pytest.approx(24.0)
    assert daily.sel(valid_date="2025-07-02").item() == pytest.approx(0.0)


def test_forecast_accum_differences():
    steps = pd.to_timedelta([24, 48, 72], unit="h")
    accum = xr.DataArray([0.005, 0.005, 0.012], dims="step", coords={"step": steps})
    daily = forecast_accum_to_daily(accum)
    assert daily.lead_day.values.tolist() == [1, 2, 3]
    np.testing.assert_allclose(daily.values, [5.0, 0.0, 7.0])


def test_obs_matched_to_valid_date():
    obs = xr.DataArray(np.arange(10.0), dims="valid_date",
                       coords={"valid_date": pd.date_range("2025-08-01", periods=10)})
    fc = xr.DataArray(np.zeros((2, 3)), dims=("init_time", "lead_day"),
                      coords={"init_time": pd.to_datetime(["2025-08-01", "2025-08-05"]),
                              "lead_day": [1, 2, 3]})
    matched = obs_at_forecast_dates(obs, fc)
    # start 1 Aug: days 1,2,3 -> 1,2,3 Aug -> values 0,1,2 ; start 5 Aug -> 4,5,6
    np.testing.assert_array_equal(matched.values, [[0, 1, 2], [4, 5, 6]])


def test_wet_day_percentile_ignores_dry_days():
    values = np.array([0.0] * 90 + list(np.arange(1.0, 11.0)))
    da = xr.DataArray(values, dims="valid_date",
                      coords={"valid_date": pd.date_range("2000-01-01", periods=100)})
    p95 = wet_day_percentile(da).item()
    assert p95 == pytest.approx(np.quantile(np.arange(1.0, 11.0), 0.95))


def test_seasons():
    dates = pd.to_datetime(["2025-01-15", "2025-04-15", "2025-07-15", "2025-10-15", "2025-12-01"])
    assert season_of(dates).tolist() == ["DJF", "MAM", "JJAS", "ON", "DJF"]
