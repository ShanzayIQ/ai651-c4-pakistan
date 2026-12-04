"""Checks of the model data split and the two baselines on fake rain with a known bias.

    pytest model/tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from baselines import LinearScaling, QuantileMapping  # noqa: E402
from modeldata import SPLITS, UPGRADE_FIRST_RUN, select  # noqa: E402
from modeldata import test_periods as periods_of  # noqa: E402


def fake_rain(step=1.0, seed=0, scale=0.5, drizzle=0.3, scale_dry=None):
    """Same layout as rain_aligned_pakistan.zarr on a coarser grid. AIFS = ERA5 * scale
    (+ drizzle on dry days, + noise growing with lead), so the right correction is known."""
    rng = np.random.default_rng(seed)
    init = pd.date_range("2025-02-26", "2026-10-31", freq="D")
    lead = np.arange(1, 11)
    lat = np.arange(23.0, 38.0 + 1e-9, step)
    lon = np.arange(60.0, 78.0 + 1e-9, step)
    days = pd.date_range(init[0], init[-1] + pd.Timedelta(days=9), freq="D")
    monsoon = np.isin(days.month, [7, 8, 9])
    wet_p = np.where(monsoon, 0.5, 0.15)[:, None, None]
    amount = rng.gamma(0.7, np.where(monsoon, 12.0, 4.0)[:, None, None], (days.size, lat.size, lon.size))
    obs_day = np.where(rng.random(amount.shape) < wet_p, amount, 0.0)
    valid = init.values[:, None] + (lead - 1).astype("timedelta64[D]")[None, :]
    vidx = ((valid - days.values[0]) / np.timedelta64(1, "D")).astype(int)
    era5 = obs_day[vidx]                                   # (init, lead, lat, lon)
    noise = np.exp(0.05 * lead[None, :, None, None] * rng.standard_normal(era5.shape))
    if scale_dry is not None:   # different bias outside the monsoon (Jul-Sep)
        vmonth = pd.DatetimeIndex(valid.ravel()).month.values.reshape(valid.shape)
        scale = np.where(np.isin(vmonth, [7, 8, 9]), scale, scale_dry)[:, :, None, None]
    aifs = era5 * scale * noise + drizzle * (rng.random(era5.shape) < 0.3)
    ifs = era5 * 0.9 * noise
    imerg = era5 * 1.05
    imerg[rng.random(imerg.shape) < 0.06] = np.nan
    dims = ("init_time", "lead_day", "lat", "lon")
    coords = {"init_time": init.values, "lead_day": lead, "lat": lat, "lon": lon,
              "valid_date": (("init_time", "lead_day"), valid)}
    f = lambda a: (dims, a.astype("float32"))  # noqa: E731
    return xr.Dataset({"tp24_aifs": f(aifs), "tp24_era5": f(era5), "tp24_ifs_cf": f(ifs),
                       "tp24_imerg": f(imerg)}, coords=coords,
                      attrs={"units": "mm per 24 h (00-24 UTC)"})


@pytest.fixture(scope="module")
def ds():
    return fake_rain()


def test_splits_do_not_leak(ds):
    for name, (start, end) in SPLITS.items():
        sub = select(ds, name)
        used = sub["tp24_era5"].notnull().any(("lat", "lon"))
        v = sub["valid_date"].values[used.values]
        assert str(sub.init_time.values[0])[:10] == start
        assert v.min() >= np.datetime64(start)
        assert v.max() <= np.datetime64(end)
    # a late-January start keeps only the lead days that verify in January
    jan28 = select(ds, "train").sel(init_time="2026-01-28")
    assert int(jan28["tp24_era5"].notnull().any(("lat", "lon")).sum()) == 4


def test_test_periods(ds):
    test = select(ds, "test")
    p = periods_of(test)
    assert int(p["before-upgrade"].sum() + p["after-upgrade"].sum()) == test.sizes["init_time"]
    assert test.init_time[p["after-upgrade"]].min() == UPGRADE_FIRST_RUN


def test_linear_scaling_recovers_known_factor(ds):
    train, test = select(ds, "train"), select(ds, "test")
    ls = LinearScaling(by_season=False).fit(train, "tp24_aifs", "tp24_era5")
    # AIFS = 0.5 x ERA5 (+ a little drizzle, + noise), so the factor is a bit under 2
    f = float(ls.factor.sel(lead_day=1).median())
    assert 1.6 < f < 2.1
    corr = ls.apply(test, "tp24_aifs")
    raw_bias = float((test["tp24_aifs"] - test["tp24_era5"]).mean())
    new_bias = float((corr - test["tp24_era5"]).mean())
    assert abs(new_bias) < 0.2 * abs(raw_bias)
    assert float(corr.min()) >= 0


def test_seasonal_linear_scaling_shape(ds):
    ls = LinearScaling().fit(select(ds, "train"), "tp24_aifs", "tp24_era5")
    assert list(ls.factor.season.values) == ["DJF", "MAM", "JJAS", "ON"]
    corr = ls.apply(select(ds, "val"), "tp24_aifs")
    assert corr.dims == ("init_time", "lead_day", "lat", "lon")
    assert bool(corr.notnull().any())


def test_quantile_mapping_matches_observed_distribution(ds):
    train, test = select(ds, "train"), select(ds, "test")
    qm = QuantileMapping().fit(train, "tp24_aifs", "tp24_era5")
    corr = qm.apply(test, "tp24_aifs")
    assert float(corr.min()) >= 0
    o = test["tp24_era5"].values
    c = corr.values
    ok = ~np.isnan(o) & ~np.isnan(c)
    r = test["tp24_aifs"].values[ok]
    for q in (0.9, 0.99):
        target = np.quantile(o[ok], q)
        assert abs(np.quantile(c[ok], q) - target) < abs(np.quantile(r, q) - target)
    # drizzle is removed: share of wet days (>= 1 mm) moves towards the observed share
    wet = lambda a: float((a >= 1.0).mean())  # noqa: E731
    assert abs(wet(c[ok]) - wet(o[ok])) < abs(wet(r) - wet(o[ok]))


def test_dry_forecast_stays_dry(ds):
    train = select(ds, "train")
    qm = QuantileMapping().fit(train, "tp24_aifs", "tp24_era5")
    one = select(ds, "test").isel(init_time=[0])
    one["tp24_aifs"][:] = 0.0
    assert float(qm.apply(one, "tp24_aifs").max()) == 0.0


def test_seasonal_quantile_mapping_fixes_dry_season_overshoot():
    # AIFS halves monsoon rain but is unbiased outside the monsoon. A mapping fitted on the
    # whole year doubles spring rain too; the seasonal one should not.
    ds = fake_rain(scale=0.5, scale_dry=1.0, drizzle=0.0)
    train, test = select(ds, "train"), select(ds, "test")
    plain = QuantileMapping().fit(train, "tp24_aifs", "tp24_era5").apply(test, "tp24_aifs")
    seasonal = QuantileMapping(by_season=True, lead_window=1).fit(
        train, "tp24_aifs", "tp24_era5").apply(test, "tp24_aifs")
    for months in ([3, 4, 5], [7, 8, 9]):            # spring, monsoon
        here = test["valid_date"].dt.month.isin(months)
        wet = lambda a: float((a.where(here) >= 10).sum())  # noqa: E731
        obs = wet(test["tp24_era5"])
        # the seasonal mapping gets the number of >= 10 mm days right in both seasons,
        # and much closer than the year-round mapping
        assert abs(wet(seasonal) / obs - 1) < 0.2
        assert abs(wet(seasonal) - obs) < 0.5 * abs(wet(plain) - obs)
    assert float(seasonal.min()) >= 0


def test_blocked_validation_has_no_shared_days_and_covers_the_year(ds):
    from modeldata import select_blocked

    tr, va = select_blocked(ds, "train"), select_blocked(ds, "val")
    used = lambda d: set(d["valid_date"].values[d["tp24_era5"].notnull().any(("lat", "lon")).values])  # noqa: E731
    days_tr, days_va = used(tr), used(va)
    assert days_va and not (days_tr & days_va)              # no observed day in both
    months = {int(str(d)[5:7]) for d in days_va}
    assert {4, 6, 8, 11, 1} <= months                       # spring, monsoon, autumn, winter
    n_tr, n_va = len(days_tr), len(days_va)
    assert 0.12 < n_va / (n_tr + n_va) < 0.25               # roughly a fifth held out
    # the test split is the same whichever validation is used
    assert select_blocked(ds, "test").identical(select(ds, "test"))


def fake_temperature(step=1.0, seed=0, aifs_offset=-1.5):
    """Daily maximum temperature in Namra's combined layout (latitude/longitude names).
    AIFS is too cold by `aifs_offset` everywhere, plus noise growing with lead day."""
    rng = np.random.default_rng(seed)
    init = pd.date_range("2025-02-28", "2026-10-31", freq="D")
    lead = np.arange(1, 11)
    lat = np.arange(38.0, 23.0 - 1e-9, -step)          # descending, to test the loader
    lon = np.arange(60.0, 78.0 + 1e-9, step)
    days = pd.date_range(init[0], init[-1] + pd.Timedelta(days=9), freq="D")
    season = np.sin(2 * np.pi * (days.dayofyear.values - 105) / 365.25)
    hot_south = (38.0 - lat)[:, None] / 15.0 * np.ones(lon.size)
    obs_day = (28 + 12 * season[:, None, None] + 6 * hot_south[None]
               + 2.0 * rng.standard_normal((days.size, lat.size, lon.size)))
    valid = init.values[:, None] + (lead - 1).astype("timedelta64[D]")[None, :]
    vidx = ((valid - days.values[0]) / np.timedelta64(1, "D")).astype(int)
    era5 = obs_day[vidx]
    noise = 0.3 * lead[None, :, None, None] * rng.standard_normal(era5.shape)
    dims = ("init_time", "lead_day", "latitude", "longitude")
    f = lambda a: (dims, a.astype("float32"))  # noqa: E731
    return xr.Dataset({"tmax_aifs": f(era5 + aifs_offset + noise), "tmax_era5": f(era5),
                       "tmax_ifs_cf": f(era5 + 0.5 + noise)},
                      coords={"init_time": init.values, "lead_day": lead, "latitude": lat, "longitude": lon,
                              "valid_date": (("init_time", "lead_day"), valid)},
                      attrs={"units": "degC"})


def test_temperature_loader_and_baselines(tmp_path):
    from baselines import AdditiveBias
    from modeldata import load_aligned

    p = tmp_path / "temperature_aligned_complete_cases.nc"
    fake_temperature().to_netcdf(p)
    ds = load_aligned("temperature", p)
    assert {"lat", "lon"} <= set(ds.dims) and ds["lat"].values[0] < ds["lat"].values[-1]
    train, test = select(ds, "train"), select(ds, "test")
    ab = AdditiveBias().fit(train, "tmax_aifs", "tmax_era5")
    assert abs(float(ab.offset.median()) - 1.5) < 0.2               # learns the +1.5 C fix
    corr = ab.apply(test, "tmax_aifs")
    assert abs(float((corr - test["tmax_era5"]).mean())) < 0.2
    qm = QuantileMapping(bounded=False).fit(train, "tmax_aifs", "tmax_era5")
    q = qm.apply(test, "tmax_aifs")
    assert float(q.min()) < 0 or float(test["tmax_era5"].min()) >= 0   # no floor at zero
    assert abs(float((q - test["tmax_era5"]).mean())) < abs(float((test["tmax_aifs"] - test["tmax_era5"]).mean()))
