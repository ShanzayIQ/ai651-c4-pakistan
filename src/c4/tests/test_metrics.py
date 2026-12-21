"""P2's tests for scorelib.py (rain/tests/test_scorelib.py), run against the shared
copy in c4.metrics, plus tests for the P3 additions.

    pytest src/c4/tests
"""
import numpy as np
import pytest
import xarray as xr

from c4.metrics import (block_bootstrap_indices, categorical_scores, contingency,  # noqa: E402
                      continuous_from_sums, continuous_scores, continuous_sums, fractions,
                      fss, interval, resample_sums)

DIMS = ("time", "lat", "lon")


def field(values):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(values, dims=DIMS[-values.ndim:])


def test_continuous_known_values():
    obs = field([[[0.0, 2.0], [4.0, 6.0]]])
    fc = obs + 1.0
    s = continuous_scores(fc, obs, DIMS)
    assert float(s.bias) == pytest.approx(1.0)
    assert float(s.mae) == pytest.approx(1.0)
    assert float(s.rmse) == pytest.approx(1.0)
    assert float(s.corr) == pytest.approx(1.0)
    assert int(s.n) == 4


def test_continuous_skips_missing_and_zero_weight():
    obs = field([[[0.0, 2.0], [4.0, np.nan]]])
    fc = field([[[1.0, 2.0], [4.0, 100.0]]])
    s = continuous_scores(fc, obs, DIMS)
    assert int(s.n) == 3
    assert float(s.bias) == pytest.approx(1.0 / 3.0)
    weights = field([[1.0, 0.0], [1.0, 1.0]])
    s2 = continuous_scores(fc, obs, DIMS, weights=weights)
    assert int(s2.n) == 2
    assert float(s2.bias) == pytest.approx(0.5)


def test_sums_in_two_steps_match_one_step():
    rng = np.random.default_rng(0)
    obs = field(rng.gamma(0.5, 4.0, (6, 3, 4)))
    fc = obs * 0.8 + field(rng.gamma(0.5, 2.0, (6, 3, 4)))
    obs[0, 0, 0] = np.nan
    weights = field(rng.uniform(0, 1, (3, 4)))
    one = continuous_scores(fc, obs, DIMS, weights=weights)
    space = continuous_sums(fc, obs, ("lat", "lon"), weights=weights)
    two = continuous_from_sums(space, "time")
    for k in one:
        assert float(two[k]) == pytest.approx(float(one[k]), rel=1e-9)
    # Pooling only some days gives the same as scoring those days directly
    some = continuous_from_sums(space.isel(time=[1, 3, 4]), "time")
    direct = continuous_scores(fc.isel(time=[1, 3, 4]), obs.isel(time=[1, 3, 4]), DIMS,
                               weights=weights)
    assert float(some.rmse) == pytest.approx(float(direct.rmse), rel=1e-9)
    assert float(some.corr) == pytest.approx(float(direct.corr), rel=1e-9)


def test_contingency_and_scores():
    #            hit   miss  false alarm  correct negative
    obs = field([[[5.0, 5.0], [0.0, 0.0]]])
    fc = field([[[5.0, 0.0], [5.0, 0.0]]])
    t = contingency(fc, obs, 1.0, DIMS)
    assert [float(t[k]) for k in ("hits", "misses", "false_alarms", "correct_negatives")] \
        == [1, 1, 1, 1]
    s = categorical_scores(t)
    assert float(s.hit_rate) == pytest.approx(0.5)
    assert float(s.false_alarm_rate) == pytest.approx(0.5)
    assert float(s.far) == pytest.approx(0.5)
    assert float(s.freq_bias) == pytest.approx(1.0)
    assert float(s.csi) == pytest.approx(1.0 / 3.0)
    assert float(s.sedi) == pytest.approx(0.0, abs=1e-12)  # random-chance forecast


def test_perfect_categorical_forecast_has_undefined_sedi():
    obs = field([[[5.0, 0.0], [0.0, 0.0]]])
    s = categorical_scores(contingency(obs, obs, 1.0, DIMS))
    assert float(s.csi) == 1.0
    assert np.isnan(float(s.sedi))


def test_block_bootstrap_indices():
    idx = block_bootstrap_indices(23, block=5, n_boot=50, seed=1)
    assert idx.shape == (50, 23)
    assert idx.min() >= 0 and idx.max() < 23
    # inside each block the positions follow each other
    assert np.all(np.diff(idx[:, :5], axis=1) == 1)


def test_resample_sums_and_interval():
    rng = np.random.default_rng(3)
    obs = field(rng.gamma(0.5, 4.0, (30, 3, 4)))
    fc = obs + 1.0
    sums = continuous_sums(fc, obs, ("lat", "lon"))
    same = resample_sums(sums, np.arange(30)[None, :], dim="time")  # one "resample" = the data itself
    assert float(continuous_from_sums(same).bias.squeeze()) == pytest.approx(1.0)
    boot = continuous_from_sums(resample_sums(sums, block_bootstrap_indices(30, n_boot=200),
                                              dim="time"))
    ci = interval(boot.rmse)
    assert float(ci.lo) <= 1.0 + 1e-9 and float(ci.hi) >= 1.0 - 1e-9


def test_fractions_window():
    binary = field(np.pad([[1.0]], 2))  # one event in the middle of a 5x5 grid
    frac = fractions(binary > 0, 3, spatial=("lat", "lon"))
    assert float(frac.sum()) == pytest.approx(1.0)
    assert float(frac.max()) == pytest.approx(1.0 / 9.0)


def test_fss_perfect_and_displaced():
    obs = np.zeros((1, 9, 9))
    obs[0, 4, 4] = 10.0
    near = np.roll(obs, 1, axis=2)
    o, f = field(obs), field(near)
    assert float(fss(o, o, 1.0, 1, DIMS)) == pytest.approx(1.0)
    assert float(fss(f, o, 1.0, 1, DIMS)) == pytest.approx(0.0)
    # A larger window forgives the one-point shift
    assert float(fss(f, o, 1.0, 3, DIMS)) > 0.6


# ----------------------------------------------------------------------------- P3 additions
from c4.metrics import anomaly_correlation, area_weights  # noqa: E402


def test_area_weights():
    w = area_weights([0.0, 60.0], mask=xr.DataArray([True, False], dims="lat"))
    assert float(w[0]) == pytest.approx(1.0) and float(w[1]) == 0.0
    assert float(area_weights([60.0])[0]) == pytest.approx(0.5)


def test_anomaly_correlation():
    rng = np.random.default_rng(5)
    clim = field(rng.normal(30, 3, (4, 5, 6)))
    anom = field(rng.normal(0, 1, (4, 5, 6)))
    obs = clim + anom
    perfect = anomaly_correlation(clim + 2 * anom, obs, clim, dims_time=("time",))
    opposite = anomaly_correlation(clim - anom, obs, clim, dims_time=("time",))
    assert float(perfect) == pytest.approx(1.0)
    assert float(opposite) == pytest.approx(-1.0)
    per_map = anomaly_correlation(clim + anom, obs, clim, dims_time=())
    assert per_map.dims == ("time",)
