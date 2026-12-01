# Shared verification scores for the whole project (import as `c4.metrics`).
#
# The code from the module docstring down to the "P3 additions" line is an exact copy of
# P2's rain/scripts/scorelib.py (branch p2-rain, commit 3ee6f13), written and tested by P2.
# It is copied, not moved: P2's file and results are untouched. P1 and the correction
# model use this copy so every part of the project is scored with the same code.
# If P2 changes scorelib.py, copy it here again (the test in tests/test_metrics.py is
# P2's own test, pointed at this file).
"""Verification scores for daily rain: continuous, yes/no (contingency) and FSS.

All functions take forecast and observed DataArrays on the same grid and only use
points where both are present. `dims` are the dimensions to pool over; any other
dimension is kept in the result. `weights` (e.g. a region mask times cos(lat))
must broadcast against the data; points with weight 0 are left out.
Tested on small fake data in rain/tests/test_scorelib.py.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

CONTINUOUS = ["n", "mean_fc", "mean_obs", "bias", "mae", "rmse", "corr"]
CATEGORICAL = ["base_rate", "hit_rate", "false_alarm_rate", "far", "freq_bias", "csi", "sedi"]


def _both(fc: xr.DataArray, obs: xr.DataArray, weights=None) -> xr.DataArray:
    """Weight of each point: 0 where either value is missing."""
    ok = (fc.notnull() & obs.notnull()).astype("float64")
    return ok if weights is None else ok * weights


def continuous_scores(fc, obs, dims, weights=None) -> xr.Dataset:
    """Bias (fc - obs), MAE, RMSE and Pearson correlation, in the units of the data."""
    return continuous_from_sums(continuous_sums(fc, obs, dims, weights))


def continuous_sums(fc, obs, dims, weights=None) -> xr.Dataset:
    """Weighted sums behind continuous_scores. Sums can be added up further (e.g. first
    over the map, then over any set of days) before continuous_from_sums."""
    w = _both(fc, obs, weights)
    f, o = fc.fillna(0.0).astype("float64"), obs.fillna(0.0).astype("float64")
    wf, wo = w * f, w * o
    return xr.Dataset({
        "n": (w > 0).sum(dims),
        "sw": w.sum(dims),
        "sf": wf.sum(dims),
        "so": wo.sum(dims),
        "sff": (wf * f).sum(dims),
        "soo": (wo * o).sum(dims),
        "sfo": (wf * o).sum(dims),
        "sae": (w * abs(f - o)).sum(dims),
    })


def continuous_from_sums(s: xr.Dataset, dims=()) -> xr.Dataset:
    """Scores from continuous_sums, after summing over `dims` (may be empty)."""
    if dims:
        s = s.sum(dims)
    sw = s["sw"].where(s["sw"] > 0)
    mf, mo = s["sf"] / sw, s["so"] / sw
    var_f = (s["sff"] / sw - mf ** 2).clip(min=0)
    var_o = (s["soo"] / sw - mo ** 2).clip(min=0)
    cov = s["sfo"] / sw - mf * mo
    mse = (var_f + var_o - 2 * cov + (mf - mo) ** 2).clip(min=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.sqrt(var_f * var_o)
    return xr.Dataset({
        "n": s["n"],
        "mean_fc": mf,
        "mean_obs": mo,
        "bias": mf - mo,
        "mae": s["sae"] / sw,
        "rmse": np.sqrt(mse),
        "corr": corr.where(np.isfinite(corr)),
    })


def contingency(fc, obs, threshold, dims, weights=None) -> xr.Dataset:
    """Weighted counts of hits, misses, false alarms and correct negatives.

    An event is a value >= threshold (a number, or a DataArray per grid point).
    """
    w = _both(fc, obs, weights)
    f, o = fc >= threshold, obs >= threshold
    return xr.Dataset({
        "hits": (w * (f & o)).sum(dims),
        "misses": (w * (~f & o)).sum(dims),
        "false_alarms": (w * (f & ~o)).sum(dims),
        "correct_negatives": (w * (~f & ~o)).sum(dims),
    })


def categorical_scores(table: xr.Dataset) -> xr.Dataset:
    """Scores from a contingency table (see Jolliffe & Stephenson 2012; SEDI: Ferro & Stephenson 2011).

    hit_rate H = a/(a+c), false_alarm_rate F = b/(b+d), far = b/(a+b) (false alarm
    ratio), freq_bias = (a+b)/(a+c), csi = a/(a+b+c), and SEDI, which stays fair for
    rare events. Undefined scores (e.g. no observed events) are NaN.
    """
    a, b = table["hits"], table["false_alarms"]
    c, d = table["misses"], table["correct_negatives"]
    n = a + b + c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        H = a / (a + c)
        F = b / (b + d)
        lH, lF = np.log(H), np.log(F)
        l1H, l1F = np.log(1 - H), np.log(1 - F)
        sedi = (lF - lH - l1F + l1H) / (lF + lH + l1F + l1H)
    out = xr.Dataset({
        "base_rate": (a + c) / n,
        "hit_rate": H,
        "false_alarm_rate": F,
        "far": b / (a + b),
        "freq_bias": (a + b) / (a + c),
        "csi": a / (a + b + c),
        # SEDI is undefined when H or F is exactly 0 or 1
        "sedi": sedi.where((H > 0) & (H < 1) & (F > 0) & (F < 1)),
    })
    return out.where(np.isfinite(out))


def block_bootstrap_indices(n: int, block: int = 5, n_boot: int = 1000,
                            seed: int = 42) -> np.ndarray:
    """Moving-block bootstrap: n_boot rows of n positions made of `block` consecutive ones.

    Rain on nearby start dates is correlated, so whole blocks of days are drawn
    (5 days, as planned) instead of single days.
    """
    block = min(block, n)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def resample_sums(sums: xr.Dataset, idx: np.ndarray, dim: str = "init_time") -> xr.Dataset:
    """Add up sums (continuous_sums, contingency, fss_sums) over resampled `dim`.

    Returns a new `boot` dimension. Use the same idx for both models and both
    observation sets, so their differences are paired.
    """
    out = {}
    for name, da in sums.data_vars.items():
        arr = np.moveaxis(da.values, da.get_axis_num(dim), 0)
        out[name] = (("boot",) + tuple(d for d in da.dims if d != dim), arr[idx].sum(axis=1))
    coords = {k: v for k, v in sums.coords.items() if dim not in v.dims}
    return xr.Dataset(out, coords=coords)


def interval(boot: xr.DataArray, level: float = 0.95, dim: str = "boot") -> xr.Dataset:
    """Percentile interval of a bootstrapped statistic."""
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = boot.quantile([lo, hi], dim=dim, skipna=True)
    return xr.Dataset({"lo": q.isel(quantile=0, drop=True), "hi": q.isel(quantile=1, drop=True)})


def fractions(binary: xr.DataArray, window: int, spatial=("lat", "lon")) -> xr.DataArray:
    """Share of grid points with an event in a window x window box around each point."""
    axes = [binary.get_axis_num(d) for d in spatial]
    size = [1] * binary.ndim
    for ax in axes:
        size[ax] = window
    values = uniform_filter(binary.values.astype("float64"), size=size, mode="constant")
    return binary.copy(data=values)


def fss(fc, obs, threshold, window: int, dims, mask=None,
        spatial=("lat", "lon")) -> xr.DataArray:
    """Fractions Skill Score (Roberts & Lean 2008), pooled over `dims`.

    Fractions are computed on the whole box (missing values and points outside it
    count as no event), then compared only where `mask` is true and both values exist.
    1 = perfect, 0 = no skill; 0.5 + base_rate/2 is the usual 'useful' level.
    """
    pf = fractions(fc.fillna(0.0) >= threshold, window, spatial)
    po = fractions(obs.fillna(0.0) >= threshold, window, spatial)
    w = (fc.notnull() & obs.notnull()).astype("float64")
    if mask is not None:
        w = w * mask
    return fss_from_fractions(pf, po, w, dims)


def fss_from_fractions(pf, po, weights, dims) -> xr.DataArray:
    """FSS from precomputed fractions, so one set of fractions serves many samples."""
    return fss_from_sums(fss_sums(pf, po, weights, dims))


def fss_sums(pf, po, weights, dims) -> xr.Dataset:
    """Sums behind the FSS; add them up further before fss_from_sums if needed."""
    return xr.Dataset({"mse": ((pf - po) ** 2 * weights).sum(dims),
                       "ref": ((pf ** 2 + po ** 2) * weights).sum(dims)})


def fss_from_sums(s: xr.Dataset, dims=()) -> xr.DataArray:
    if dims:
        s = s.sum(dims)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = 1.0 - s["mse"] / s["ref"]
    return score.where(s["ref"] > 0)


# =========================================================================== P3 additions
# Small helpers that scorelib.py does not have. Same conventions: `dims` to pool over,
# `weights` = mask x cos(lat), points missing in either field are skipped.

def area_weights(lat, mask=None) -> xr.DataArray:
    """cos(lat), times a region mask if given: the `weights` argument used above."""
    lat = xr.DataArray(np.asarray(lat, dtype="float64"), dims="lat",
                       coords={"lat": np.asarray(lat, dtype="float64")})
    w = np.cos(np.deg2rad(lat))
    return w if mask is None else w * mask.astype("float64")


def anomaly_correlation(fc, obs, clim, dims_map=("lat", "lon"), dims_time=("init_time",),
                        weights=None) -> xr.DataArray:
    """Anomaly correlation coefficient (uncentred, as in WeatherBench 2).

    Correlation of forecast and observed anomalies from `clim` (e.g. the ERA5 1991-2020
    calendar-day mean for each valid date) over each map (`dims_map`), then averaged over
    `dims_time`. 1 = perfect pattern, 0 = no skill beyond climatology.
    """
    w = _both(fc, obs, weights)
    fa, oa = (fc - clim).fillna(0.0), (obs - clim).fillna(0.0)
    num = (w * fa * oa).sum(dims_map)
    den = np.sqrt((w * fa ** 2).sum(dims_map) * (w * oa ** 2).sum(dims_map))
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = num / den
    acc = acc.where(den > 0)
    keep = [d for d in dims_time if d in acc.dims]
    return acc.mean(keep) if keep else acc
