"""The two baselines the learned correction must beat (O4).

Both are fitted separately for every grid point and lead day, on the training split
only, then applied to any period. Both work on AIFS 24 h rain and return rain >= 0.

1. Linear scaling (`LinearScaling`): multiply the forecast by the ratio of observed to
   forecast mean rain. For rain this is the standard "linear" bias correction; an
   additive one would make negative rain. Fitted per season of the valid date (DJF, MAM,
   JJAS, ON) because the bias in the monsoon differs from the dry season; where a point
   has too little forecast rain in a season to estimate a ratio, the all-season ratio is
   used, and ratios are capped to avoid wild factors from a few wet days.

2. Empirical quantile mapping (`QuantileMapping`): replace each forecast value by the
   observed value at the same quantile of the training distributions, so the corrected
   forecasts have the observed distribution (fixes both drizzle and too-weak extremes).
   Dry forecasts stay dry; values above the largest training forecast are scaled by the
   ratio of the top quantiles.

3. Seasonal quantile mapping (`QuantileMapping(by_season=True, lead_window=1)`): the same,
   fitted separately for each season. Fitted on the whole year, the mapping is shaped by
   the monsoon and stretches dry-season showers into heavy rain (on the 2026 test data it
   forecast 50 mm days 2.3 times too often in spring); per season it does not.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from modeldata import season_grid

GRID = ("lat", "lon")
SEASONS = ("DJF", "MAM", "JJAS", "ON")


class LinearScaling:
    """fc_corrected = fc * factor[season, lead_day, lat, lon]."""

    def __init__(self, by_season: bool = True, min_mean_mm: float = 0.1,
                 cap: tuple[float, float] = (0.2, 5.0)):
        self.by_season = by_season
        self.min_mean_mm = min_mean_mm   # mean forecast rain below this: ratio unreliable
        self.cap = cap
        self.factor: xr.DataArray | None = None

    def _ratio(self, fc, obs, dims):
        both = fc.notnull() & obs.notnull()
        mf = fc.where(both).mean(dims)
        mo = obs.where(both).mean(dims)
        r = (mo / mf).where(mf >= self.min_mean_mm)
        return r.clip(*self.cap)

    def fit(self, train: xr.Dataset, fc: str, obs: str) -> "LinearScaling":
        f, o = train[fc], train[obs]
        overall = self._ratio(f, o, "init_time").fillna(1.0)          # (lead_day, lat, lon)
        if not self.by_season:
            self.factor = overall
            return self
        season = season_grid(train)
        parts = []
        for s in SEASONS:
            r = self._ratio(f.where(season == s), o.where(season == s), "init_time")
            parts.append(r.fillna(overall).expand_dims(season=[s]))
        self.factor = xr.concat(parts, "season")
        return self

    def apply(self, ds: xr.Dataset, fc: str) -> xr.DataArray:
        f = ds[fc]
        if "season" in self.factor.dims:
            factor = self.factor.sel(season=season_grid(ds))            # per (init, lead, ...)
            factor = factor.drop_vars("season", errors="ignore")
        else:
            factor = self.factor
        return (f * factor).clip(min=0).rename(f"{fc}_ls")


class AdditiveBias:
    """Temperature: fc_corrected = fc + mean(obs - fc), per season, lead day and grid point.
    Temperature errors are mostly an offset, and temperature can be below zero, so the
    correction is added rather than multiplied (the rain version is LinearScaling)."""

    def __init__(self, by_season: bool = True):
        self.by_season = by_season
        self.offset: xr.DataArray | None = None

    def fit(self, train: xr.Dataset, fc: str, obs: str) -> "AdditiveBias":
        err = train[obs] - train[fc]
        overall = err.mean("init_time")
        if not self.by_season:
            self.offset = overall.fillna(0.0)
            return self
        season = season_grid(train)
        parts = [err.where(season == s).mean("init_time").fillna(overall).fillna(0.0).expand_dims(season=[s])
                 for s in SEASONS]
        self.offset = xr.concat(parts, "season")
        return self

    def apply(self, ds: xr.Dataset, fc: str) -> xr.DataArray:
        f = ds[fc]
        if "season" in self.offset.dims:
            off = self.offset.sel(season=season_grid(ds)).drop_vars("season", errors="ignore")
        else:
            off = self.offset
        return (f + off).rename(f"{fc}_ab")


class QuantileMapping:
    """Empirical quantile mapping per grid point and lead day.

    by_season=True fits a separate mapping for each season of the valid date (DJF, MAM,
    JJAS, ON), so a dry-season forecast is not stretched to monsoon rain amounts. Each
    season appears only once in the training year, so `lead_window` pools neighbouring lead
    days (k-w .. k+w) to get more samples; where a point still has fewer than
    `min_samples` cases in a season, the all-season mapping is used there.
    """

    def __init__(self, n_quantiles: int = 199, dry_mm: float = 0.0, by_season: bool = False,
                 lead_window: int = 0, min_samples: int = 60, bounded: bool = True):
        """bounded=True for rain: dry stays dry, results >= 0, the tail beyond the training
        range is scaled by a ratio. bounded=False for temperature: no floor, and both tails
        are shifted by the difference of the end quantiles instead."""
        self.levels = np.linspace(0.0, 1.0, n_quantiles + 2)[1:-1]   # open interval (0, 1)
        self.dry_mm = dry_mm
        self.bounded = bounded
        self.by_season = by_season
        self.lead_window = lead_window
        self.min_samples = min_samples
        self.fc_q: xr.DataArray | None = None
        self.obs_q: xr.DataArray | None = None

    def _quantiles(self, f, o):
        """Quantiles over cases for each lead day, pooling lead days k-w..k+w."""
        q = xr.DataArray(self.levels, dims="q")
        both = f.notnull() & o.notnull()
        f, o = f.where(both), o.where(both)
        leads = f["lead_day"].values
        fq, oq, n = [], [], []
        for k in leads:
            near = leads[np.abs(leads - k) <= self.lead_window]
            fk = f.sel(lead_day=near).stack(case=("init_time", "lead_day"))
            ok = o.sel(lead_day=near).stack(case=("init_time", "lead_day"))
            fq.append(fk.quantile(q, dim="case", skipna=True).rename(quantile="q"))
            oq.append(ok.quantile(q, dim="case", skipna=True).rename(quantile="q"))
            n.append(fk.notnull().sum("case"))
        cat = lambda a: xr.concat(a, xr.DataArray(leads, dims="lead_day", name="lead_day"))  # noqa: E731
        return cat(fq), cat(oq), cat(n)

    def fit(self, train: xr.Dataset, fc: str, obs: str) -> "QuantileMapping":
        f, o = train[fc], train[obs]
        fq_all, oq_all, _ = self._quantiles(f, o)
        if not self.by_season:
            self.fc_q, self.obs_q = fq_all, oq_all
            return self
        season = season_grid(train)
        fqs, oqs = [], []
        for s in SEASONS:
            fq, oq, n = self._quantiles(f.where(season == s), o.where(season == s))
            enough = n >= self.min_samples
            fqs.append(fq.where(enough, fq_all).expand_dims(season=[s]))
            oqs.append(oq.where(enough, oq_all).expand_dims(season=[s]))
        self.fc_q, self.obs_q = xr.concat(fqs, "season"), xr.concat(oqs, "season")
        return self

    def _map(self, x: np.ndarray, fq: np.ndarray, oq: np.ndarray) -> np.ndarray:
        """Map x (init, lead, lat, lon) with quantiles fq, oq (q, lead, lat, lon)."""
        out = np.full_like(x, np.nan)
        lv = self.levels
        jitter = 1e-6 * np.arange(lv.size)       # makes tied (e.g. zero) quantiles strictly increasing
        for k in range(x.shape[1]):
            for i in range(x.shape[2]):
                for j in range(x.shape[3]):
                    xf, xo = fq[:, k, i, j], oq[:, k, i, j]
                    v = x[:, k, i, j]
                    ok = ~np.isnan(v)
                    if np.isnan(xf).all() or not ok.any():
                        continue
                    vv = v[ok]
                    # quantile level of each value within the training forecasts
                    p = np.interp(vv, xf + jitter, lv)
                    y = np.interp(p, lv, xo)
                    top = vv > xf[-1]
                    if self.bounded:
                        if top.any():
                            ratio = xo[-1] / xf[-1] if xf[-1] > 0 else 1.0
                            y[top] = vv[top] * ratio
                        y[vv <= self.dry_mm] = 0.0
                    else:
                        y[top] = vv[top] + (xo[-1] - xf[-1])
                        low = vv < xf[0]
                        y[low] = vv[low] + (xo[0] - xf[0])
                    res = np.full_like(v, np.nan)
                    res[ok] = y
                    out[:, k, i, j] = res
        return out

    def apply(self, ds: xr.Dataset, fc: str) -> xr.DataArray:
        f = ds[fc].transpose("init_time", "lead_day", *GRID)
        x = f.values
        order = ("q", "lead_day", *GRID)
        if not self.by_season:
            out = self._map(x, self.fc_q.transpose(*order).values, self.obs_q.transpose(*order).values)
            return f.copy(data=self._floor(out)).rename(f"{fc}_qm")
        season = season_grid(ds).transpose("init_time", "lead_day").values
        out = np.full_like(x, np.nan)
        for s in SEASONS:
            here = season == s
            if not here.any():
                continue
            xs = np.where(here[:, :, None, None], x, np.nan)
            ys = self._map(xs, self.fc_q.sel(season=s).transpose(*order).values,
                           self.obs_q.sel(season=s).transpose(*order).values)
            out = np.where(here[:, :, None, None], ys, out)
        return f.copy(data=self._floor(out)).rename(f"{fc}_sqm")

    def _floor(self, out: np.ndarray) -> np.ndarray:
        return np.clip(out, 0, None) if self.bounded else out
