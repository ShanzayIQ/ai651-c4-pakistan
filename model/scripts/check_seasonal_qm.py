"""Check why seasonal quantile mapping hurts spring rain (diagnostic, not part of the pipeline).

    python model/scripts/check_seasonal_qm.py

Explanation being tested: each season appears once in the training year, so the top of a
season's mapping rests on a few wet days. Test forecasts above the largest training
forecast of their season are multiplied by (top observed quantile / top forecast quantile),
and in sparse spring that ratio can be large. If so:
  1. the tail ratios are larger and more spread out in spring (MAM) than year-round;
  2. spring has far fewer wet training cases per grid point;
  3. a small share of test spring cases (those above the training range) causes most
     of seasonal QM's extra squared error.
Only grid points inside Pakistan are used. Prints three short tables; writes nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import SEASONS, QuantileMapping  # noqa: E402
from modeldata import VARS, load_aligned, season_grid, select  # noqa: E402

from c4.masks import region_masks  # noqa: E402


def tail_ratio(qm: QuantileMapping) -> xr.DataArray:
    top_f = qm.fc_q.isel(q=-1)
    top_o = qm.obs_q.isel(q=-1)
    return (top_o / top_f).where(top_f > 0)


def describe(r: xr.DataArray) -> dict:
    v = r.values[np.isfinite(r.values)]
    return {"median": np.median(v), "p90": np.percentile(v, 90), "max": v.max(),
            "share > 2": (v > 2).mean(), "share > 3": (v > 3).mean()}


def main(data=None) -> None:
    v = VARS["rain"]
    ds = load_aligned("rain", data)
    pak = region_masks(ds["lat"], ds["lon"])["pakistan"]
    train, test = select(ds, "train"), select(ds, "test")

    print("fitting year-round and seasonal mappings on the training split ...")
    plain = QuantileMapping().fit(train, v["aifs"], v["era5"])
    seas = QuantileMapping(by_season=True, lead_window=1).fit(train, v["aifs"], v["era5"])

    # 1. tail ratios
    rows = {"year-round": describe(tail_ratio(plain).where(pak))}
    for s in SEASONS:
        rows[s] = describe(tail_ratio(seas).sel(season=s).where(pak))
    print("\n1. Tail multiplier (top observed / top forecast quantile), grid points in Pakistan")
    print(pd.DataFrame(rows).T.round(2).to_string())

    # 2. wet training cases per grid point and lead day
    season = season_grid(train)
    wet = (train[v["era5"]] >= 1.0) & train[v["aifs"]].notnull()
    rows = {}
    for s in SEASONS:
        n = wet.where(season == s, False).sum("init_time").where(pak)
        rows[s] = {"median wet days": float(n.median()), "10% of points have <=": float(n.quantile(0.1))}
    print("\n2. Wet (>= 1 mm) training days per grid point and lead day, ERA5")
    print(pd.DataFrame(rows).T.round(0).to_string())

    # 3. where seasonal QM's extra spring error comes from
    print("\napplying both mappings to the test split ...")
    raw = test[v["aifs"]]
    obs = test[v["era5"]]
    p_out = plain.apply(test, v["aifs"])
    s_out = seas.apply(test, v["aifs"])
    spring = (season_grid(test) == "MAM") & pak
    top = seas.fc_q.isel(q=-1).sel(season="MAM", drop=True)
    above = (raw > top) & spring
    inside = (raw <= top) & spring
    rows = {}
    for name, m in (("above training range", above), ("inside training range", inside)):
        n = int(m.sum())
        d_sq = float(((s_out - obs) ** 2 - (raw - obs) ** 2).where(m).sum())
        d_sq_plain = float(((p_out - obs) ** 2 - (raw - obs) ** 2).where(m).sum())
        rows[name] = {"cases": n, "share of cases": n / int(spring.sum()),
                      "extra sq. error, seasonal QM": d_sq,
                      "extra sq. error, year-round QM": d_sq_plain}
    t = pd.DataFrame(rows).T
    total = t["extra sq. error, seasonal QM"].sum()
    t["share of seasonal QM's extra error"] = t["extra sq. error, seasonal QM"] / total
    print("\n3. Spring test cases (MAM 2026): extra squared error vs raw AIFS")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
