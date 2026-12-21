"""O4 step 1: fit the baselines on the training split and score them on the test split.

    python model/scripts/01_baselines.py                          # rain, scored against ERA5
    python model/scripts/01_baselines.py --obs imerg              # rain, scored against IMERG
    python model/scripts/01_baselines.py --variable temperature   # daily maximum temperature

Rain: linear scaling, quantile mapping and seasonal quantile mapping of AIFS to ERA5.
Temperature: additive bias correction (per season) and quantile mapping, both without a
floor at zero. All are fitted on Mar 2025 - Jan 2026 (see modeldata.py), applied to the
test split (Mar - Sep 2026), and scored beside raw AIFS and raw IFS with the shared
c4.metrics code. Files (temperature ones start with temp_):

  results/model/baselines_continuous.csv   bias, MAE, RMSE, correlation per lead day,
                                           region and period, with the change in RMSE
                                           versus raw AIFS and its 95% interval
  results/model/baselines_categorical.csv  hit rate ... SEDI per event threshold
                                           (rain 1, 10, 25, 50 mm; temperature 40 C,
                                           45 C and each point's own hottest 5% of days)
  results/model/baselines_summary.csv      the continuous scores averaged over lead days
                                           1-10, with the interval of that average
  results/model/fig_baselines_lead.png     RMSE and bias by lead day (Pakistan)

Periods: the whole test split, and start dates before / from the 13 May 2026 upgrade.
Intervals: 5-day moving-block bootstrap over start dates, the same draws for every
method, so differences are paired.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import AdditiveBias, LinearScaling, QuantileMapping  # noqa: E402
from modeldata import UNITS, VARS, load_aligned, select, test_periods  # noqa: E402

from scoring import RESULTS, common_cases, events_for, figure, print_summary, region_weights, score  # noqa: E402


def corrected_forecasts(ds: xr.Dataset, obs_var: str, fit_on: xr.Dataset,
                        variable: str = "rain") -> dict[str, xr.DataArray]:
    v = VARS[variable]
    t0 = time.time()
    out = {"AIFS": ds[v["aifs"]], "IFS": ds[v["ifs"]]}
    if variable == "rain":
        ls = LinearScaling().fit(fit_on, v["aifs"], v["era5"])
        qm = QuantileMapping().fit(fit_on, v["aifs"], v["era5"])
        sqm = QuantileMapping(by_season=True, lead_window=1).fit(fit_on, v["aifs"], v["era5"])
        out["AIFS + linear scaling"] = ls.apply(ds, v["aifs"])
        out["AIFS + quantile mapping"] = qm.apply(ds, v["aifs"])
        out["AIFS + seasonal QM"] = sqm.apply(ds, v["aifs"])
    else:
        ab = AdditiveBias().fit(fit_on, v["aifs"], v["era5"])
        qm = QuantileMapping(bounded=False).fit(fit_on, v["aifs"], v["era5"])
        out["AIFS + bias correction"] = ab.apply(ds, v["aifs"])
        out["AIFS + quantile mapping"] = qm.apply(ds, v["aifs"])
    print(f"  fitted and applied baselines in {time.time() - t0:.0f} s")
    return common_cases(out, ds[obs_var])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="rain")
    p.add_argument("--obs", choices=["era5", "imerg"], default="era5",
                   help="observations to score against (fitting always uses ERA5; IMERG is rain only)")
    p.add_argument("--data", default=None, help="path to the aligned file (default: $C4_DATA/shared)")
    p.add_argument("--out", default=str(RESULTS))
    a = p.parse_args(argv)
    if a.variable == "temperature" and a.obs != "era5":
        raise SystemExit("temperature is scored against ERA5 only")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading aligned {a.variable} ...")
    ds = load_aligned(a.variable, a.data)
    train, test = select(ds, "train"), select(ds, "test")
    print(f"  train: {train.sizes['init_time']} start dates, test: {test.sizes['init_time']}")

    obs_var = VARS[a.variable][a.obs]
    events = events_for(a.variable, train, obs_var)
    methods = corrected_forecasts(test, obs_var, fit_on=train, variable=a.variable)
    weights = region_weights(test)
    cont, cat, summary = score(methods, test[obs_var].where(methods["AIFS"].notnull()), weights,
                               test_periods(test), events)

    prefix = "" if a.variable == "rain" else "temp_"
    suffix = "" if a.obs == "era5" else f"_vs_{a.obs}"
    cont.to_csv(out / f"{prefix}baselines_continuous{suffix}.csv", index=False)
    cat.to_csv(out / f"{prefix}baselines_categorical{suffix}.csv", index=False)
    summary.to_csv(out / f"{prefix}baselines_summary{suffix}.csv", index=False)
    figure(cont, out / f"fig_{prefix}baselines_lead{suffix}.png", a.obs.upper(), UNITS[a.variable])

    print_summary(summary, cat, a.obs.upper(), events)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
