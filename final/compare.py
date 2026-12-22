"""Score every saved prediction on identical cases: the final O4 comparison (and O1/O2 for raw models).

    python final/compare.py --variable temperature
    python final/compare.py --variable rain --obs era5
    python final/compare.py --variable rain --obs imerg

Methods: every file in $C4_DATA/processed/final/<variable>/ (export_existing.py: raw AIFS,
raw IFS, baselines, U-Net; train_gnn.py: GNN). Fairness, all handled here once:
  cases      only (start date, lead day, grid point) that EVERY method and the reference have
             (rain: by default also only where ERA5 and IMERG both exist, so the two
             references are scored on the same sample, as in the rain scorecards)
  regions    the shared c4.masks: Pakistan (1,306 points) and its four sub-regions
  bootstrap  5-day moving blocks of start dates, 1000 draws, the same draws for every method
             (paired differences), as in c4.metrics / scoring.py
  events     fixed thresholds AND the 1991-2020 climatological ones the TA asked for:
               rain        >= 25 mm, >= 50 mm, >= the point's ERA5 1991-2020 wet-day 95th percentile
               temperature >= 40 C, >= 45 C, >= the point's 1991-2020 calendar-day 95th percentile
                           of sampled Tmax (P1's file; April-June valid dates only)
             points without a threshold are left out of that event's table (not counted as
             correct negatives)
Continuous scores and the RMSE change versus raw AIFS and versus the seasonal baseline come
from model/scripts/scoring.py unchanged; the extreme-event tables with intervals are new here.
For files from the GNN quantile head, CRPS (from the quantiles) and Brier scores are added;
a point forecast's CRPS is its MAE, so the two are directly comparable.

Writes results/final/<variable>_<obs>_*.csv and <variable>_<obs>_headline.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from c4.metrics import (block_bootstrap_indices, categorical_scores, contingency,  # noqa: E402
                        interval, resample_sums)

N_BOOT, BLOCK = 1000, 5
GRID = ("lat", "lon")


# ----------------------------------------------------------------------------- extreme events
def event_table(methods: dict, obs: xr.DataArray, events: dict, weights: xr.DataArray,
                idx: np.ndarray) -> pd.DataFrame:
    """Contingency scores per method, region and event: per lead day, and pooled over lead
    days 1-10 with 95% intervals (and the paired SEDI / frequency-bias change vs raw AIFS)."""
    rows = []
    keys = ["hit_rate", "far", "freq_bias", "csi", "sedi"]
    for ev, thr in events.items():
        has_thr = xr.ones_like(obs, dtype=bool) if np.isscalar(thr) else thr.notnull()
        for region in weights["region"].values:
            w = weights.sel(region=region, drop=True) * has_thr
            tables = {m: contingency(f, obs, thr, GRID, w) for m, f in methods.items()}  # (init, lead)
            pooled = {m: t.sum("lead_day") for m, t in tables.items()}                   # (init,)
            boot = {m: categorical_scores(resample_sums(t, idx)) for m, t in pooled.items()}
            for m, t in tables.items():
                per_lead = categorical_scores(t.sum("init_time"))
                counts = t.sum("init_time")
                for lead in per_lead["lead_day"].values:
                    r = {"method": m, "event": ev, "region": region, "lead_day": int(lead)}
                    r.update({k: float(per_lead[k].sel(lead_day=lead)) for k in ["base_rate"] + keys})
                    r["observed_events"] = float((counts["hits"] + counts["misses"]).sel(lead_day=lead))
                    rows.append(r)
                est = categorical_scores(pooled[m].sum("init_time"))
                r = {"method": m, "event": ev, "region": region, "lead_day": "1-10"}
                r.update({k: float(est[k]) for k in ["base_rate"] + keys})
                tot = pooled[m].sum("init_time")
                r["observed_events"] = float(tot["hits"] + tot["misses"])
                for k in keys:
                    ci = interval(boot[m][k])
                    r[f"{k}_lo"], r[f"{k}_hi"] = float(ci["lo"]), float(ci["hi"])
                for k in ("sedi", "freq_bias"):
                    d = interval(boot[m][k] - boot["AIFS"][k])
                    r[f"{k}_minus_aifs"] = r[k] - float(categorical_scores(pooled["AIFS"].sum("init_time"))[k])
                    r[f"{k}_minus_aifs_lo"], r[f"{k}_minus_aifs_hi"] = float(d["lo"]), float(d["hi"])
                rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- probabilistic (quantile head)
def _crps_weights(taus: np.ndarray) -> np.ndarray:
    """Weights so that CRPS ~ 2 * sum_m w_m * QS_m (quantile-score integral over tau)."""
    t = np.concatenate([[0.0], taus, [1.0]])
    return (t[2:] - t[:-2]) / 2.0


def exceed_prob(q: np.ndarray, taus: np.ndarray, thr, lower: float | None = 0.0) -> np.ndarray:
    """P(y >= thr) from quantiles q (..., Q) with a piecewise-linear CDF through (q_m, tau_m);
    F = 0 at `lower` (rain: 0 mm), linear extrapolation above the last quantile up to F = 1."""
    thr = np.broadcast_to(thr, q.shape[:-1])
    Q = q.shape[-1]
    x = [np.full(q.shape[:-1], lower if lower is not None else -np.inf)] + [q[..., m] for m in range(Q)]
    span = np.maximum(q[..., -1] - q[..., -2], 1e-6) * (1 - taus[-1]) / (taus[-1] - taus[-2])
    x.append(q[..., -1] + span)
    f = [0.0] + list(taus) + [1.0]
    F = np.zeros(q.shape[:-1])
    for m in range(len(x) - 1):
        lo, hi = x[m], x[m + 1]
        inside = (thr > lo) & (thr <= hi)
        frac = np.where(hi > lo, (thr - lo) / np.where(hi > lo, hi - lo, 1.0), 1.0)
        F = np.where(inside, f[m] + frac * (f[m + 1] - f[m]), F)
    F = np.where(thr > x[-1], 1.0, F)
    return 1.0 - F


def prob_table(methods: dict, qfiles: dict, obs: xr.DataArray, events: dict, w_pak: xr.DataArray,
               idx: np.ndarray) -> pd.DataFrame:
    """CRPS (point forecasts: MAE) and Brier score per event, Pakistan, pooled over leads,
    with paired 95% intervals of the change vs raw AIFS. Point forecasts give 0/1 probabilities."""
    o = obs.transpose("init_time", "lead_day", "lat", "lon").values
    w = (w_pak.broadcast_like(obs.isel(init_time=0, lead_day=0, drop=True)).transpose("lat", "lon").values)
    # thresholds as plain numbers or numpy maps (lat, lon), so they broadcast against numpy arrays
    events = {ev: (float(t) if np.isscalar(t) else t.transpose(*[d for d in ("init_time", "lead_day", "lat", "lon")
                                                                   if d in t.dims]).values)
              for ev, t in events.items()}
    sums = {}
    forecasts = {m: ("point", f.transpose("init_time", "lead_day", "lat", "lon").values) for m, f in methods.items()}
    for m, qa in qfiles.items():
        forecasts[m] = ("quantile", qa)
    for m, (kind, f) in forecasts.items():
        if kind == "point":
            valid = np.isfinite(f) & np.isfinite(o)
            crps = np.abs(f - o)
            probs = {ev: (f >= thr).astype(float) for ev, thr in events.items()}
        else:
            qv = f["q"]                                       # (init, lead, lat, lon, Q)
            taus = f["taus"]
            valid = np.isfinite(qv).all(-1) & np.isfinite(o)
            e = o[..., None] - qv
            qs = np.maximum(taus * e, (taus - 1) * e)
            crps = 2.0 * (qs * _crps_weights(taus)).sum(-1)
            probs = {ev: exceed_prob(qv, taus, thr) for ev, thr in events.items()}
        ww = np.where(valid, w[None, None], 0.0)
        s = {"w": (ww).sum((1, 2, 3)), "crps": (np.nan_to_num(crps) * ww).sum((1, 2, 3))}
        for ev, t in events.items():
            has = np.broadcast_to(np.isfinite(t), o.shape)
            y = (o >= t).astype(float)
            wv = np.where(has, ww, 0.0)
            s[f"w_{ev}"] = wv.sum((1, 2, 3))
            s[f"bs_{ev}"] = (np.nan_to_num((probs[ev] - y) ** 2) * wv).sum((1, 2, 3))
        sums[m] = s

    def score(s, sel):
        out = {"crps": s["crps"][sel].sum(-1) / s["w"][sel].sum(-1)}
        for ev in events:
            out[f"brier_{ev}"] = s[f"bs_{ev}"][sel].sum(-1) / s[f"w_{ev}"][sel].sum(-1)
        return out

    full = slice(None)
    ref_b = score(sums["AIFS"], idx)
    rows = []
    for m, s in sums.items():
        est, b = score(s, full), score(s, idx)
        r = {"method": m, "type": forecasts[m][0]}
        for k in est:
            r[k] = float(est[k])
            d = b[k] - ref_b[k]
            r[f"{k}_minus_aifs"] = float(est[k] - score(sums["AIFS"], full)[k])
            r[f"{k}_minus_aifs_lo"], r[f"{k}_minus_aifs_hi"] = (float(x) for x in np.nanpercentile(d, [2.5, 97.5]))
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def _md(df: pd.DataFrame, index: bool = True) -> str:
    try:
        return df.to_markdown(index=index)          # needs the optional 'tabulate' package
    except ImportError:
        return "```\n" + df.to_string(index=index) + "\n```"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variable", choices=["rain", "temperature"], default="rain")
    p.add_argument("--obs", choices=["era5", "imerg"], default="era5")
    p.add_argument("--sample", choices=["common", "each"], default="common",
                   help="rain: score only where ERA5 and IMERG both exist (default), or each on its own")
    p.add_argument("--allow-provisional", action="store_true",
                   help="use the provisional rain thresholds if the 1991-2020 file is missing (NOT for the report)")
    p.add_argument("--exclude", default="SMOKE", help="skip prediction files whose tag contains this")
    a = p.parse_args(argv)
    rain = a.variable == "rain"
    if not rain and a.obs != "era5":
        raise SystemExit("temperature is scored against ERA5 only (station checks are separate)")

    import modeldata as md
    import scoring as S

    v = md.VARS[a.variable]
    ds = md.load_aligned(a.variable)
    test = md.select(ds, "test")
    obs = test[v[a.obs]]
    if rain and a.sample == "common":
        obs = obs.where(test[v["era5"]].notnull() & test[v["imerg"]].notnull())

    preds = {m: da for m, da in common.load_preds(a.variable).items()
             if not (a.exclude and a.exclude in da.attrs.get("tag", ""))}
    if "AIFS" not in preds:
        raise SystemExit("no raw AIFS prediction file: run final/export_existing.py first")
    aligned = {}
    for m, da in preds.items():
        da = da.reindex(init_time=test["init_time"].values)
        aligned[m] = common.on_grid(da, test)
    methods = S.common_cases(aligned, obs)
    obs_c = obs.where(methods["AIFS"].notnull())
    families = {m: preds[m].attrs.get("family", m) for m in methods}
    print(f"{len(methods)} methods, {test.sizes['init_time']} test start dates, reference {a.obs.upper()}")

    weights = S.region_weights(test)
    periods = md.test_periods(test)
    reference = "AIFS + bias correction" if not rain else "AIFS + linear scaling"
    reference = reference if reference in methods else None
    fixed_events = S.events_for(a.variable, md.select(ds, "train"), v["era5"])
    cont, cat_fixed, summary = S.score(methods, obs_c, weights, periods, fixed_events, reference)

    if rain:
        thr_map, thr_label = common.rain_p95_map(a.allow_provisional)
        events = {thr_label: common.on_grid(thr_map, test), "25mm": 25.0, "50mm": 50.0}
    else:
        events = {"p95_1991-2020_AMJ": common.temp_p95_by_valid_date(test["valid_date"]).pipe(common.on_grid, test),
                  "40C": 40.0, "45C": 45.0}
    idx = block_bootstrap_indices(test.sizes["init_time"], block=BLOCK, n_boot=N_BOOT)
    print("extreme-event tables ...")
    ev = event_table(methods, obs_c, events, weights, idx)

    prob = None
    qfiles = {}
    for qf in sorted(common.pred_dir(a.variable).glob("*_quantiles.nc")):
        if a.exclude and a.exclude in qf.name:
            continue
        with xr.open_dataset(qf) as qd:
            qa = qd["quantiles"].load()
        qa = common.on_grid(qa.reindex(init_time=test["init_time"].values), test)
        keep = methods["AIFS"].notnull()
        qa = qa.where(keep)
        qfiles[f"{qa.attrs.get('method', qf.stem)} [full distribution]"] = {
            "q": qa.transpose("init_time", "lead_day", "lat", "lon", "quantile").values,
            "taus": np.asarray(qa["quantile"].values, dtype=float)}
    if rain:
        print("CRPS and Brier scores ...")
        w_pak = weights.sel(region="pakistan", drop=True)
        prob = prob_table(methods, qfiles, obs_c, events, w_pak, idx)

    out = common.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.variable}_{a.obs}" + ("" if a.sample == "common" or not rain else "_each")
    for df in (cont, cat_fixed, summary, ev):
        df.insert(1, "family", df["method"].map(families))
    cont.to_csv(out / f"{stem}_continuous.csv", index=False)
    cat_fixed.to_csv(out / f"{stem}_categorical_fixed_oldevents.csv", index=False)
    summary.to_csv(out / f"{stem}_summary.csv", index=False)
    ev.to_csv(out / f"{stem}_extremes.csv", index=False)
    if prob is not None:
        prob.to_csv(out / f"{stem}_probabilistic.csv", index=False)

    # --- headline: Pakistan, whole test period, mean over lead days, seeds averaged per family
    sm = summary[(summary.region == "pakistan") & (summary.period == "all")]
    cols = ["rmse", "bias", "rmse_minus_aifs", "rmse_minus_aifs_lo", "rmse_minus_aifs_hi"]
    if reference:
        cols += ["rmse_minus_ref", "rmse_minus_ref_lo", "rmse_minus_ref_hi"]
    head = sm.groupby("family", sort=False)[cols].mean()
    head.insert(0, "n_seeds", sm.groupby("family", sort=False).size())
    evp = ev[(ev.region == "pakistan") & (ev.lead_day == "1-10")]
    for e in events:
        sub = evp[evp.event == e].groupby("family", sort=False)[["freq_bias", "sedi", "sedi_minus_aifs"]].mean()
        sub = sub.reindex(head.index)
        head[f"FB_{e}"], head[f"SEDI_{e}"], head[f"dSEDI_{e}"] = (sub["freq_bias"].values, sub["sedi"].values,
                                                                  sub["sedi_minus_aifs"].values)
    reg = summary[summary.period == "all"].groupby(["family", "region"], sort=False)["rmse"].mean().unstack()
    head.to_csv(out / f"{stem}_headline.csv")
    reg.to_csv(out / f"{stem}_rmse_by_region.csv")
    with open(out / f"{stem}_headline.md", "w", encoding="utf-8") as fh:
        fh.write(f"# {a.variable} vs {a.obs.upper()}, test Mar-Sep 2026, Pakistan, mean over lead days 1-10\n\n")
        fh.write("Seeds averaged within each family; intervals are those of the individual runs, averaged "
                 "(see *_summary.csv / *_extremes.csv for each run).\n\n")
        fh.write(_md(head.round(3)) + "\n\n## RMSE by region\n\n" + _md(reg.round(3)) + "\n")
        if prob is not None:
            fh.write("\n## Probabilistic (Pakistan, pooled leads)\n\n" + _md(prob.round(4), index=False) + "\n")
    print(head.round(3).to_string())
    print(f"\nwrote {out}/{stem}_*")


if __name__ == "__main__":
    main()
