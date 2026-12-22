"""Extra analyses for the final report, from files that already exist (no training, CPU only).

    python final/extras.py                    # everything
    python final/extras.py --parts dist h1    # some of: dist h1 h2 case

dist  Distributional rain, judged fairly. A simple statistical distribution as a baseline:
      "error dressing" = AIFS + the quantiles of AIFS's training-period errors (ERA5 - AIFS),
      per grid point, lead day (+-1 day pooled) and season, floored at 0 mm, at the same 8
      quantile levels as the GNN. CRPS of every distribution and of the point forecasts (a point
      forecast's CRPS is its MAE), with paired 95% block-bootstrap intervals against the dressing
      baseline and against raw AIFS; calibration (how often the observation falls below each
      quantile; coverage of the 90% interval), on all days and on wet days (>= 1 mm);
      against ERA5 and IMERG.
h1    H1, error vs terrain. RMSE of raw AIFS and IFS by ERA5 elevation band and lead day over
      the whole record; rank correlation of each point's RMSE with elevation and roughness;
      RMSE change of each correction (vs the seasonal baseline) by elevation band, test period.
h2    H2, hottest days. Temperature bias on each point's hottest 10% of days (ERA5, whole
      record; and April-June only) vs the overall bias, AIFS and IFS by lead day, with a
      paired interval for AIFS - IFS.
case  A 2026 test-period case: the hottest (temperature) and wettest (rain) Pakistan-mean day of
      the test period, lead day 3 by default: ERA5, then forecast-minus-ERA5 maps for raw AIFS,
      raw IFS, U-Net, GNN and two-level GNN (seed 0 of each).

Same cases, masks (1,306 points, 4 regions), seasons and bootstrap (5-day blocks of start dates,
1000 draws) as compare.py. Writes results/final/extras/*.csv and results/final/figures/*.png.
"""
from __future__ import annotations

import argparse
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

from c4.metrics import area_weights, block_bootstrap_indices  # noqa: E402

OUT = common.RESULTS / "extras"
FIG = common.RESULTS / "figures"
SEASONS = ["DJF", "MAM", "JJAS", "ON"]
N_BOOT, BLOCK = 1000, 5
# Okabe-Ito (colour-blind safe); one colour per method throughout
COL = {"AIFS": "#0072B2", "IFS": "#E69F00", "U-Net": "#009E73", "GNN": "#CC79A7",
       "two-level GNN": "#D55E00", "baseline": "#6B6B6B"}
MARK = {"AIFS": "o", "IFS": "s", "U-Net": "^", "GNN": "D", "two-level GNN": "v", "baseline": "x"}


# ----------------------------------------------------------------------------- helpers
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path)
    w, h = fig.get_size_inches()
    print(f"  figure -> {path}  ({w:.1f} x {h:.1f} in)")


def family_files(variable: str, family: str) -> list[Path]:
    pat = re.compile(rf"^{re.escape(family)}(_seed\d+)?$")
    return [p for p in sorted(common.pred_dir(variable).glob("*.nc")) if pat.match(p.stem)]


def load_pred(path: Path, test: xr.Dataset) -> xr.DataArray:
    with xr.open_dataset(path) as d:
        da = d["pred"].load()
    return common.on_grid(da.reindex(init_time=test["init_time"].values), test).transpose(
        "init_time", "lead_day", "lat", "lon")


def masks_for(ds: xr.Dataset):
    from c4.masks import masks_dataset
    m = masks_dataset(ds["lat"].values, ds["lon"].values)
    pak = m["pakistan"].assign_coords(lat=ds["lat"].values, lon=ds["lon"].values)
    reg = m["regions"].assign_coords(lat=ds["lat"].values, lon=ds["lon"].values)
    elev = m["elevation"].assign_coords(lat=ds["lat"].values, lon=ds["lon"].values)
    rough = m["roughness"].assign_coords(lat=ds["lat"].values, lon=ds["lon"].values)
    return pak, reg, elev, rough


def boot_ci(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- dist
def dressing_quantiles(train: xr.Dataset, test: xr.Dataset, taus: np.ndarray, min_n: int = 30) -> np.ndarray:
    """(init, lead, lat, lon, Q) quantiles of AIFS + training errors, per season and lead (+-1)."""
    import modeldata as md
    r = (train["tp24_era5"] - train["tp24_aifs"]).transpose("init_time", "lead_day", "lat", "lon")
    s_tr = md.season_grid(train)
    leads = list(train["lead_day"].values)
    aifs = test["tp24_aifs"].transpose("init_time", "lead_day", "lat", "lon").values
    s_te = md.season_grid(test).transpose("init_time", "lead_day").values
    out = np.full(aifs.shape + (taus.size,), np.nan, dtype="float32")
    for j, k in enumerate(leads):
        near = [x for x in leads if abs(x - k) <= 1]
        rk, sk = r.sel(lead_day=near), s_tr.sel(lead_day=near)
        allq = rk.stack(case=("init_time", "lead_day")).quantile(taus, dim="case", skipna=True)
        for s in SEASONS:
            sel = s_te[:, j] == s
            if not sel.any():
                continue
            rs = rk.where(sk == s).stack(case=("init_time", "lead_day"))
            n = rs.notnull().sum("case")
            qs = rs.quantile(taus, dim="case", skipna=True).where(n >= min_n, allq)
            add = qs.transpose("lat", "lon", "quantile").values
            out[sel, j] = aifs[sel, j][..., None] + add[None]
    out = np.sort(np.clip(out, 0, None), axis=-1)
    return out


def part_dist() -> None:
    print("\n=== dist: distributional rain vs a statistical baseline ===")
    import modeldata as md
    from compare import _crps_weights
    ds = md.load_aligned("rain")
    train, test = md.select(ds, "train"), md.select(ds, "test")
    pak, _, _, _ = masks_for(test)
    w = area_weights(test["lat"].values, pak).transpose("lat", "lon").values

    qfiles = [p for p in sorted(common.pred_dir("rain").glob("*_quantiles.nc")) if "SMOKE" not in p.name]
    if not qfiles:
        raise SystemExit("no *_quantiles.nc files: run the dist / hierrain steps first")
    dists, taus = {}, None
    for p in qfiles:
        with xr.open_dataset(p) as d:
            qa = d["quantiles"].load()
        qa = common.on_grid(qa.reindex(init_time=test["init_time"].values), test)
        t = np.asarray(qa["quantile"].values, float)
        taus = t if taus is None else taus
        if not np.allclose(t, taus):
            raise SystemExit(f"{p.name} has other quantile levels")
        fam = common.family_of(p.stem[: -len("_quantiles")])
        label = "two-level GNN" if fam.startswith("hgnn") else ("U-Net" if fam.startswith("unet") else "GNN")
        dists.setdefault(label, []).append(qa.transpose("init_time", "lead_day", "lat", "lon", "quantile").values)
    print(f"  quantile levels {taus.tolist()}; GNN distributions: { {k: len(v) for k, v in dists.items()} }")
    dists["baseline"] = [dressing_quantiles(train, test, taus)]

    points = {"AIFS": [test["tp24_aifs"].transpose("init_time", "lead_day", "lat", "lon").values]}
    for label, fam in (("U-Net", "unet_quantile_amount10mm"), ("GNN", "gnn_quantile_amount10mm"),
                       ("two-level GNN", "hgnn_quantile_amount10mm")):
        files = family_files("rain", fam)
        if files:
            points[label] = [load_pred(f, test).values for f in files]

    valid = np.isfinite(points["AIFS"][0])
    for arrs in list(dists.values()) + list(points.values()):
        for a in arrs:
            valid &= np.isfinite(a).all(-1) if a.ndim == 5 else np.isfinite(a)
    idx = block_bootstrap_indices(test.sizes["init_time"], block=BLOCK, n_boot=N_BOOT)
    tw = _crps_weights(taus)
    i05, i95 = (int(np.argmin(np.abs(taus - x))) for x in (0.05, 0.95))

    rows, cal = [], []
    for obs_name in ("era5", "imerg"):
        o_da = test[f"tp24_{obs_name}"].where(test["tp24_era5"].notnull() & test["tp24_imerg"].notnull())
        o = o_da.transpose("init_time", "lead_day", "lat", "lon").values
        ok = valid & np.isfinite(o)
        ww = np.where(ok, w[None, None], 0.0)
        wsum = ww.sum((1, 2, 3))

        def per_init(score):                       # (init,) weighted sums of a per-case score
            return (np.nan_to_num(score) * ww).sum((1, 2, 3))

        sums = {}
        for label, arrs in points.items():
            sums[(label, "point")] = [per_init(np.abs(a - o)) for a in arrs]
        for label, arrs in dists.items():
            res = []
            for q in arrs:
                e = o[..., None] - q
                qs = np.maximum(taus * e, (taus - 1) * e)
                res.append(per_init(2.0 * (qs * tw).sum(-1)))
                for subset, sel in (("all days", ok), ("wet days (>= 1 mm)", ok & (o >= 1.0))):
                    wsel = np.where(sel, w[None, None], 0.0)
                    tot = wsel.sum()
                    row = {"obs": obs_name, "method": label, "subset": subset}
                    for m_, t in enumerate(taus):
                        row[f"frac_below_q{t:g}"] = float((wsel * (o <= q[..., m_])).sum() / tot)
                    inside = (o >= q[..., i05]) & (o <= q[..., i95])
                    row["coverage_90pct_interval"] = float((wsel * inside).sum() / tot)
                    width = np.nan_to_num(q[..., i95] - q[..., i05])      # blank outside the split
                    row["mean_width_90pct_mm"] = float((wsel * width).sum() / tot)
                    cal.append(row)
            sums[(label, "distribution")] = res

        def score(slist, sel):                      # seed-mean CRPS, point or per draw
            vals = [s[sel].sum(-1) / wsum[sel].sum(-1) for s in slist]
            return sum(vals) / len(vals)

        full = slice(None)
        refs = [("aifs", sums[("AIFS", "point")]), ("baseline", sums[("baseline", "distribution")])]
        if ("U-Net", "distribution") in sums:             # paired: same head, convolution vs graph
            refs.append(("unet_dist", sums[("U-Net", "distribution")]))
        for (label, kind), slist in sums.items():
            est, b = score(slist, full), score(slist, idx)
            r = {"obs": obs_name, "method": label, "type": kind, "seeds": len(slist), "crps_mm": float(est)}
            for name, ref in refs:
                r[f"minus_{name}"] = float(est - score(ref, full))
                r[f"minus_{name}_lo"], r[f"minus_{name}_hi"] = boot_ci(b - score(ref, idx))
            rows.append(r)

    OUT.mkdir(parents=True, exist_ok=True)
    crps = pd.DataFrame(rows)
    calib = pd.DataFrame(cal).groupby(["obs", "method", "subset"], sort=False).mean().reset_index()
    crps.to_csv(OUT / "dist_crps.csv", index=False)
    calib.to_csv(OUT / "dist_calibration.csv", index=False)
    print(crps.round(3).to_string(index=False))
    print(calib[["obs", "method", "subset", "coverage_90pct_interval", "mean_width_90pct_mm"]].round(3).to_string(index=False))

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, obs_name in zip(axes, ("era5", "imerg")):
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, zorder=0)
        for label in ("baseline", "U-Net", "GNN", "two-level GNN"):
            sub = calib[(calib.obs == obs_name) & (calib.method == label) & (calib.subset == "wet days (>= 1 mm)")]
            if sub.empty:
                continue
            ys = [float(sub[f"frac_below_q{t:g}"].iloc[0]) for t in taus]
            name = "error dressing (statistical)" if label == "baseline" else f"{label}, multi-quantile"
            ax.plot(taus, ys, marker=MARK[label], ms=4, lw=1.2, color=COL[label], label=name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Quantile level")
        ax.set_title(f"Against {obs_name.upper()}")
    axes[0].set_ylabel("Fraction below quantile")
    axes[0].text(0.02, 0.98, "on the grey line = calibrated", transform=axes[0].transAxes, va="top", fontsize=8,
                 color="#6B6B6B")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.15, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Rain quantile forecasts on wet days, test Mar-Sep 2026", x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    save(fig, "dist_calibration.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- h1
BANDS = [(-1e9, 500, "< 500 m"), (500, 1500, "500-1500 m"), (1500, 1e9, "> 1500 m")]
CORR = {"temperature": [("baseline", "temp_bias_correction"), ("U-Net", "temp_unet_mse_ifs"),
                        ("GNN", "temp_gnn_mse_ifs"), ("two-level GNN", "temp_hgnn_mse_ifs"),
                        ("U-Net (AIFS only)", "temp_unet_mse"), ("GNN (AIFS only)", "temp_gnn_mse"),
                        ("two-level GNN (AIFS only)", "temp_hgnn_mse")],
        "rain": [("baseline", "linear_scaling"), ("U-Net", "unet_quantile_amount10mm"),
                 ("GNN", "gnn_quantile_amount10mm"), ("two-level GNN", "hgnn_quantile_amount10mm")]}


def band_masks(elev, pak):
    return {lab: (pak & (elev >= lo) & (elev < hi)) for lo, hi, lab in BANDS}


def band_rmse(mse_pt: xr.DataArray, bm: dict, lat) -> dict:
    out = {}
    for lab, m in bm.items():
        w = area_weights(lat, m)
        out[lab] = float(np.sqrt((mse_pt * w).sum(("lat", "lon")) / w.sum()))
    return out


def part_h1() -> None:
    print("\n=== h1: error vs terrain ===")
    import modeldata as md
    from scipy.stats import spearmanr
    plt = style()
    rows, corr_rows, gain_rows = [], [], []
    figdata = {}
    for variable in ("temperature", "rain"):
        v = md.VARS[variable]
        ds = md.load_aligned(variable)
        pak, _, elev, rough = masks_for(ds)
        bm = band_masks(elev, pak)
        npts = {lab: int(m.sum()) for lab, m in bm.items()}
        o = ds[v["era5"]]
        for model, var in (("AIFS", v["aifs"]), ("IFS", v["ifs"])):
            f = ds[var]
            both = f.notnull() & o.notnull()
            mse = ((f - o) ** 2).where(both).mean("init_time")          # (lead, lat, lon), whole record
            for lead in mse["lead_day"].values:
                br = band_rmse(mse.sel(lead_day=lead), bm, ds["lat"].values)
                for lab, val in br.items():
                    rows.append({"variable": variable, "model": model, "lead_day": int(lead), "band": lab,
                                 "points": npts[lab], "rmse": val})
            pt = np.sqrt(mse.mean("lead_day")).where(pak)
            ok = np.isfinite(pt.values)
            for name, fld in (("elevation", elev), ("roughness", rough)):
                rho, pval = spearmanr(pt.values[ok], fld.values[ok])
                corr_rows.append({"variable": variable, "model": model, "against": name,
                                  "spearman_rho": float(rho), "p_value": float(pval), "points": int(ok.sum())})
        # corrections, test period, by band (seed-mean MSE)
        test = md.select(ds, "test")
        ot = test[v["era5"]]
        if variable == "rain":
            ot = ot.where(test[v["era5"]].notnull() & test[v["imerg"]].notnull())
        res = {}
        for label, fam in [("AIFS", None)] + CORR[variable]:
            arrs = [test[v["aifs"]].transpose("init_time", "lead_day", "lat", "lon")] if fam is None else \
                   [load_pred(p, test) for p in family_files(variable, fam)]
            if not arrs:
                continue
            mses = [((a - ot) ** 2).mean(("init_time", "lead_day")) for a in arrs]
            res[label] = band_rmse(sum(mses) / len(mses), bm, test["lat"].values)
        for label, br in res.items():
            for lab, val in br.items():
                gain_rows.append({"variable": variable, "method": label, "band": lab, "points": npts[lab],
                                  "rmse_test": val, "minus_baseline": val - res["baseline"][lab]})
        figdata[variable] = res

    OUT.mkdir(parents=True, exist_ok=True)
    t1, t2, t3 = pd.DataFrame(rows), pd.DataFrame(corr_rows), pd.DataFrame(gain_rows)
    t1.to_csv(OUT / "h1_rmse_by_elevation_lead.csv", index=False)
    t2.to_csv(OUT / "h1_rank_correlation.csv", index=False)
    t3.to_csv(OUT / "h1_corrections_by_elevation.csv", index=False)
    print(t2.round(3).to_string(index=False))
    print(t3.round(3).to_string(index=False))

    # figure: (a, b) raw error growth by band; (c, d) correction gain by band
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    band_cols = ["#9ECAE1", "#4292C6", "#08306B"]
    units = {"temperature": "°C", "rain": "mm / 24 h"}
    names = {"temperature": "Max temp.", "rain": "Rain"}
    for col, variable in enumerate(("temperature", "rain")):
        ax = axes[0, col]
        for (lo, hi, lab), c in zip(BANDS, band_cols):
            for model, ls in (("AIFS", "-"), ("IFS", "--")):
                sub = t1[(t1.variable == variable) & (t1.model == model) & (t1.band == lab)]
                ax.plot(sub.lead_day, sub.rmse, ls=ls, color=c, marker="o" if model == "AIFS" else "s", ms=3, lw=1.1)
        ax.set_xlabel("Lead day")
        ax.set_ylabel(f"RMSE ({units[variable]})")
        ax.set_title(f"{names[variable]}, raw models")
        ax.margins(0.04)
        ax = axes[1, col]
        res = figdata[variable]
        methods = [m for m in ("U-Net", "GNN", "two-level GNN") if m in res]
        xs = np.arange(len(BANDS))
        for i, m in enumerate(methods):
            ys = [res[m][lab] - res["baseline"][lab] for _, _, lab in BANDS]
            ax.plot(xs + (i - 1) * 0.12, ys, ls="none", marker=MARK[m], ms=5, color=COL[m], label=m)
        ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
        ax.set_xticks(xs, [lab for _, _, lab in BANDS])
        ax.set_xlabel("ERA5 elevation")
        ax.set_ylabel(f"RMSE change ({units[variable]})")
        ref = "bias correction" if variable == "temperature" else "linear scaling"
        ax.set_title(f"{names[variable]}, vs {ref}")
        ax.margins(x=0.15, y=0.1)
    for ax, letter in zip(axes.ravel(), "abcd"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    top = [Line2D([], [], color=c, lw=2) for c in band_cols] + \
          [Line2D([], [], color="k", ls="-", marker="o", ms=3), Line2D([], [], color="k", ls="--", marker="s", ms=3)]
    fig.legend(top, [lab for _, _, lab in BANDS] + ["AIFS", "IFS"], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.0))
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=2.0, w_pad=3.0)
    save(fig, "h1_terrain.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- h2
def part_h2() -> None:
    print("\n=== h2: hottest-day bias ===")
    import modeldata as md
    ds = md.load_aligned("temperature")
    v = md.VARS["temperature"]
    pak, reg, _, _ = masks_for(ds)
    o = ds[v["era5"]]
    day1 = o.sel(lead_day=1)                                  # valid date = start date: each day once
    thr = day1.quantile(0.9, dim="init_time").drop_vars("quantile")
    hot = o >= thr
    month = xr.DataArray(pd.DatetimeIndex(ds["valid_date"].values.ravel()).month.values.reshape(ds["valid_date"].shape),
                         dims=ds["valid_date"].dims, coords=ds["valid_date"].coords)
    idx = block_bootstrap_indices(ds.sizes["init_time"], block=BLOCK, n_boot=N_BOOT)
    regions = {"pakistan": pak, **{r: reg.sel(region=r, drop=True) for r in reg["region"].values}}
    rows = []
    for season, smask in (("all year", xr.ones_like(month, dtype=bool)), ("April-June", (month >= 4) & (month <= 6))):
        for rname, rm in regions.items():
            w = area_weights(ds["lat"].values, rm)
            sums = {}
            for model, var in (("AIFS", v["aifs"]), ("IFS", v["ifs"])):
                e = (ds[var] - o).where(smask)
                for subset, cond in (("all days", xr.ones_like(hot)), ("hottest 10%", hot)):
                    ww = (w * cond * e.notnull()).fillna(0)
                    num = (e.fillna(0) * ww).sum(("lat", "lon")).transpose("init_time", "lead_day").values
                    den = ww.sum(("lat", "lon")).transpose("init_time", "lead_day").values
                    sums[(model, subset)] = (num, den)
            for subset in ("all days", "hottest 10%"):
                (na, da), (ni, di) = sums[("AIFS", subset)], sums[("IFS", subset)]
                for j, lead in enumerate(ds["lead_day"].values):
                    ba, bi = na[:, j].sum() / da[:, j].sum(), ni[:, j].sum() / di[:, j].sum()
                    bd = na[idx, j].sum(-1) / da[idx, j].sum(-1) - ni[idx, j].sum(-1) / di[idx, j].sum(-1)
                    lo, hi = boot_ci(bd)
                    rows.append({"season": season, "region": rname, "subset": subset, "lead_day": int(lead),
                                 "bias_AIFS": float(ba), "bias_IFS": float(bi), "AIFS_minus_IFS": float(ba - bi),
                                 "lo": lo, "hi": hi})
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "h2_hot_day_bias.csv", index=False)
    print(t[(t.region == "pakistan") & t.lead_day.isin([1, 5, 10])].round(2).to_string(index=False))

    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, season in zip(axes, ("all year", "April-June")):
        sub = t[(t.region == "pakistan") & (t.season == season)]
        for model in ("AIFS", "IFS"):
            for subset, ls in (("all days", "--"), ("hottest 10%", "-")):
                s = sub[sub.subset == subset]
                ax.plot(s.lead_day, s[f"bias_{model}"], ls=ls, marker=MARK[model], ms=3.5, lw=1.2,
                        color=COL[model], label=f"{model}, {subset}")
        ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
        ax.set_xlabel("Lead day")
        ax.set_title(f"Pakistan, {season}")
        ax.margins(0.04)
    axes[0].set_ylabel("Bias (°C)")
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Max temperature bias on each point's hottest 10% of days vs all days, 2025-26",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "h2_hot_day_bias.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- case
CASE = {"temperature": [("U-Net", "temp_unet_mse_ifs"), ("GNN", "temp_gnn_mse_ifs"),
                        ("two-level GNN", "temp_hgnn_mse_ifs")],
        "rain": [("U-Net", "unet_quantile_amount10mm"), ("GNN", "gnn_quantile_amount10mm"),
                 ("two-level GNN", "hgnn_quantile_amount10mm")]}


def part_case(lead: int) -> None:
    print(f"\n=== case: 2026 test-period cases, lead day {lead} ===")
    import modeldata as md
    plt = style()
    rows = []
    for variable in ("temperature", "rain"):
        v = md.VARS[variable]
        ds = md.load_aligned(variable)
        test = md.select(ds, "test")
        pak, _, _, _ = masks_for(test)
        w = area_weights(test["lat"].values, pak)
        day1 = test[v["era5"]].sel(lead_day=1)
        mean = (day1 * w).sum(("lat", "lon")) / w.sum()
        if variable == "temperature":
            m = pd.DatetimeIndex(test["init_time"].values).month
            mean = mean.where(xr.DataArray((m >= 4) & (m <= 6), dims="init_time", coords={"init_time": test["init_time"]}))
        day = pd.Timestamp(mean.idxmax("init_time").values)
        init = day - pd.Timedelta(days=lead - 1)
        if np.datetime64(init) not in test["init_time"].values:
            print(f"  {variable}: start {init.date()} not in the test split; skipped")
            continue
        sel = dict(init_time=np.datetime64(init), lead_day=lead)
        obs = test[v["era5"]].sel(**sel).where(pak)
        panels = [("ERA5", obs, None)]
        for label, var in (("AIFS", v["aifs"]), ("IFS", v["ifs"])):
            panels.append((label, test[var].sel(**sel).where(pak), None))
        for label, fam in CASE[variable]:
            p = common.pred_dir(variable) / f"{fam}.nc"
            if p.exists():
                panels.append((label, load_pred(p, test).sel(**sel).where(pak), None))
        unit = "°C" if variable == "temperature" else "mm"
        errs = [(lab, f - obs) for lab, f, _ in panels[1:]]
        lim = float(np.nanpercentile(np.abs(np.concatenate([e.values.ravel() for _, e in errs])), 98))
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4), layout="constrained")
        lat, lon = test["lat"].values, test["lon"].values
        aspect = 1 / np.cos(np.deg2rad(lat.mean()))
        for ax, (lab, fld) in zip(axes.ravel(), [("ERA5", obs)] + errs):
            if lab == "ERA5":
                cmap = "magma" if variable == "temperature" else "Blues"
                im0 = ax.pcolormesh(lon, lat, fld.values, cmap=cmap, shading="nearest")
                ax.set_title(f"ERA5\n(observed, {unit})")
            else:
                im1 = ax.pcolormesh(lon, lat, fld.values, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
                e = fld.values
                ok = np.isfinite(e)
                ww = np.broadcast_to(w.transpose("lat", "lon").values, e.shape)[ok]
                rmse = float(np.sqrt((ww * e[ok] ** 2).sum() / ww.sum()))
                f_ = e + obs.values
                r = float(np.corrcoef(f_[ok], obs.values[ok])[0, 1])
                ax.set_title(f"{lab}\nRMSE {rmse:.2g} {unit}, r {r:.2f}")
                rows.append({"variable": variable, "valid_date": str(day.date()), "lead_day": lead, "method": lab,
                             "rmse": rmse, "pattern_corr": r})
            ax.contour(lon, lat, pak.values.astype(float), levels=[0.5], colors="k", linewidths=0.5)
            ax.set_aspect(aspect)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.colorbar(im0, ax=axes[0, 0], location="bottom", shrink=0.8, label=f"ERA5 ({unit})")
        fig.colorbar(im1, ax=axes[1, :].tolist(), location="bottom", shrink=0.5,
                     label=f"Forecast minus ERA5 ({unit}), panels b-f")
        for ax, letter in zip(axes.ravel(), "abcdef"):
            ax.text(-0.03, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                    ha="right", va="bottom")
        what = "hottest" if variable == "temperature" else "wettest"
        fig.suptitle(f"{'Max temperature' if variable == 'temperature' else 'Rain'}: "
                     f"{what} day of the 2026 test period ({day.date()}), lead day {lead}",
                     x=0.01, ha="left", fontsize=9)
        save(fig, f"case_{variable}_{day.date()}_lead{lead}.png")
        plt.close(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "case_studies.csv", index=False)
    print(t.round(3).to_string(index=False))


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parts", nargs="+", default=["dist", "h1", "h2", "case"], choices=["dist", "h1", "h2", "case"])
    p.add_argument("--case-lead", type=int, default=3)
    a = p.parse_args(argv)
    funcs = {"dist": part_dist, "h1": part_h1, "h2": part_h2, "case": lambda: part_case(a.case_lead)}
    failed = []
    for name in a.parts:
        try:
            funcs[name]()
        except Exception:  # noqa: BLE001  keep going with the other parts
            traceback.print_exc()
            failed.append(name)
    print(f"\nwrote {OUT} and {FIG}" + (f"; FAILED: {failed}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
