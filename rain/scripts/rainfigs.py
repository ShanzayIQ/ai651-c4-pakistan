"""Figures for the rain results (PNG for the reports).

Colours: AIFS blue and IFS orange in every figure; ERA5 solid and IMERG dashed lines,
so models and observations never rely on colour alone. Maps and the scorecard use
a red - grey - blue diverging scale with grey at zero.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

MODEL_STYLE = {"aifs": ("AIFS", "#2a78d6"), "ifs_cf": ("IFS", "#eb6834")}
OBS_STYLE = {"era5": ("ERA5", "-"), "imerg": ("IMERG", "--")}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list("red_grey_blue", ["#e34948", "#f0efec", "#2a78d6"])
DIVERGING_R = DIVERGING.reversed()
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#9ec5f4", "#2a78d6", "#0d366b"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def _rows(df, **sel):
    for k, v in sel.items():
        df = df[df[k] == v]
    return df


def _lead_lines(ax, df, metric, **sel):
    for model, (mlabel, colour) in MODEL_STYLE.items():
        for obs, (olabel, dash) in OBS_STYLE.items():
            d = _rows(df, model=model, obs=obs, **sel).sort_values("lead_day")
            if d.empty or d[metric].isna().all():
                continue
            ax.plot(d["lead_day"], d[metric], dash, color=colour, marker="o", markersize=3.5,
                    label=f"{mlabel} vs {olabel}")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("lead day")


def lead_figure(cont, cat, out: Path, region="pakistan"):
    sel = dict(region=region, season="all", period="all")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    panels = [(cont, "bias", "Bias (mm/day)", {}), (cont, "rmse", "RMSE (mm/day)", {}),
              (cont, "corr", "Correlation", {}),
              (cat, "csi", "CSI, rain >= 10 mm/day", {"threshold_mm": 10.0})]
    for ax, (df, metric, title, extra) in zip(axes.flat, panels):
        _lead_lines(ax, df, metric, **sel, **extra)
        ax.set_title(title, loc="left", color=INK)
        if metric == "bias":
            ax.axhline(0, color=INK2, linewidth=0.8)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"Daily rain over {region.title()}, all start dates", x=0.01, ha="left",
                 color=INK)
    fig.savefig(out)
    plt.close(fig)


def season_figure(cont, out: Path, metric="bias", label="Bias (mm/day)", region="pakistan"):
    seasons = ["DJF", "MAM", "JJAS", "ON"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, season in zip(axes, seasons):
        _lead_lines(ax, cont, metric, region=region, season=season, period="all")
        ax.set_title(season, loc="left", color=INK)
        if not ax.lines:
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=INK2)
        elif metric == "bias":
            ax.axhline(0, color=INK2, linewidth=0.8)
    axes[0].set_ylabel(label)
    axes[0].legend(loc="best", fontsize=7)
    fig.suptitle(f"{label.split(' (')[0]} by season, {region.title()}", x=0.01, ha="left",
                 color=INK)
    fig.savefig(out)
    plt.close(fig)


def scorecard_figure(cont, out: Path, metric="rmse"):
    """Relative difference (AIFS - IFS) / IFS in %; blue = AIFS better (lower error)."""
    from rainverify import REGION_NAMES

    rows = [(r, s, "all") for r in REGION_NAMES
            for s in ("all", "DJF", "MAM", "JJAS", "ON")
            if _rows(cont, region=r, season=s, period="all")[metric].notna().any()]
    rows += [("pakistan", "all", p) for p in ("before-upgrade", "after-upgrade")
             if _rows(cont, region="pakistan", period=p)[metric].notna().any()]
    obs_list = [o for o in OBS_STYLE if (cont["obs"] == o).any()]
    fig, axes = plt.subplots(1, len(obs_list), figsize=(4.6 * len(obs_list) + 1.5, 0.32 * len(rows) + 1.6),
                             squeeze=False, sharey=True)
    for k, (ax, obs) in enumerate(zip(axes[0], obs_list)):
        grid = np.full((len(rows), 10), np.nan)
        for i, (region, season, period) in enumerate(rows):
            key = dict(obs=obs, region=region, season=season, period=period)
            a = _rows(cont, model="aifs", **key).set_index("lead_day")[metric]
            b = _rows(cont, model="ifs_cf", **key).set_index("lead_day")[metric]
            diff = 100 * (a - b) / b
            grid[i, diff.index.values - 1] = diff.values
        # Lower error is better: negative (blue) = AIFS error smaller
        lim = 50.0
        im = ax.imshow(grid, cmap=DIVERGING_R, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for (i, j), v in np.ndenumerate(grid):
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(10), range(1, 11))
        if k == 0:
            ax.set_yticks(range(len(rows)),
                          [f"{r.replace('_', ' ')} {s if p == 'all' else p}" for r, s, p in rows])
        ax.set_xlabel("lead day")
        ax.grid(False)
        ax.set_title(f"vs {OBS_STYLE[obs][0]}", loc="left", color=INK)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, pad=0.02, extend="both")
    cbar.set_label(f"{metric.upper()} difference, %   (- AIFS better, + IFS better)")
    fig.suptitle(f"AIFS vs IFS {metric.upper()} difference, (AIFS - IFS) / IFS in %",
                 x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def fss_figure(fss_table, out: Path, threshold=10.0):
    windows = sorted(fss_table["window_km"].unique())
    fig, axes = plt.subplots(1, len(windows), figsize=(4 * len(windows), 3.3), sharey=True)
    for ax, km in zip(np.atleast_1d(axes), windows):
        _lead_lines(ax, fss_table, "fss", region="pakistan", season="all", period="all",
                    threshold_mm=threshold, window_km=km)
        ax.set_title(f"window ~{km} km", loc="left", color=INK)
    np.atleast_1d(axes)[0].set_ylabel(f"FSS, rain >= {threshold:g} mm/day")
    np.atleast_1d(axes)[-1].legend(loc="best", fontsize=7)
    fig.suptitle("Fractions Skill Score, Pakistan, all start dates", x=0.01, ha="left",
                 color=INK)
    fig.savefig(out)
    plt.close(fig)


def bias_map_figure(ds, mask, out: Path, obs="era5", season="JJAS", lead_day=3):
    from rainlib import season_of

    d = ds.sel(lead_day=lead_day)
    keep = season_of(d["valid_date"].values) == season
    d = d.isel(init_time=np.where(keep)[0])
    o = d[f"tp24_{obs}"]
    ok = o.notnull()
    mean_obs = o.mean("init_time")
    biases = {m: (d[f"tp24_{m}"].where(ok) - o).mean("init_time") for m in MODEL_STYLE}
    lim = float(max(abs(b).quantile(0.98) for b in biases.values()))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    extent = [float(ds.lon.min()), float(ds.lon.max()), float(ds.lat.min()), float(ds.lat.max())]
    im0 = axes[0].imshow(mean_obs, origin="lower", extent=extent, cmap=SEQUENTIAL, vmin=0,
                         vmax=float(mean_obs.quantile(0.99)))
    fig.colorbar(im0, ax=axes[0], shrink=0.8, label="mm/day")
    axes[0].set_title(f"{OBS_STYLE[obs][0]} mean, {season}", loc="left", color=INK)
    for ax, (m, b) in zip(axes[1:], biases.items()):
        im = ax.imshow(b, origin="lower", extent=extent, cmap=DIVERGING,
                       norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_title(f"{MODEL_STYLE[m][0]} - {OBS_STYLE[obs][0]}, lead day {lead_day}",
                     loc="left", color=INK)
    fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.8, label="bias, mm/day (blue = too wet)")
    for ax in axes:
        ax.contour(mask.lon, mask.lat, mask.astype(float), levels=[0.5], colors=INK,
                   linewidths=0.8)
        ax.grid(False)
        ax.set_xlabel("lon")
    axes[0].set_ylabel("lat")
    n = int(ok.any(["lat", "lon"]).sum())
    fig.suptitle(f"{season} rain bias, {n} forecast days", x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def difference_figure(table: pd.DataFrame, out: Path, region="pakistan"):
    """AIFS - IFS with 95% intervals, against ERA5 (solid) and IMERG (dashed)."""
    scores = [("rmse", "RMSE, (AIFS - IFS) / IFS in %", "below 0: AIFS better"),
              ("csi10", "CSI >= 10 mm, AIFS - IFS", "above 0: AIFS better")]
    seasons = [("all", "all start dates"), ("JJAS", "monsoon (JJAS)")]
    obs_ink = {"era5": INK, "imerg": INK2}
    fig, axes = plt.subplots(len(scores), len(seasons), figsize=(9, 6.5), sharex=True)
    for i, (score, label, hint) in enumerate(scores):
        for j, (season, title) in enumerate(seasons):
            ax = axes[i, j]
            for obs, (olabel, dash) in OBS_STYLE.items():
                d = _rows(table, obs=obs, score=score, region=region, season=season,
                          period="all").sort_values("lead_day")
                if d.empty:
                    continue
                ax.fill_between(d["lead_day"], d["lo"], d["hi"], color=obs_ink[obs],
                                alpha=0.12, linewidth=0)
                ax.plot(d["lead_day"], d["diff"], dash, color=obs_ink[obs], marker="o",
                        markersize=3.5, label=f"vs {olabel}")
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_title(f"{label}\n{title}", loc="left", color=INK, fontsize=9)
            ax.text(0.99, 0.02, hint, transform=ax.transAxes, ha="right", va="bottom",
                    color=INK2, fontsize=7)
            ax.set_xticks(range(1, 11))
            if i == len(scores) - 1:
                ax.set_xlabel("lead day")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"AIFS minus IFS over {region.title()}, shaded: 95% interval "
                 "(5-day block bootstrap)", x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def o2_figure(table: pd.DataFrame, out: Path, season="all", region="pakistan", event="p95",
              thresholds=""):
    """Heavy-rain scores per lead day; AIFS blue, IFS orange, shaded 95% intervals."""
    scores = [("hit_rate", "Hit rate", 1.0), ("far", "False alarm ratio", 0.0),
              ("freq_bias", "Frequency bias", 1.0), ("sedi", "SEDI", 1.0)]
    obs_list = [o for o in OBS_STYLE if (table["obs"] == o).any()]
    fig, axes = plt.subplots(len(obs_list), len(scores), figsize=(13, 3.1 * len(obs_list)),
                             sharex=True, squeeze=False)
    for i, obs in enumerate(obs_list):
        for j, (score, label, best) in enumerate(scores):
            ax = axes[i, j]
            for model, (mlabel, colour) in MODEL_STYLE.items():
                d = _rows(table, obs=obs, region=region, season=season, event=event,
                          score=score, model=model.replace("ifs_cf", "ifs")).sort_values("lead_day")
                ax.fill_between(d["lead_day"], d["lo"], d["hi"], color=colour, alpha=0.15,
                                linewidth=0)
                ax.plot(d["lead_day"], d["value"], OBS_STYLE[obs][1], color=colour, marker="o",
                        markersize=3.5, label=mlabel)
            if score == "freq_bias":
                ax.axhline(1, color=INK2, linewidth=0.8)
            ax.set_title(f"{label} (best {best:g})" if i == 0 else "", loc="left", color=INK)
            ax.set_xticks(range(1, 11))
            if i == len(obs_list) - 1:
                ax.set_xlabel("lead day")
        axes[i, 0].set_ylabel(f"vs {OBS_STYLE[obs][0]}")
    axes[0, 0].legend(loc="best", fontsize=8)
    what = "wet-day 95th percentile" if event == "p95" else event
    note = f", {thresholds} thresholds" if event == "p95" and thresholds else ""
    fig.suptitle(f"Heavy rain ({what}{note}), {region.title()}, "
                 f"{'all start dates' if season == 'all' else season}; shaded: 95% interval",
                 x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def case_series_figure(table: pd.DataFrame, peak, out: Path, leads=(1, 5, 10)):
    """Pakistan-mean daily rain: observed (black/grey) and forecasts at a few lead days."""
    fig, axes = plt.subplots(1, len(leads), figsize=(13, 3.4), sharey=True)
    dates = pd.to_datetime(table.index)
    for ax, lead in zip(axes, leads):
        for col in table.columns:
            if "observed" in col:
                dash = "-" if col.startswith("ERA5") else "--"
                ax.plot(dates, table[col], dash, color=INK if dash == "-" else INK2,
                        linewidth=1.6, label=col)
        for model, (mlabel, colour) in MODEL_STYLE.items():
            col = f"{mlabel} lead {lead}"
            if col in table:
                ax.plot(dates, table[col], color=colour, linewidth=1.8, label=f"{mlabel}")
        ax.axvline(pd.Timestamp(peak), color=INK2, linewidth=0.8, linestyle=":")
        ax.set_title(f"lead day {lead}", loc="left", color=INK)
        ax.tick_params(axis="x", labelrotation=45)
    axes[0].set_ylabel("Pakistan mean rain, mm/day")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Monsoon 2025: observed and forecast daily rain (dotted line: peak day)",
                 x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def case_maps_figure(observed: dict, maps: dict, mask, peak, out: Path,
                     leads=(10, 7, 5, 3, 1)):
    """Peak-day rain maps: observations, then each model from lead day 10 to 1."""
    from matplotlib.colors import BoundaryNorm

    levels = [0, 1, 5, 10, 20, 40, 60, 100, 150]
    norm = BoundaryNorm(levels, SEQUENTIAL.N, extend="max")
    first = next(iter(observed.values()))
    extent = [float(first.lon.min()), float(first.lon.max()),
              float(first.lat.min()), float(first.lat.max())]
    fig, axes = plt.subplots(2, len(leads) + 1, figsize=(17, 6.2))
    panels = {}
    for i, (o, field) in enumerate(list(observed.items())[:2]):
        panels[i, 0] = (field, f"{OBS_STYLE[o][0]} observed")
    for i, model in enumerate(MODEL_STYLE):
        for j, lead in enumerate(leads, start=1):
            if (model, lead) in maps:
                panels[i, j] = (maps[model, lead], f"{MODEL_STYLE[model][0]}, lead day {lead}")
    im = None
    for (i, j), ax in np.ndenumerate(axes):
        ax.grid(False)
        if (i, j) not in panels:
            ax.axis("off")
            continue
        field, title = panels[i, j]
        im = ax.imshow(field, origin="lower", extent=extent, cmap=SEQUENTIAL, norm=norm)
        ax.contour(mask.lon, mask.lat, mask.astype(float), levels=[0.5], colors=INK,
                   linewidths=0.7)
        ax.set_title(title, loc="left", color=INK, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="rain, mm/day")
    fig.suptitle(f"Rain on {pd.Timestamp(peak):%d %B %Y}: observed (left) and forecast "
                 "from 10 days ahead to 1 day ahead", x=0.01, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def make_o1_figures(ds: xr.Dataset, regions: dict, cont: pd.DataFrame, cat: pd.DataFrame,
                    fss_table: pd.DataFrame, out_dir: Path):
    lead_figure(cont, cat, out_dir / "fig_o1_lead_pakistan.png")
    season_figure(cont, out_dir / "fig_o1_bias_by_season.png", "bias", "Bias (mm/day)")
    season_figure(cont, out_dir / "fig_o1_rmse_by_season.png", "rmse", "RMSE (mm/day)")
    scorecard_figure(cont, out_dir / "fig_o1_scorecard_rmse.png")
    fss_figure(fss_table, out_dir / "fig_o1_fss_10mm.png")
    for obs in OBS_STYLE:
        if f"tp24_{obs}" in ds:
            bias_map_figure(ds, regions["pakistan"], out_dir / f"fig_o1_jjas_bias_map_{obs}.png",
                            obs=obs)
    print(f"figures -> {out_dir}")
