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
    rows = [(r, s, "all") for r in ("pakistan", "north", "central", "south")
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
                          [f"{r} {s}" if p == "all" else f"{r} {p}" for r, s, p in rows])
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
