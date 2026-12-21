"""Shared helpers for the final experiments (GNN, rescoring, comparison).

Nothing here changes the existing code: model/scripts and src/c4 are imported as they are.
Every method (raw AIFS/IFS, baselines, U-Net, GNN) is written as a prediction file and
scored by final/compare.py with the same cases, masks, thresholds and bootstrap draws.

Prediction files: $C4_DATA/processed/final/<variable>/<tag>.nc, one DataArray "pred"
with dims (init_time, lead_day, lat, lon) on the TEST split (Mar-Sep 2026), attrs:
method (label used in tables), tag, variable, family (tag without _seedN), source.
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
MODEL_SCRIPTS = REPO / "model" / "scripts"
for p in (str(MODEL_SCRIPTS), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from c4.paths import processed_dir, shared_dir  # noqa: E402

RESULTS = REPO / "results" / "final"
# P1's 1991-2020 April-June Tmax p95 file: old location (main before 21 Dec) or the tidied one
_TEMP_P95_CANDIDATES = [
    REPO / "temperature" / "results" / "derived" / "historical_amj_climatology_p95.nc",
    REPO / "temperature" / "temperature" / "results" / "derived" / "historical_amj_climatology_p95.nc",
]
TEMP_P95_DEFAULT = next((p for p in _TEMP_P95_CANDIDATES if p.exists()), _TEMP_P95_CANDIDATES[-1])
RAIN_P95_1991_2020 = "tp24_p95wet_era5_pakistan_1991-2020.nc"
RAIN_P95_PROVISIONAL = "tp24_p95wet_era5_pakistan_provisional.nc"


# ----------------------------------------------------------------------------- reproducibility
def set_determinism(seed: int) -> None:
    """Seeds everywhere and deterministic kernels (warn instead of fail if one has none)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(name: str = "auto"):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def git_sha() -> str:
    head = REPO / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return (REPO / ".git" / ref[5:]).read_text().strip()[:10]
        return ref[:10]
    except OSError:
        return "unknown"


def run_info(args: dict, device=None) -> dict:
    import platform

    import torch

    info = {"args": args, "git": git_sha(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": str(device) if device is not None else None}
    if device is not None and getattr(device, "type", "") == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


# ----------------------------------------------------------------------------- existing code
def load_script(name: str):
    """Import a model/scripts file whose name is not a Python identifier (02_unet.py)."""
    path = MODEL_SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"c4_model_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- prediction files
def pred_dir(variable: str) -> Path:
    return processed_dir("final", variable)


def family_of(tag: str) -> str:
    return re.sub(r"_seed\d+$", "", tag)


def save_pred(da: xr.DataArray, variable: str, tag: str, method: str, source: str,
              extra_attrs: dict | None = None) -> Path:
    da = da.transpose("init_time", "lead_day", "lat", "lon").astype("float32")
    keep = {c: da[c] for c in ("init_time", "lead_day", "lat", "lon")}
    out = xr.DataArray(da.values, dims=da.dims, coords=keep, name="pred")
    out.attrs = {"method": method, "tag": tag, "variable": variable, "family": family_of(tag),
                 "source": source, **({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                       for k, v in (extra_attrs or {}).items()})}
    path = pred_dir(variable) / f"{tag}.nc"
    out.to_netcdf(path, encoding={"pred": {"zlib": True, "complevel": 4}})
    return path


def load_preds(variable: str, tags: list[str] | None = None) -> dict[str, xr.DataArray]:
    out = {}
    for p in sorted(pred_dir(variable).glob("*.nc")):
        if p.name.endswith("_quantiles.nc"):
            continue
        with xr.open_dataset(p) as ds:
            da = ds["pred"].load()
        if tags and da.attrs.get("tag") not in tags:
            continue
        out[da.attrs["method"]] = da
    return out


# ----------------------------------------------------------------------------- 1991-2020 thresholds
def rain_p95_map(allow_provisional: bool = False) -> tuple[xr.DataArray, str]:
    """Per-grid-point 95th percentile of wet-day totals (mm), NaN where undefined."""
    path = shared_dir() / RAIN_P95_1991_2020
    label = "p95wet_1991-2020"
    if not path.exists():
        if not allow_provisional:
            raise SystemExit(f"{path} not found. Copy it from the machine that ran rain step 7 "
                             f"(7 Dec), or rerun rain/scripts/07_heavy_rain_labels.py. "
                             f"--allow-provisional uses {RAIN_P95_PROVISIONAL} (not for the report).")
        path, label = shared_dir() / RAIN_P95_PROVISIONAL, "p95wet_PROVISIONAL"
    with xr.open_dataset(path) as ds:
        thr = ds[list(ds.data_vars)[0]].load()
    return _latlon(thr), label


def temp_p95_by_valid_date(valid_date: xr.DataArray, path: Path | None = None) -> xr.DataArray:
    """1991-2020 calendar-day 95th percentile of sampled Tmax (P1's file, April-June only),
    looked up for every valid date: result has the dims of valid_date plus (lat, lon);
    NaN outside April-June."""
    path = Path(path) if path else TEMP_P95_DEFAULT
    if not path.exists():
        raise SystemExit(f"{path} not found (it is in git on main: temperature/temperature/results/derived/)")
    with xr.open_dataset(path) as ds:
        p95 = _latlon(ds["p95_c"].load())
    md = np.array([str(v) for v in p95["month_day"].values])
    vd = valid_date.values
    keys = np.array([str(np.datetime64(v, "D"))[5:] for v in vd.ravel()])
    index = {k: i for i, k in enumerate(md)}
    pos = np.array([index.get(k, -1) for k in keys])
    vals = p95.transpose("month_day", "lat", "lon").values
    out = np.full((pos.size,) + vals.shape[1:], np.nan, dtype="float32")
    ok = pos >= 0
    out[ok] = vals[pos[ok]]
    out = out.reshape(vd.shape + vals.shape[1:])
    return xr.DataArray(out, dims=valid_date.dims + ("lat", "lon"),
                        coords={**{d: valid_date[d] for d in valid_date.dims},
                                "lat": p95["lat"], "lon": p95["lon"]})


def _latlon(da: xr.DataArray) -> xr.DataArray:
    ren = {k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in da.dims}
    da = da.rename(ren) if ren else da
    return da.sortby("lat")


def on_grid(da: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    """Exact lat/lon selection onto another field's grid (raises if the grids differ)."""
    return da.sel(lat=like["lat"].values, lon=like["lon"].values, method="nearest", tolerance=1e-3) \
             .assign_coords(lat=like["lat"].values, lon=like["lon"].values)
