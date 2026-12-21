"""Run this first on the lab machine: python final/env_check.py

Checks the Python packages, the GPU, the data files the final runs need, the shared masks
(must give 498 / 75 / 509 / 224 points) and one GNN step on the GPU with the real graph size.
Prints OK / PROBLEM lines; send the whole output back if anything says PROBLEM.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ok = lambda m: print(f"OK       {m}")        # noqa: E731
bad = lambda m: print(f"PROBLEM  {m}")       # noqa: E731

print(f"python {sys.version.split()[0]}  repo {common.REPO}  git {common.git_sha()}")
for name in ["numpy", "pandas", "xarray", "scipy", "zarr", "netCDF4", "regionmask", "shapely", "torch", "matplotlib"]:
    try:
        mod = importlib.import_module(name)
        ok(f"{name} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        bad(f"{name}: {e}")
try:
    importlib.import_module("tabulate")
except ImportError:
    print("note     'tabulate' missing: headline tables are written as plain text (fine)")

import torch  # noqa: E402

if torch.cuda.is_available():
    d = torch.device("cuda")
    ok(f"CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}, "
       f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
else:
    d = torch.device("cpu")
    bad("no CUDA GPU visible to torch (training would run on CPU)")

from c4.paths import data_dir, processed_dir, shared_dir  # noqa: E402

print(f"C4_DATA = {data_dir()}")
need = {
    "rain_aligned_pakistan.zarr": shared_dir() / "rain_aligned_pakistan.zarr",
    "temperature_aligned_complete_cases.nc": shared_dir() / "temperature_aligned_complete_cases.nc",
    "era5_static_pakistan.nc": shared_dir() / "era5_static_pakistan.nc",
    "1991-2020 rain thresholds": shared_dir() / common.RAIN_P95_1991_2020,
    "1991-2020 temperature p95 (git)": common.TEMP_P95_DEFAULT,
}
for label, path in need.items():
    (ok if path.exists() else bad)(f"{label}: {path}")
weights = sorted(processed_dir("model").glob("*.pt"))
(ok if weights else bad)(f"{len(weights)} U-Net weight files in {processed_dir('model')}")
for w in weights:
    print(f"           {w.name}")

try:
    import numpy as np

    from c4.masks import masks_dataset

    lat = np.arange(23.0, 38.0 + 0.125, 0.25)
    lon = np.arange(60.0, 78.0 + 0.125, 0.25)
    m = masks_dataset(lat, lon)
    counts = [int(x) for x in m["regions"].sum(["lat", "lon"]).values]
    msg = f"masks: pakistan {int(m['pakistan'].sum())}, regions {counts} ({m.attrs['kp_split']})"
    (ok if counts == [498, 75, 509, 224] else bad)(msg + ("" if counts == [498, 75, 509, 224]
                                                         else "  expected [498, 75, 509, 224]"))
except Exception as e:  # noqa: BLE001
    bad(f"c4.masks failed: {e}  (regionmask needs internet once to download Natural Earth)")

try:
    from gnn import GridGNN
    from graph import build_graph

    lat = np.arange(23.0, 38.0 + 0.125, 0.25)
    lon = np.arange(60.0, 78.0 + 0.125, 0.25)
    g = build_graph(lat, lon, np.zeros((lat.size, lon.size)), np.ones((lat.size, lon.size)), k=8)
    nbr, edge = torch.from_numpy(g["nbr"]).to(d), torch.from_numpy(g["edge"]).to(d)
    model = GridGNN(c_in=9).to(d)
    x = torch.randn(16, nbr.shape[0], 9, device=d)
    t0 = time.time()
    for _ in range(3):
        loss = model(x, nbr, edge).pow(2).mean()
        loss.backward()
    if d.type == "cuda":
        torch.cuda.synchronize()
        mem = torch.cuda.max_memory_allocated() / 2**30
    else:
        mem = float("nan")
    ok(f"GNN step (batch 16, {nbr.shape[0]} nodes): {(time.time() - t0) / 3:.2f} s/step, peak {mem:.2f} GB")
except Exception as e:  # noqa: BLE001
    bad(f"GNN step failed: {e}")
