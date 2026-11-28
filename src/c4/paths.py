"""Where data lives and which area/period we study.

Every script reads its data folder from the C4_DATA environment variable,
so the same code runs on each laptop and on Colab.
"""
from __future__ import annotations

import os
from pathlib import Path

# Bounding boxes on the ERA5 0.25 degree grid: (south, north, west, east)
REGIONS = {
    "pakistan": (23.0, 38.0, 60.0, 78.0),
    "europe": (35.0, 72.0, -12.0, 30.0),  # stretch goal: reference region
}

# Forecast evaluation period (00 UTC runs) and the climatology period
FORECAST_START = "2025-02-01"
FORECAST_END = "2026-10-31"
CLIM_START_YEAR = 1991
CLIM_END_YEAR = 2020

MAX_LEAD_DAYS = 10


def data_dir() -> Path:
    """Root data folder from $C4_DATA (falls back to ./data in the repo)."""
    root = os.environ.get("C4_DATA")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[2] / "data"


def raw_dir(*parts: str) -> Path:
    path = data_dir().joinpath("raw", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def processed_dir(*parts: str) -> Path:
    path = data_dir().joinpath("processed", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def shared_dir(*parts: str) -> Path:
    path = data_dir().joinpath("shared", *parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
