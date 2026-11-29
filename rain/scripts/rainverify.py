"""Pieces shared by the scoring scripts (08 onwards): data, regions, row groups."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import xarray as xr

from rainlib import UPGRADE_FIRST_RUN, season_of
from c4.paths import shared_dir

RESULTS = Path(__file__).resolve().parents[2] / "results" / "rain"
MODELS = {"aifs": "AIFS", "ifs_cf": "IFS"}
OBS = {"era5": "ERA5", "imerg": "IMERG"}
SEASONS = ["DJF", "MAM", "JJAS", "ON"]
# Placeholder sub-regions until the shared masks in src/c4 exist
BANDS = {"north": (32.0, 90.0), "central": (28.0, 32.0), "south": (-90.0, 28.0)}


def load_aligned(region: str = "pakistan", sample: str = "common") -> xr.Dataset:
    """The aligned rain file (06_align.py), in memory.

    sample="common" keeps ERA5 and IMERG only where both exist, so scores against the
    two are on the same days and points; "each" keeps everything each one has.
    """
    ds = xr.open_zarr(shared_dir() / f"rain_aligned_{region}.zarr").load()
    if sample == "common" and {"tp24_era5", "tp24_imerg"} <= set(ds):
        both = ds["tp24_era5"].notnull() & ds["tp24_imerg"].notnull()
        ds["tp24_era5"] = ds["tp24_era5"].where(both)
        ds["tp24_imerg"] = ds["tp24_imerg"].where(both)
    return ds


def obs_names(ds: xr.Dataset) -> list[str]:
    return [o for o in OBS if f"tp24_{o}" in ds and bool(ds[f"tp24_{o}"].notnull().any())]


def region_masks(lat: xr.DataArray, lon: xr.DataArray) -> dict[str, xr.DataArray]:
    """Pakistan land mask (Natural Earth) and latitude bands inside it (True inside)."""
    # conda on Windows does not always set GDAL_DATA, which regionmask's reader wants
    os.environ.setdefault("GDAL_DATA", str(Path(sys.prefix) / "Library" / "share" / "gdal"))
    import regionmask

    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    pakistan = countries.mask(lon, lat) == countries.map_keys("Pakistan")
    masks = {"pakistan": pakistan}
    for name, (south, north) in BANDS.items():
        masks[name] = pakistan & (lat >= south) & (lat < north)
    return masks


def season_grid(ds: xr.Dataset) -> xr.DataArray:
    """Season of the valid date for every (init_time, lead_day)."""
    valid = ds["valid_date"]
    return xr.DataArray(season_of(valid.values.ravel()).reshape(valid.shape), dims=valid.dims,
                        coords=valid.coords)


def samples(ds: xr.Dataset, seasons=SEASONS, periods=True) -> list[tuple[str, str, xr.DataArray]]:
    """(season, period, mask over init_time x lead_day) for every row group.

    Seasons go by the valid date; periods by the start date, before / from the
    IFS 50r1 + AIFS v2 upgrade.
    """
    season = season_grid(ds)
    every = xr.ones_like(ds["valid_date"], dtype=bool)
    out = [("all", "all", every)]
    out += [(s, "all", season == s) for s in seasons]
    if periods:
        new = ds["init_time"] >= UPGRADE_FIRST_RUN
        out += [("all", "before-upgrade", every & ~new), ("all", "after-upgrade", every & new)]
    return out
