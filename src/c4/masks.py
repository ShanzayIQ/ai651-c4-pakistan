"""Pakistan mask, the four sub-regions, and static fields (elevation, land-sea mask).

Owned by P3. Works on any regular lat/lon grid in either latitude order.

    from c4.masks import region_masks
    masks = region_masks(ds["lat"], ds["lon"])        # dict of bool DataArrays (lat, lon)
    masks["pakistan"], masks["indus_plains"], ...

`region_masks` has the same call and return type as `region_masks` in
rain/scripts/rainverify.py, and its "pakistan" mask is built the same way (regionmask's
Natural Earth v5.0.0 1:50m countries), so P2 can switch to the shared sub-regions by
changing one import whenever they choose.

Sub-regions (a grid point belongs where its centre falls; mutually exclusive; together
they cover the whole "pakistan" mask):
    indus_plains        Punjab, Islamabad, Sindh north of 25.5 N, and Khyber Pakhtunkhwa
                        (incl. former FATA) below 1000 m
    coastal_sindh       Sindh south of 25.5 N (Karachi, Thatta, Badin)
    balochistan         Balochistan province
    northern_mountains  Gilgit-Baltistan, Azad Kashmir, and Khyber Pakhtunkhwa at or above 1000 m
Without an elevation grid, Khyber Pakhtunkhwa is split at 34.5 N instead.

The elevation grid (ERA5 model orography) is made once with `save_era5_static()` and kept
in $C4_DATA/shared/, never in git; the masks pick it up automatically when it exists.

Province borders: Natural Earth 1:10m admin-1, merged into the four groups the rules need
(Sindh, Balochistan, KP + former FATA, Gilgit-Baltistan + Azad Kashmir) and stored in
c4/data/pakistan_province_groups.geojson. Only the borders between provinces matter (the
country mask cuts everything else), so the outer edges are deliberately rough; on the
0.25 deg grid the groups are identical to the full-detail borders.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

GROUP_FILE = Path(__file__).resolve().parent / "data" / "pakistan_province_groups.geojson"
STATIC_FILE = "era5_static_pakistan.nc"  # lives in $C4_DATA/shared/

SUBREGIONS = ["indus_plains", "coastal_sindh", "balochistan", "northern_mountains"]
COASTAL_SINDH_MAX_LAT = 25.5
KP_MOUNTAIN_ELEV_M = 1000.0
KP_MOUNTAIN_LAT = 34.5  # used only when no elevation grid is available


# ----------------------------------------------------------------------------- geometry
def _grid(lat, lon):
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")
    return (xr.DataArray(lat, dims="lat", coords={"lat": lat}),
            xr.DataArray(lon, dims="lon", coords={"lon": lon}))


def pakistan_mask(lat, lon) -> xr.DataArray:
    """Pakistan land, exactly as in rain/scripts/rainverify.py (Natural Earth 1:50m).
    regionmask downloads the border once and caches it."""
    # conda on Windows does not always set GDAL_DATA, which regionmask's reader wants
    os.environ.setdefault("GDAL_DATA", str(Path(sys.prefix) / "Library" / "share" / "gdal"))
    import regionmask

    lat, lon = _grid(lat, lon)
    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    return (countries.mask(lon.values, lat.values) == countries.map_keys("Pakistan")).rename("pakistan")


def _province_groups(lat, lon) -> dict[str, xr.DataArray]:
    """sindh, balochistan, kp, north: True where the grid-point centre is inside."""
    import regionmask
    from shapely.geometry import shape

    feats = json.loads(GROUP_FILE.read_text(encoding="utf-8"))["features"]
    lat, lon = _grid(lat, lon)
    out = {}
    for f in feats:
        reg = regionmask.Regions([shape(f["geometry"])], names=["r"], abbrevs=["r"])
        out[f["properties"]["name"]] = reg.mask(lon.values, lat.values).notnull()
    return out


# ----------------------------------------------------------------------------- masks
def region_masks(lat, lon, elevation: xr.DataArray | str | None = "auto") -> dict[str, xr.DataArray]:
    """Pakistan and the four sub-region masks, each a bool DataArray (lat, lon).

    elevation: "auto" uses $C4_DATA/shared/era5_static_pakistan.nc if it exists;
               a DataArray (lat, lon) in metres; or None for the latitude split.
    """
    ds = masks_dataset(lat, lon, elevation)
    out = {"pakistan": ds["pakistan"]}
    out.update({r: ds["regions"].sel(region=r, drop=True) for r in SUBREGIONS})
    return out


def masks_dataset(lat, lon, elevation: xr.DataArray | str | None = "auto") -> xr.Dataset:
    """The same masks as one Dataset: `pakistan` (lat, lon) and `regions` (region, lat, lon),
    handy for scoring all sub-regions at once by broadcasting over `region`."""
    lat, lon = _grid(lat, lon)
    if isinstance(elevation, str) and elevation == "auto":
        elevation = _cached_elevation()
    if elevation is not None:
        elevation = _on_grid(elevation, lat, lon)

    pak = pakistan_mask(lat, lon)
    g = {k: v & pak for k, v in _province_groups(lat, lon).items()}
    LAT = lat.broadcast_like(pak)

    if elevation is not None:
        kp_mountain = g["kp"] & (elevation >= KP_MOUNTAIN_ELEV_M)
    else:
        kp_mountain = g["kp"] & (LAT >= KP_MOUNTAIN_LAT)

    # Order sets who wins where the rough outer edges of two groups touch
    coastal = g["sindh"] & (LAT < COASTAL_SINDH_MAX_LAT)
    north = (g["north"] | kp_mountain) & ~coastal
    baloch = g["balochistan"] & ~coastal & ~north
    plains = pak & ~coastal & ~north & ~baloch

    regions = xr.concat([plains, coastal, baloch, north], dim="region")
    ds = xr.Dataset({"pakistan": pak, "regions": regions.assign_coords(region=SUBREGIONS)})
    if elevation is not None:
        ds["elevation"] = elevation
        ds["roughness"] = terrain_roughness(elevation)
    ds.attrs.update(
        borders="Natural Earth v5.0.0 1:50m country (regionmask); 1:10m provinces",
        rule="grid-point centre inside polygon; sub-regions mutually exclusive",
        kp_split=(f"elevation >= {KP_MOUNTAIN_ELEV_M:g} m" if elevation is not None
                  else f"latitude >= {KP_MOUNTAIN_LAT} N (no elevation grid)"),
    )
    return ds


# ----------------------------------------------------------------------------- static fields
ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
GRAVITY = 9.80665


def era5_static(lat, lon, url: str = ARCO_ERA5) -> xr.Dataset:
    """ERA5 elevation (surface geopotential / g, in m) and land-sea mask on the given grid,
    from Google's public ARCO-ERA5 copy (no key; needs gcsfs). This is the orography the
    forecast models see, which is what H1 (error vs terrain) needs."""
    lat, lon = _grid(lat, lon)
    src = xr.open_zarr(url, chunks=None, storage_options={"token": "anon"})
    # ARCO-ERA5 starts its time axis in 1900 with empty placeholders before 1940;
    # the static fields do not change, so read them from a date with real data.
    src = src[["geopotential_at_surface", "land_sea_mask"]].sel(time="2020-01-01T00:00")
    sub = src.sel(latitude=lat.values, longitude=np.mod(lon.values, 360.0), method="nearest").load()
    sub = sub.rename(latitude="lat", longitude="lon").assign_coords(lat=lat.values, lon=lon.values)
    out = xr.Dataset({
        "elevation": (sub["geopotential_at_surface"] / GRAVITY).assign_attrs(units="m"),
        "land_sea_mask": sub["land_sea_mask"].assign_attrs(units="1"),
    })
    return out.drop_vars([c for c in out.coords if c not in ("lat", "lon")])


def save_era5_static(lat=None, lon=None) -> Path:
    """Make $C4_DATA/shared/era5_static_pakistan.nc once (Colab or laptop).
    Default grid: the c4.paths Pakistan box at 0.25 deg, latitude ascending."""
    from c4.paths import REGIONS, shared_dir

    if lat is None or lon is None:
        s, n, w, e = REGIONS["pakistan"]
        lat = np.round(np.arange(s, n + 0.125, 0.25), 4)
        lon = np.round(np.arange(w, e + 0.125, 0.25), 4)
    path = shared_dir() / STATIC_FILE
    era5_static(lat, lon).to_netcdf(path)
    return path


def terrain_roughness(elevation: xr.DataArray, size: int = 3) -> xr.DataArray:
    """Standard deviation of elevation in a size x size window (m), for H1."""
    from scipy.ndimage import generic_filter

    z = elevation.transpose("lat", "lon")
    r = generic_filter(z.values.astype("float64"), np.nanstd, size=size, mode="nearest")
    return z.copy(data=r).rename("roughness").assign_attrs(units="m", window=f"{size}x{size}")


def _cached_elevation():
    from c4.paths import data_dir

    path = data_dir() / "shared" / STATIC_FILE
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        return ds["elevation"].load()


def _on_grid(da: xr.DataArray, lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """Put a (lat, lon) field on the target grid (exact match, else nearest)."""
    if "latitude" in da.dims:
        da = da.rename(latitude="lat", longitude="lon")
    da = da.sortby("lat")
    try:
        return da.sel(lat=lat, lon=lon)
    except KeyError:
        return da.interp(lat=lat, lon=lon, method="nearest")
