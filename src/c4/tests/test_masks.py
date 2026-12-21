"""Checks of the Pakistan and sub-region masks.

    pytest src/c4/tests
"""
import numpy as np
import pytest
import xarray as xr

from c4.masks import SUBREGIONS, masks_dataset, region_masks, terrain_roughness
from c4.paths import REGIONS

S, N, W, E = REGIONS["pakistan"]
LAT = np.round(np.arange(S, N + 0.125, 0.25), 4)   # ascending, as agreed
LON = np.round(np.arange(W, E + 0.125, 0.25), 4)


@pytest.fixture(scope="module")
def ds():
    return masks_dataset(LAT, LON, elevation=None)


def test_shapes_and_names(ds):
    assert ds["pakistan"].dims == ("lat", "lon")
    assert ds["pakistan"].shape == (LAT.size, LON.size)
    assert list(ds["region"].values) == SUBREGIONS
    assert np.all(np.diff(ds["lat"].values) > 0)        # order of the input is kept


def test_subregions_partition_pakistan(ds):
    total = ds["regions"].sum("region")
    assert int((total > 1).sum()) == 0
    assert bool((total == ds["pakistan"]).all())
    assert 1200 < int(ds["pakistan"].sum()) < 1400
    assert int(ds["regions"].sum(["lat", "lon"]).min()) > 50


@pytest.mark.parametrize("lat,lon,region", [
    (31.5, 74.25, "indus_plains"),        # Lahore
    (28.25, 68.5, "indus_plains"),        # Jacobabad
    (25.0, 67.25, "coastal_sindh"),       # Karachi
    (30.25, 67.0, "balochistan"),         # Quetta
    (36.0, 74.25, "northern_mountains"),  # Gilgit
])
def test_cities(ds, lat, lon, region):
    assert bool(ds["regions"].sel(region=region, lat=lat, lon=lon))


def test_outside_pakistan(ds):
    assert not bool(ds["pakistan"].sel(lat=33.5, lon=62.0))   # Afghanistan
    assert not bool(ds["pakistan"].sel(lat=28.0, lon=77.0))   # India


def test_region_masks_dict_matches_rainverify_style():
    m = region_masks(xr.DataArray(LAT, dims="lat"), xr.DataArray(LON, dims="lon"), elevation=None)
    assert list(m) == ["pakistan"] + SUBREGIONS
    assert all(v.dtype == bool and v.dims == ("lat", "lon") for v in m.values())


def test_descending_latitude_gives_same_masks(ds):
    flipped = masks_dataset(LAT[::-1], LON, elevation=None)
    assert bool((flipped["regions"].sortby("lat") == ds["regions"]).all())


def test_elevation_split_and_roughness():
    elev = xr.DataArray(np.where(LAT[:, None] >= 33.0, 2500.0, 200.0) * np.ones(LON.size),
                        dims=("lat", "lon"), coords={"lat": LAT, "lon": LON})
    m = masks_dataset(LAT, LON, elevation=elev)
    assert m.attrs["kp_split"].startswith("elevation")
    assert bool((m["regions"].sum("region") == m["pakistan"]).all())
    # Peshawar (34.0 N, ~350 m in reality) is "mountain" here only because of the fake grid
    assert bool(m["regions"].sel(region="northern_mountains", lat=34.0, lon=71.5))
    assert "roughness" in m and float(m["roughness"].max()) > 0


def test_roughness_flat_is_zero():
    flat = xr.DataArray(np.full((5, 6), 100.0), dims=("lat", "lon"))
    assert float(terrain_roughness(flat).max()) == 0.0
