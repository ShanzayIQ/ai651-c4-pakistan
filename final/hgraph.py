"""Graphs for the two-level ("mini-AIFS") GNN: grid -> coarse mesh -> grid.

Same encoder-processor-decoder layout as GraphCast and AIFS, shrunk to the Pakistan box:
  grid      the 0.25 deg points (4453 for 61 x 73)
  mesh      a regular coarse grid (default 1 deg: 16 x 19 = 304 nodes) over the same box
  encoder   each mesh node receives from its k_enc nearest grid points (default 24)
  processor mesh nodes exchange messages with their k_mesh nearest mesh nodes (default 8);
            4 layers reach ~4 deg (~450 km), monsoon scale
  decoder   each grid point receives from its 3 nearest mesh nodes (as in AIFS)
  local     the flat k-NN grid graph of graph.py, for a final terrain-aware refinement
All edges carry the same 5 features as graph.py, sender relative to receiver:
distance, east and north offsets (km / 25), elevation difference (km), |land-sea difference|.
Mesh nodes take the mean elevation and land fraction of the grid points nearest to them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from graph import EARTH_KM, _haversine, build_graph

KM_PER_DEG = np.pi * EARTH_KM / 180.0


def knn(lat_r, lon_r, lat_s, lon_s, k: int, exclude_self: bool = False, chunk: int = 512):
    """k nearest senders for every receiver (flat point lists, degrees). Returns (nbr, dist_km)."""
    lr, gr = np.deg2rad(lat_r), np.deg2rad(lon_r)
    ls, gs = np.deg2rad(lat_s), np.deg2rad(lon_s)
    n, m = lr.size, ls.size
    if k > m - (1 if exclude_self else 0):
        raise ValueError("k larger than the number of senders")
    nbr = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = _haversine(lr[s:e, None], gr[s:e, None], ls[None, :], gs[None, :])
        if exclude_self:
            d[np.arange(e - s), np.arange(s, e)] = np.inf
        order = np.lexsort((np.broadcast_to(np.arange(m), d.shape), np.round(d, 3)), axis=1)[:, :k]
        nbr[s:e] = order
        dist[s:e] = np.take_along_axis(d, order, axis=1)
    return nbr, dist


def pair_features(r: dict, s: dict, nbr, dist) -> np.ndarray:
    """(Nr, k, 5) edge features of senders s[nbr] relative to receivers r (dicts lat, lon, z, m)."""
    i = np.repeat(np.arange(r["lat"].size)[:, None], nbr.shape[1], axis=1)
    j = nbr
    dx = (s["lon"][j] - r["lon"][i]) * KM_PER_DEG * np.cos(np.deg2rad((r["lat"][i] + s["lat"][j]) / 2))
    dy = (s["lat"][j] - r["lat"][i]) * KM_PER_DEG
    f = np.stack([dist / 25.0, dx / 25.0, dy / 25.0, (s["z"][j] - r["z"][i]) / 1000.0,
                  np.abs(s["m"][j] - r["m"][i])], -1)
    return f.astype("float32")


def build_hgraph(lat, lon, elevation, land_sea, mesh_deg: float = 1.0, k_enc: int = 24, k_dec: int = 3,
                 k_mesh: int = 8, k_local: int = 8, cache: Path | None = None) -> dict:
    """All index tables and edge features for the two-level GNN, as numpy arrays (cached as .npz)."""
    if cache is not None and Path(cache).exists():
        return dict(np.load(cache))
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    grid = {"lat": la.ravel(), "lon": lo.ravel(),
            "z": np.nan_to_num(np.asarray(elevation, float)).ravel(),
            "m": np.nan_to_num(np.asarray(land_sea, float)).ravel()}

    mlat = np.arange(lat.min(), lat.max() + 1e-6, mesh_deg)
    mlon = np.arange(lon.min(), lon.max() + 1e-6, mesh_deg)
    ma, mo = np.meshgrid(mlat, mlon, indexing="ij")
    mesh = {"lat": ma.ravel(), "lon": mo.ravel()}
    owner, _ = knn(grid["lat"], grid["lon"], mesh["lat"], mesh["lon"], 1)       # nearest mesh node
    owner = owner[:, 0]
    count = np.bincount(owner, minlength=mesh["lat"].size)
    mesh["z"] = np.bincount(owner, grid["z"], mesh["lat"].size) / np.maximum(count, 1)
    mesh["m"] = np.bincount(owner, grid["m"], mesh["lat"].size) / np.maximum(count, 1)

    enc_nbr, enc_d = knn(mesh["lat"], mesh["lon"], grid["lat"], grid["lon"], k_enc)
    dec_nbr, dec_d = knn(grid["lat"], grid["lon"], mesh["lat"], mesh["lon"], k_dec)
    mesh_nbr, mesh_d = knn(mesh["lat"], mesh["lon"], mesh["lat"], mesh["lon"], k_mesh, exclude_self=True)
    local = build_graph(lat, lon, elevation, land_sea, k=k_local)

    def scaled(v):
        return (v - v.mean()) / max(np.ptp(v) / 2, 1e-6)

    out = {
        "nbr": local["nbr"], "edge": local["edge"],
        "enc_nbr": enc_nbr, "enc_edge": pair_features(mesh, grid, enc_nbr, enc_d),
        "dec_nbr": dec_nbr, "dec_edge": pair_features(grid, mesh, dec_nbr, dec_d),
        "mesh_nbr": mesh_nbr, "mesh_edge": pair_features(mesh, mesh, mesh_nbr, mesh_d),
        "mesh_static": np.stack([scaled(mesh["lat"]), scaled(mesh["lon"]), mesh["z"] / 1000.0, mesh["m"]], -1)
                         .astype("float32"),
        "mesh_shape": np.array([mlat.size, mlon.size]),
    }
    if cache is not None:
        np.savez(cache, **out)
    return out
