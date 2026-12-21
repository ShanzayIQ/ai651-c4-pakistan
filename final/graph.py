"""The grid graph for the GNN correction (O4): k nearest neighbours on the 0.25 deg box.

Nodes  every grid point of the box the aligned files use (61 x 73 = 4453 for the Pakistan
       box), the same domain the U-Net sees. Scores are still computed on Pakistan only.
Edges  each node receives messages from its k nearest neighbours by great-circle distance
       (self excluded). Connectivity is symmetric in practice on a regular grid, but edges
       are stored per direction because some features are signed (uphill != downhill).
Edge features (5), receiver i, sender j:
       0 distance / 25 km
       1 eastward offset of j from i / 25 km      (signed)
       2 northward offset of j from i / 25 km     (signed)
       3 (elevation_j - elevation_i) / 1000 m     (signed; terrain, H1)
       4 |land_sea_j - land_sea_i|                (marks coastline edges)
The graph is static: built once from the grid and ERA5 orography, cached as .npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_KM = 6371.0
N_EDGE_FEATURES = 5


def neighbour_table(lat: np.ndarray, lon: np.ndarray, k: int = 8, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours of every grid point, nodes numbered row-major (lat, lon).

    Returns nbr (N, k) int64 and dist_km (N, k), sorted by distance; ties broken by index."""
    la, lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    n = la.size
    if k >= n:
        raise ValueError("k must be smaller than the number of nodes")
    nbr = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = _haversine(la[s:e, None], lo[s:e, None], la[None, :], lo[None, :])
        d[np.arange(e - s), np.arange(s, e)] = np.inf           # no self-loops
        # stable sort on (distance rounded to 1 m, index) so equal distances break by index
        order = np.lexsort((np.broadcast_to(np.arange(n), d.shape), np.round(d, 3)), axis=1)[:, :k]
        nbr[s:e] = order
        dist[s:e] = np.take_along_axis(d, order, axis=1)
    return nbr, dist


def _haversine(la1, lo1, la2, lo2):
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def edge_features(lat, lon, elevation, land_sea, nbr, dist_km) -> np.ndarray:
    """(N, k, 5) float32 edge features, see the module docstring."""
    la, lo = np.meshgrid(np.asarray(lat, float), np.asarray(lon, float), indexing="ij")
    la, lo = la.ravel(), lo.ravel()
    z = np.nan_to_num(np.asarray(elevation, float).ravel())
    m = np.nan_to_num(np.asarray(land_sea, float).ravel())
    i = np.repeat(np.arange(la.size)[:, None], nbr.shape[1], axis=1)
    j = nbr
    km_per_deg = np.pi * EARTH_KM / 180.0
    dx = (lo[j] - lo[i]) * km_per_deg * np.cos(np.deg2rad((la[i] + la[j]) / 2))
    dy = (la[j] - la[i]) * km_per_deg
    feats = np.stack([dist_km / 25.0, dx / 25.0, dy / 25.0, (z[j] - z[i]) / 1000.0, np.abs(m[j] - m[i])], -1)
    return feats.astype("float32")


def build_graph(lat, lon, elevation, land_sea, k: int = 8, cache: Path | None = None) -> dict:
    """{'nbr': (N, k) int64, 'edge': (N, k, 5) float32, 'shape': (ny, nx), 'k': k}, cached if asked."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if cache is not None and Path(cache).exists():
        g = dict(np.load(cache))
        if (tuple(g["shape"]) == (lat.size, lon.size) and int(g["k"]) == k
                and np.allclose(g["lat"], lat) and np.allclose(g["lon"], lon)):
            return {"nbr": g["nbr"], "edge": g["edge"], "shape": (lat.size, lon.size), "k": k}
    nbr, dist = neighbour_table(lat, lon, k)
    edge = edge_features(lat, lon, elevation, land_sea, nbr, dist)
    if cache is not None:
        np.savez(cache, nbr=nbr, edge=edge, shape=np.array([lat.size, lon.size]), k=np.array(k),
                 lat=lat, lon=lon)
    return {"nbr": nbr, "edge": edge, "shape": (lat.size, lon.size), "k": k}
