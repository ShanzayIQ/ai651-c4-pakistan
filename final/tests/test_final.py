"""Unit tests on fake data: pytest final/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401
from compare import exceed_prob  # noqa: E402
from gnn import GridGNN, corrected, quantile_loss  # noqa: E402
from graph import build_graph, neighbour_table  # noqa: E402


def small_grid():
    return np.arange(30.0, 31.01, 0.25), np.arange(70.0, 71.51, 0.25)   # 5 x 7


def test_neighbours_are_nearest_and_not_self():
    lat, lon = small_grid()
    nbr, dist = neighbour_table(lat, lon, k=8)
    n = lat.size * lon.size
    assert nbr.shape == (n, 8)
    assert not (nbr == np.arange(n)[:, None]).any()
    assert (np.diff(dist, axis=1) >= -1e-9).all()
    centre = 2 * lon.size + 3                     # interior point: its 8 neighbours are the 3x3 ring
    ring = {(2 + di) * lon.size + 3 + dj for di in (-1, 0, 1) for dj in (-1, 0, 1)} - {centre}
    assert set(nbr[centre]) == ring


def test_edge_features_signed():
    lat, lon = small_grid()
    elev = np.arange(lat.size)[:, None] * 100.0 + np.zeros(lon.size)   # rises northwards
    g = build_graph(lat, lon, elev, np.ones_like(elev), k=4)
    i = 2 * lon.size + 3
    for slot, j in enumerate(g["nbr"][i]):
        dy = g["edge"][i, slot, 2]
        dz = g["edge"][i, slot, 3]
        assert np.sign(dy) == np.sign(dz)           # north = uphill here
    assert g["edge"].shape[-1] == 5


class FakeInputs:
    """Stands in for unet.Inputs: 2 channels, no padding."""
    def __init__(self, variable="rain"):
        self.variable, self.n_channels = variable, 2

    def build(self, aifs, lead, doy, ifs=None):
        return torch.stack([aifs, lead[:, None, None].expand_as(aifs)], 1)

    def crop(self, t):
        return t


def graph_t(lat, lon, k=4):
    g = build_graph(lat, lon, np.zeros((lat.size, lon.size)), np.ones((lat.size, lon.size)), k=k)
    return {"nbr": torch.from_numpy(g["nbr"]), "edge": torch.from_numpy(g["edge"])}


def test_untrained_gnn_returns_aifs():
    lat, lon = small_grid()
    gt = graph_t(lat, lon)
    aifs = torch.rand(3, lat.size, lon.size) * 20
    model = GridGNN(c_in=2, hidden=16, layers=2)
    out = corrected(model, FakeInputs(), gt, aifs, torch.ones(3), torch.ones(3))
    assert torch.allclose(out, aifs)


def test_quantile_head_monotone_and_nonnegative():
    lat, lon = small_grid()
    gt = graph_t(lat, lon)
    model = GridGNN(c_in=2, hidden=16, layers=2, n_out=5)
    torch.nn.init.normal_(model.head.weight, std=1.0)
    aifs = torch.rand(2, lat.size, lon.size)
    q = corrected(model, FakeInputs(), gt, aifs, torch.ones(2), torch.ones(2))
    assert q.shape == (2, 5, lat.size, lon.size)
    assert (q >= 0).all() and (q[:, 1:] >= q[:, :-1] - 1e-6).all()


def test_quantile_loss_trains_and_ignores_nan():
    taus = torch.tensor([0.1, 0.5, 0.9])
    obs = torch.tensor([[[1.0, float("nan")]]])
    q = torch.zeros(1, 3, 1, 2, requires_grad=True)
    loss = quantile_loss(q, obs, taus)
    loss.backward()
    assert torch.isfinite(loss) and q.grad[..., 1].abs().sum() == 0


def test_exceed_prob():
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[1.0, 5.0, 10.0]])
    assert exceed_prob(q, taus, 5.0)[0] == pytest.approx(0.5)
    assert exceed_prob(q, taus, 0.5)[0] == pytest.approx(1 - 0.05)
    assert exceed_prob(q, taus, 1000.0)[0] == 0.0
    assert 0 < exceed_prob(q, taus, 10.5)[0] < 0.1


def test_temp_p95_lookup(tmp_path):
    lat, lon = small_grid()
    md = ["04-01", "04-02"]
    p95 = xr.Dataset({"p95_c": (("month_day", "lat", "lon"), np.stack([np.full((lat.size, lon.size), 40.0),
                                                                        np.full((lat.size, lon.size), 41.0)]))},
                     coords={"month_day": md, "lat": lat, "lon": lon})
    path = tmp_path / "p95.nc"
    p95.to_netcdf(path)
    valid = xr.DataArray(np.array([["2026-04-01", "2026-04-02"], ["2026-03-31", "2026-04-01"]], dtype="datetime64[ns]"),
                         dims=("init_time", "lead_day"), coords={"init_time": [0, 1], "lead_day": [1, 2]})
    out = common.temp_p95_by_valid_date(valid, path)
    assert out.dims == ("init_time", "lead_day", "lat", "lon")
    assert float(out[0, 1, 0, 0]) == 41.0 and np.isnan(out[1, 0, 0, 0]) and float(out[1, 1, 0, 0]) == 40.0
