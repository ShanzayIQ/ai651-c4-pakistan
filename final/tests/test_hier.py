"""Tests for the two-level GNN on fake data: pytest final/tests -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401
from gnn import corrected  # noqa: E402
from hgnn import HierGNN  # noqa: E402
from hgraph import build_hgraph, knn  # noqa: E402
from test_final import FakeInputs  # noqa: E402


def grid():
    return np.arange(30.0, 33.01, 0.25), np.arange(70.0, 73.51, 0.25)   # 13 x 15


def hgraph_t(lat, lon):
    elev = np.add.outer(np.arange(lat.size) * 50.0, np.zeros(lon.size))
    g = build_hgraph(lat, lon, elev, np.ones_like(elev), mesh_deg=1.0, k_enc=8, k_local=4)
    return g, {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in g.items() if k != "mesh_shape"}


def test_mesh_and_tables():
    lat, lon = grid()
    g, _ = hgraph_t(lat, lon)
    assert tuple(g["mesh_shape"]) == (4, 4)                    # 30..33 x 70..73 at 1 deg
    n, m = lat.size * lon.size, 16
    assert g["enc_nbr"].shape == (m, 8) and g["enc_nbr"].max() < n
    assert g["dec_nbr"].shape == (n, 3) and g["dec_nbr"].max() < m
    assert g["mesh_nbr"].shape == (m, 8) and not (g["mesh_nbr"] == np.arange(m)[:, None]).any()
    assert g["mesh_static"].shape == (m, 4)
    for key in ("enc_edge", "dec_edge", "mesh_edge", "edge"):
        assert g[key].shape[-1] == 5 and np.isfinite(g[key]).all()


def test_decoder_uses_nearest_mesh_node():
    nbr, _ = knn(np.array([30.1]), np.array([70.1]), np.array([30.0, 31.0, 30.0]), np.array([70.0, 70.0, 71.0]), 1)
    assert nbr[0, 0] == 0


def test_untrained_hier_returns_aifs_and_has_gradients():
    lat, lon = grid()
    _, gt = hgraph_t(lat, lon)
    model = HierGNN(c_in=2, hidden=16, proc_layers=2, local_layers=1)
    aifs = torch.rand(2, lat.size, lon.size) * 10
    out = corrected(model, FakeInputs(), gt, aifs, torch.ones(2), torch.ones(2))
    assert torch.allclose(out, aifs)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    loss = corrected(model, FakeInputs("temperature"), gt, aifs, torch.ones(2), torch.ones(2)).pow(2).mean()
    loss.backward()
    assert model.processor[0].edge[0].weight.grad.abs().sum() > 0    # mesh layers are on the path
    assert model.encoder.node[0].weight.grad.abs().sum() > 0


def test_quantile_head_hier():
    lat, lon = grid()
    _, gt = hgraph_t(lat, lon)
    model = HierGNN(c_in=2, hidden=16, proc_layers=1, n_out=4)
    torch.nn.init.normal_(model.head.weight, std=1.0)
    q = corrected(model, FakeInputs(), gt, torch.rand(1, lat.size, lon.size), torch.ones(1), torch.ones(1))
    assert q.shape == (1, 4, lat.size, lon.size) and (q[:, 1:] >= q[:, :-1] - 1e-6).all()
