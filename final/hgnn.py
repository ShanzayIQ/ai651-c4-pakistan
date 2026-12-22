"""Two-level ("mini-AIFS") GNN correction: grid -> coarse mesh -> grid, then a local refinement.

    grid encoder   MLP on the U-Net's input channels at every 0.25 deg point
    encoder        one bipartite message layer, grid -> 1 deg mesh (k_enc nearest grid points)
    processor      `proc_layers` interaction-network layers on the mesh (k_mesh neighbours):
                   carries information ~450 km, the scale of monsoon systems and heat domes
    decoder        one bipartite layer, mesh -> grid (3 nearest mesh nodes, as in AIFS), added
                   to the grid's own encoding (skip connection)
    local          `local_layers` layers of the flat terrain-aware grid graph (gnn.MessageLayer)
    head           zero-initialised, so an untrained network returns raw AIFS; point or
                   quantile output exactly as gnn.GridGNN (gnn.corrected handles both)
"""
from __future__ import annotations

import torch
from torch import nn

from gnn import MessageLayer, mlp


class BipartiteLayer(nn.Module):
    """Messages from senders to receivers of another node set (same maths as MessageLayer)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.edge = mlp(3 * hidden, hidden, hidden)
        self.node = mlp(2 * hidden, hidden, hidden)
        self.norm_e = nn.LayerNorm(hidden)
        self.norm_h = nn.LayerNorm(hidden)

    def forward(self, h_s, h_r, e, nbr):
        # h_s (B, Ns, H) senders; h_r (B, Nr, H) receivers; e (B, Nr, k, H); nbr (Nr, k) into senders
        k = nbr.shape[1]
        hi = h_r.unsqueeze(2).expand(-1, -1, k, -1)
        hj = h_s[:, nbr]
        e = self.norm_e(e + self.edge(torch.cat([hi, hj, e], -1)))
        h_r = self.norm_h(h_r + self.node(torch.cat([h_r, e.mean(2)], -1)))
        return h_r, e


class HierGNN(nn.Module):
    takes_graph_dict = True

    def __init__(self, c_in: int, e_in: int = 5, hidden: int = 64, proc_layers: int = 4,
                 local_layers: int = 1, n_out: int = 1, mesh_in: int = 4):
        super().__init__()
        self.n_out = n_out
        self.grid_enc = mlp(c_in, hidden, hidden)
        self.mesh_enc = mlp(mesh_in, hidden, hidden)
        self.enc_edge, self.mesh_edge = mlp(e_in, hidden, hidden), mlp(e_in, hidden, hidden)
        self.dec_edge, self.local_edge = mlp(e_in, hidden, hidden), mlp(e_in, hidden, hidden)
        self.encoder = BipartiteLayer(hidden)
        self.processor = nn.ModuleList(MessageLayer(hidden) for _ in range(proc_layers))
        self.decoder = BipartiteLayer(hidden)
        self.local = nn.ModuleList(MessageLayer(hidden) for _ in range(local_layers))
        self.head = nn.Linear(hidden, n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        """x (B, N, C) grid inputs; g: tensors from hgraph.build_hgraph. Returns (B, N, n_out)."""
        b = x.shape[0]
        ex = lambda f, t: f(t).unsqueeze(0).expand(b, *([-1] * t.dim()))  # noqa: E731
        hg = self.grid_enc(x)
        hm = self.mesh_enc(g["mesh_static"]).unsqueeze(0).expand(b, -1, -1)
        hm, _ = self.encoder(hg, hm, ex(self.enc_edge, g["enc_edge"]), g["enc_nbr"])
        e = ex(self.mesh_edge, g["mesh_edge"])
        for layer in self.processor:
            hm, e = layer(hm, e, g["mesh_nbr"])
        hg, _ = self.decoder(hm, hg, ex(self.dec_edge, g["dec_edge"]), g["dec_nbr"])
        e = ex(self.local_edge, g["edge"])
        for layer in self.local:
            hg, e = layer(hg, e, g["nbr"])
        return self.head(hg)
