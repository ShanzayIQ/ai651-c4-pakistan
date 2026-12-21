"""Grid graph network for the correction (O4): a compact edge-conditioned message-passing net.

Same job as model/scripts/unet.py: predict the residual ERA5 - AIFS for one start date and
lead day over the whole box, from the SAME input channels (unet.Inputs builds them). Only the
spatial operator differs, so a difference between the two can be put down to it:

    U-Net  multi-scale convolutions, receptive field of tens of grid points, isotropic kernels
    GNN    3 rounds of messages between k nearest neighbours (~75 km reach with k = 8), each
           message conditioned on distance, direction, elevation difference and coastline

Layer (interaction-network style, residual, post-norm):
    e_ij <- LN(e_ij + MLP_e([h_i, h_j, e_ij]))
    h_i  <- LN(h_i  + MLP_h([h_i, mean_j e_ij]))
Heads (zero-initialised, so an untrained network returns raw AIFS, as the U-Net does):
    point     one residual r            -> corrected = AIFS + r (rain: floored at 0)
    quantile  Q monotone residuals      -> corrected quantiles q_1 <= ... <= q_Q (rain: >= 0)
              q_1 = AIFS + r_1, q_{m+1} = q_m + softplus(d_m - 3)

Pure PyTorch with a dense (N, k) neighbour table: the graph is small and fixed, so no graph
library is needed and runs stay deterministic.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def mlp(c_in: int, hidden: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(c_in, hidden), nn.SiLU(), nn.Linear(hidden, c_out))


class MessageLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.edge = mlp(3 * hidden, hidden, hidden)
        self.node = mlp(2 * hidden, hidden, hidden)
        self.norm_e = nn.LayerNorm(hidden)
        self.norm_h = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, e: torch.Tensor, nbr: torch.Tensor):
        # h (B, N, H); e (B, N, k, H); nbr (N, k)
        k = nbr.shape[1]
        hi = h.unsqueeze(2).expand(-1, -1, k, -1)
        hj = h[:, nbr]                                   # (B, N, k, H)
        e = self.norm_e(e + self.edge(torch.cat([hi, hj, e], -1)))
        h = self.norm_h(h + self.node(torch.cat([h, e.mean(2)], -1)))
        return h, e


class GridGNN(nn.Module):
    def __init__(self, c_in: int, e_in: int = 5, hidden: int = 64, layers: int = 3, n_out: int = 1):
        super().__init__()
        self.n_out = n_out
        self.node_enc = mlp(c_in, hidden, hidden)
        self.edge_enc = mlp(e_in, hidden, hidden)
        self.layers = nn.ModuleList(MessageLayer(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, n_out)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, nbr: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
        """x (B, N, C) node inputs; nbr (N, k); edge (N, k, E). Returns (B, N, n_out)."""
        h = self.node_enc(x)
        e = self.edge_enc(edge).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        for layer in self.layers:
            h, e = layer(h, e, nbr)
        return self.head(h)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- inputs and outputs
def node_inputs(inputs, aifs, lead, doy, ifs=None) -> torch.Tensor:
    """(B, N, C) node features from unet.Inputs: the U-Net's channels, unpadded and flattened."""
    x = inputs.crop(inputs.build(aifs, lead, doy, ifs))          # (B, C, ny, nx)
    b, c = x.shape[:2]
    return x.reshape(b, c, -1).transpose(1, 2)


def corrected(model: GridGNN, inputs, graph_t: dict, aifs, lead, doy, ifs=None) -> torch.Tensor:
    """Point head: (B, ny, nx). Quantile head: (B, Q, ny, nx), monotone in Q."""
    x = node_inputs(inputs, aifs, lead, doy, ifs)
    if getattr(model, "takes_graph_dict", False):        # hgnn.HierGNN
        out = model(x, graph_t)                          # (B, N, Q)
    else:
        out = model(x, graph_t["nbr"], graph_t["edge"])  # (B, N, Q)
    b = aifs.shape[0]
    ny, nx = aifs.shape[-2:]
    out = out.transpose(1, 2).reshape(b, model.n_out, ny, nx)
    rain = inputs.variable == "rain"
    if model.n_out == 1:
        y = aifs + out[:, 0]
        return torch.relu(y) if rain else y
    first = aifs.unsqueeze(1) + out[:, :1]
    steps = F.softplus(out[:, 1:] - 3.0)
    q = torch.cat([first, first + torch.cumsum(steps, 1)], 1)
    return torch.relu(q) if rain else q


def quantile_loss(q: torch.Tensor, obs: torch.Tensor, taus: torch.Tensor, weighting: str = "amount",
                  scale: float = 10.0) -> torch.Tensor:
    """Pinball loss summed over quantiles (a CRPS approximation), weighted by the observed amount
    exactly as unet.rain_loss does ('amount': 1 + rain/scale, 'none': 1), over finite obs."""
    valid = torch.isfinite(obs)
    o = torch.nan_to_num(obs)
    e = o.unsqueeze(1) - q                                        # (B, Q, ny, nx)
    t = taus.view(1, -1, 1, 1)
    point = torch.maximum(t * e, (t - 1) * e).mean(1)             # mean over quantiles
    if weighting == "amount":
        w = 1.0 + o.clamp(min=0) / scale
    elif weighting == "none":
        w = torch.ones_like(o)
    else:
        raise ValueError(weighting)
    w = w * valid.float()
    return (point * w).sum() / w.sum().clamp(min=1.0)
