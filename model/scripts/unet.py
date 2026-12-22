"""The learned correction (O4): a small U-Net that predicts the residual ERA5 - AIFS.

One sample = one forecast start date and lead day: the whole Pakistan box (61 x 73 points,
padded to 64 x 80 so it halves cleanly twice). Input channels:

    0  log(1 + AIFS rain)              the forecast being corrected (temperature:
                                       (AIFS daily maximum - 25 C) / 10)
    1  lead day / 10                   corrections differ with lead time
    2  sin(day of year), 3 cos(...)    of the valid date: the season
    4  elevation / 1000 m              ERA5 orography (terrain, H1)
    5  land-sea mask
    6  latitude, 7 longitude (scaled)  lets the network learn place-specific bias
    8  log(1 + IFS rain)               only with --inputs aifs+ifs: a second opinion from
                                       the physics model, which forecasts heavy-rain days
                                       at closer to the right frequency

Output: one map, the residual r. The corrected rain is max(AIFS + r, 0), so rain is
never negative; corrected temperature is simply AIFS + r. The last layer starts at zero, so an untrained network returns raw AIFS.

The network is shared by every grid point and season. That is the point of it: the
per-point, per-season baselines had to learn each place and season from its own few wet
days, which failed in the dry season.

Losses (see `rain_loss`):
    quantile  pinball loss at quantile tau (0.5 = median): the proposal's loss for rain.
    mse       squared error: for comparison, expected to give smooth forecasts that score
              well on RMSE but miss heavy rain.
Weighting of cases by the OBSERVED rain:
    step      cases at or above heavy_mm count (1 + heavy_weight) times. A single cut-off
              makes the network pile forecasts just above it (x20 and x50 at 25 mm did).
    amount    weight = 1 + rain / scale (scale 10 mm: 40 mm counts 5x, 80 mm 9x), growing
              smoothly with the amount, so no single threshold is special.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_CHANNELS = 8
PAD_TO = (64, 80)


# ----------------------------------------------------------------------------- network
class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(4, c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(4, c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2(nn.Module):
    """2-level U-Net: 64x80 -> 32x40 -> 16x20 and back, with skip connections."""

    def __init__(self, c_in: int = N_CHANNELS, base: int = 16):
        super().__init__()
        self.enc1 = ConvBlock(c_in, base)
        self.enc2 = ConvBlock(base, 2 * base)
        self.mid = ConvBlock(2 * base, 4 * base)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = ConvBlock(4 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = ConvBlock(2 * base, base)
        self.out = nn.Conv2d(base, 1, 1)
        nn.init.zeros_(self.out.weight)       # start as "no correction"
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        m = self.mid(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)[:, 0]


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- inputs
class Inputs:
    """Builds input tensors batch by batch, so only the rain maps are held per sample."""

    def __init__(self, lat, lon, elevation, land_sea, use_ifs: bool = False, variable: str = "rain"):
        if variable not in ("rain", "temperature"):
            raise ValueError(variable)
        self.variable = variable
        self.ny, self.nx = len(lat), len(lon)
        self.use_ifs = use_ifs
        self.n_channels = N_CHANNELS + (1 if use_ifs else 0)
        la = (np.asarray(lat) - np.mean(lat)) / (np.ptp(lat) / 2)
        lo = (np.asarray(lon) - np.mean(lon)) / (np.ptp(lon) / 2)
        static = np.stack([
            np.asarray(elevation, dtype="float32") / 1000.0,
            np.asarray(land_sea, dtype="float32"),
            np.repeat(la[:, None], self.nx, 1),
            np.repeat(lo[None, :], self.ny, 0),
        ]).astype("float32")
        self.static = torch.from_numpy(np.nan_to_num(static))

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        """Bring a forecast field to roughly unit size for the network."""
        if self.variable == "rain":
            return torch.log1p(x.clamp(min=0))
        return (x - 25.0) / 10.0

    def pad(self, t: torch.Tensor) -> torch.Tensor:
        """Pad the last two dims to PAD_TO by repeating the edge."""
        py, px = PAD_TO[0] - self.ny, PAD_TO[1] - self.nx
        return F.pad(t, (0, px, 0, py), mode="replicate")

    def crop(self, t: torch.Tensor) -> torch.Tensor:
        return t[..., : self.ny, : self.nx]

    def build(self, aifs: torch.Tensor, lead: torch.Tensor, doy: torch.Tensor, ifs=None) -> torch.Tensor:
        """aifs (B, ny, nx) in mm; lead (B,) in days; doy (B,) day of year of the valid date;
        ifs (B, ny, nx) in mm, required when the Inputs were made with use_ifs=True."""
        b = aifs.shape[0]
        ang = 2 * np.pi * doy / 365.25
        scalars = torch.stack([lead / 10.0, torch.sin(ang), torch.cos(ang)], 1)   # (B, 3)
        maps = scalars[:, :, None, None].expand(b, 3, self.ny, self.nx)
        parts = [self.scale(aifs)[:, None], maps, self.static[None].expand(b, -1, -1, -1)]
        if self.use_ifs:
            if ifs is None:
                raise ValueError("these inputs need the IFS forecast")
            parts.append(self.scale(ifs)[:, None])
        return self.pad(torch.cat(parts, 1))


def correct(model: nn.Module, inputs: Inputs, aifs, lead, doy, ifs=None) -> torch.Tensor:
    """Corrected forecast (B, ny, nx) = AIFS + predicted residual (rain: floored at 0)."""
    r = inputs.crop(model(inputs.build(aifs, lead, doy, ifs)))
    return torch.relu(aifs + r) if inputs.variable == "rain" else aifs + r


# ----------------------------------------------------------------------------- loss
def rain_loss(pred, obs, kind: str = "quantile", tau: float = 0.5,
              heavy_mm: float = 25.0, heavy_weight: float = 4.0, valid=None,
              weighting: str = "step", scale: float = 10.0) -> torch.Tensor:
    """Weighted mean loss over valid points, weighted by the OBSERVED rain so the rare events
    that matter are not drowned out by dry days (see the module docstring)."""
    if valid is None:
        valid = torch.isfinite(obs)
    o = torch.nan_to_num(obs)
    e = o - pred
    if kind == "mse":
        point = e ** 2
    elif kind == "quantile":
        point = torch.maximum(tau * e, (tau - 1) * e)
    else:
        raise ValueError(kind)
    if weighting == "step":
        w = 1.0 + heavy_weight * (o >= heavy_mm).float()
    elif weighting == "amount":
        w = 1.0 + o.clamp(min=0) / scale
    elif weighting == "none":
        w = torch.ones_like(o)
    else:
        raise ValueError(weighting)
    w = w * valid.float()
    return (point * w).sum() / w.sum().clamp(min=1.0)
