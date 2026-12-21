"""U-Net with any number of outputs, for the O4 distributional comparison.

The SAME architecture as model/scripts/unet.py's UNet2 (its ConvBlock is imported, read-only;
2 levels, base 16 channels, group norm, replicate padding to 64 x 80), with only the last 1x1
convolution widened from 1 to n_out maps, so the 8-quantile head is identical to the GNNs':
q_1 = AIFS + r_1, q_{m+1} = q_m + softplus(d_m - 3) (see gnn.corrected).

It takes the GNNs' calling convention, x (B, N, C) flattened node inputs, so train_gnn.py and
gnn.corrected run it unchanged: x is reshaped back to (B, C, ny, nx), padded exactly as
unet.Inputs.pad does, run through the U-Net, cropped and flattened again. The graph is ignored.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from unet import PAD_TO, ConvBlock


class UNetQ(nn.Module):
    takes_graph_dict = True                      # gnn.corrected then calls model(x, graph_t)

    def __init__(self, c_in: int, ny: int, nx: int, base: int = 16, n_out: int = 1):
        super().__init__()
        self.ny, self.nx, self.n_out = ny, nx, n_out
        self.enc1 = ConvBlock(c_in, base)
        self.enc2 = ConvBlock(base, 2 * base)
        self.mid = ConvBlock(2 * base, 4 * base)
        self.up2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2)
        self.dec2 = ConvBlock(4 * base, 2 * base)
        self.up1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2)
        self.dec1 = ConvBlock(2 * base, base)
        self.out = nn.Conv2d(base, n_out, 1)
        nn.init.zeros_(self.out.weight)          # start as "no correction", as UNet2 does
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, graph_t: dict | None = None) -> torch.Tensor:
        b, n, c = x.shape
        img = x.transpose(1, 2).reshape(b, c, self.ny, self.nx)
        img = F.pad(img, (0, PAD_TO[1] - self.nx, 0, PAD_TO[0] - self.ny), mode="replicate")
        e1 = self.enc1(img)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        m = self.mid(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        out = self.out(d1)[..., : self.ny, : self.nx]          # (B, Q, ny, nx)
        return out.reshape(b, self.n_out, n).transpose(1, 2)    # (B, N, Q)
