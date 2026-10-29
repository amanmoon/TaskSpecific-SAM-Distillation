"""3D U-Net (Cicek et al., 2016) for patch-based volumetric segmentation.

Input [B, 1, D, H, W]; D, H and W must be divisible by 16. Anisotropic pooling
is not used, so pick patch depths that are multiples of 16 (e.g. 32 or 48).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import init_weights


class DoubleConv3d(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv3d(cin, cout, 3, 1, 1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, True),
            nn.Conv3d(cout, cout, 3, 1, 1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, True),
        )


class UNet3D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=16):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([DoubleConv3d(in_ch, w[0])] + [DoubleConv3d(w[i], w[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList([nn.ConvTranspose3d(w[i + 1], w[i], 2, 2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([DoubleConv3d(w[i] * 2, w[i]) for i in reversed(range(4))])
        self.head = nn.Conv3d(w[0], out_ch, 1)
        init_weights(self)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = up(x)
            s = skips.pop()
            if x.shape[-3:] != s.shape[-3:]:
                x = F.interpolate(x, size=s.shape[-3:], mode="trilinear", align_corners=False)
            x = dec(torch.cat([s, x], dim=1))
        return self.head(x)
