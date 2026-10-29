"""DeepLabV3+ (Chen et al., 2018) with a ResNet-18-style encoder trained from scratch.

Output stride 8 by default (last two stages dilated instead of strided), which
keeps a useful spatial grid for small medical images (128 px -> 16x16).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, ResBlock, init_weights


class ASPP(nn.Module):
    def __init__(self, cin, cout, rates):
        super().__init__()
        self.branches = nn.ModuleList([ConvBNAct(cin, cout, 1)] + [ConvBNAct(cin, cout, 3, d=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False), nn.ReLU(inplace=True))
        self.project = nn.Sequential(ConvBNAct(cout * (len(rates) + 2), cout, 1), nn.Dropout(0.1))

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        feats.append(F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.project(torch.cat(feats, dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, output_stride=8, aspp_rates=(4, 8, 12), aspp_ch=None):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8]
        aspp_ch = aspp_ch or base * 8
        # stem: stride 4 (conv s2 + conv + maxpool s2)
        self.stem = nn.Sequential(ConvBNAct(in_ch, w[0], 3, 2), ConvBNAct(w[0], w[0]), nn.MaxPool2d(3, 2, 1))
        s3, d3 = (2, 1) if output_stride == 16 else (1, 2)
        d4 = 2 if output_stride == 16 else 4
        self.layer1 = nn.Sequential(ResBlock(w[0], w[0]), ResBlock(w[0], w[0]))            # /4  (low-level)
        self.layer2 = nn.Sequential(ResBlock(w[0], w[1], 2), ResBlock(w[1], w[1]))          # /8
        self.layer3 = nn.Sequential(ResBlock(w[1], w[2], s3, d3), ResBlock(w[2], w[2], 1, d3))  # /8 or /16
        self.layer4 = nn.Sequential(ResBlock(w[2], w[3], 1, d4), ResBlock(w[3], w[3], 1, d4))   # same
        self.aspp = ASPP(w[3], aspp_ch, aspp_rates)
        self.low_proj = ConvBNAct(w[0], 48, 1)
        self.decoder = nn.Sequential(ConvBNAct(aspp_ch + 48, aspp_ch), ConvBNAct(aspp_ch, aspp_ch))
        self.head = nn.Conv2d(aspp_ch, out_ch, 1)
        init_weights(self)

    def forward(self, x):
        size = x.shape[-2:]
        low = self.layer1(self.stem(x))
        high = self.aspp(self.layer4(self.layer3(self.layer2(low))))
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        y = self.decoder(torch.cat([high, self.low_proj(low)], dim=1))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)
