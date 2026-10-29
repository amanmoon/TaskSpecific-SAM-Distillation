"""U-Net family: U-Net, Attention U-Net, Residual U-Net and UNet++ (all 2D).

Every model maps [B, in_ch, H, W] -> [B, out_ch, H, W] logits. H and W must be
divisible by 16 (four 2x down-sampling stages).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, DoubleConv, ResBlock, UpConcat, init_weights


def _widths(base: int):
    return [base, base * 2, base * 4, base * 8, base * 16]


# ---------------------------------------------------------------------------
# U-Net (Ronneberger et al., 2015)
# ---------------------------------------------------------------------------


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        w = _widths(base)
        self.enc = nn.ModuleList([DoubleConv(in_ch, w[0])] + [DoubleConv(w[i], w[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        self.dec = nn.ModuleList([UpConcat(w[i + 1], w[i], w[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(w[0], out_ch, 1)
        init_weights(self)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up in self.dec:
            x = up(x, skips.pop())
        return self.head(x)


# ---------------------------------------------------------------------------
# Attention U-Net (Oktay et al., 2018): additive attention gates on skips
# ---------------------------------------------------------------------------


class AttentionGate(nn.Module):
    def __init__(self, ch_gate, ch_skip, ch_inter):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(ch_gate, ch_inter, 1, bias=False), nn.BatchNorm2d(ch_inter))
        self.wx = nn.Sequential(nn.Conv2d(ch_skip, ch_inter, 1, bias=False), nn.BatchNorm2d(ch_inter))
        self.psi = nn.Sequential(nn.Conv2d(ch_inter, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        # g: gating signal (already upsampled to x's resolution)
        a = self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))
        return x * a


class AttnUp(nn.Module):
    def __init__(self, cin_deep, cin_skip, cout):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                ConvBNAct(cin_deep, cin_skip))
        self.gate = AttentionGate(cin_skip, cin_skip, max(cin_skip // 2, 8))
        self.fuse = DoubleConv(cin_skip * 2, cout)

    def forward(self, x, skip):
        g = self.up(x)
        return self.fuse(torch.cat([self.gate(g, skip), g], dim=1))


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        w = _widths(base)
        self.enc = nn.ModuleList([DoubleConv(in_ch, w[0])] + [DoubleConv(w[i], w[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        self.dec = nn.ModuleList([AttnUp(w[i + 1], w[i], w[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(w[0], out_ch, 1)
        init_weights(self)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up in self.dec:
            x = up(x, skips.pop())
        return self.head(x)


# ---------------------------------------------------------------------------
# Residual U-Net (ResUNet; Zhang et al., 2018 style)
# ---------------------------------------------------------------------------


class ResStage(nn.Sequential):
    def __init__(self, cin, cout, stride):
        super().__init__(ResBlock(cin, cout, stride), ResBlock(cout, cout))


class ResUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        w = _widths(base)
        self.stem = nn.Sequential(ConvBNAct(in_ch, w[0]), ResBlock(w[0], w[0]))
        self.enc = nn.ModuleList([ResStage(w[i], w[i + 1], 2) for i in range(4)])
        self.dec = nn.ModuleList([UpConcat(w[i + 1], w[i], w[i], block=lambda a, b: ResStage(a, b, 1))
                                  for i in reversed(range(4))])
        self.head = nn.Conv2d(w[0], out_ch, 1)
        init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        skips = [x]
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
        x = skips.pop()
        for up in self.dec:
            x = up(x, skips.pop())
        return self.head(x)


# ---------------------------------------------------------------------------
# UNet++ (Zhou et al., 2018): nested dense skip pathways
# ---------------------------------------------------------------------------


class UNetPlusPlus(nn.Module):
    """UNet++ with optional deep supervision (averaged at inference)."""

    def __init__(self, in_ch=3, out_ch=1, base=32, deep_supervision=False):
        super().__init__()
        w = _widths(base)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.deep_supervision = deep_supervision
        # nodes[i][j]: depth i, j-th nested column
        self.nodes = nn.ModuleDict()
        for i in range(5):
            cin = in_ch if i == 0 else w[i - 1]
            self.nodes[f"{i}_0"] = DoubleConv(cin, w[i])
        for j in range(1, 5):
            for i in range(0, 5 - j):
                cin = w[i] * j + w[i + 1]
                self.nodes[f"{i}_{j}"] = DoubleConv(cin, w[i])
        self.heads = nn.ModuleList([nn.Conv2d(w[0], out_ch, 1) for _ in range(4 if deep_supervision else 1)])
        init_weights(self)

    def forward(self, x):
        X = {}
        for i in range(5):
            X[(i, 0)] = self.nodes[f"{i}_0"](x if i == 0 else self.pool(X[(i - 1, 0)]))
        for j in range(1, 5):
            for i in range(0, 5 - j):
                feats = [X[(i, k)] for k in range(j)] + [self.up(X[(i + 1, j - 1)])]
                X[(i, j)] = self.nodes[f"{i}_{j}"](torch.cat(feats, dim=1))
        if not self.deep_supervision:
            return self.heads[0](X[(0, 4)])
        outs = [self.heads[j - 1](X[(0, j)]) for j in range(1, 5)]
        if self.training:
            return outs  # list of logits; the loss averages them
        return torch.stack(outs, 0).mean(0)
