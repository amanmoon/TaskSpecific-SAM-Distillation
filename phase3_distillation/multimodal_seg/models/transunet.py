"""TransUNet-style hybrid (Chen et al., 2021): CNN encoder + ViT bottleneck + U-Net decoder.

The CNN encoder produces skip features at /2, /4, /8 and a /16 feature map that
is flattened into tokens and processed by a stack of Transformer encoder layers
(global self-attention). The decoder upsamples with skip connections.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, DoubleConv, ResBlock, UpConcat, init_weights


class TransformerLayer(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TransUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, img_size=256, embed_dim=256, depth=4, heads=8, drop=0.1):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8]
        self.stem = nn.Sequential(ConvBNAct(in_ch, w[0]), ConvBNAct(w[0], w[0]))        # /1
        self.enc1 = nn.Sequential(ResBlock(w[0], w[1], 2), ResBlock(w[1], w[1]))         # /2
        self.enc2 = nn.Sequential(ResBlock(w[1], w[2], 2), ResBlock(w[2], w[2]))         # /4
        self.enc3 = nn.Sequential(ResBlock(w[2], w[3], 2), ResBlock(w[3], w[3]))         # /8
        self.patch = nn.Conv2d(w[3], embed_dim, 2, 2)                                    # /16 tokens
        g = img_size // 16
        self.grid = g
        self.pos = nn.Parameter(torch.zeros(1, embed_dim, g, g))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([TransformerLayer(embed_dim, heads, 4.0, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.bottleneck = ConvBNAct(embed_dim, w[3] * 2)
        self.up3 = UpConcat(w[3] * 2, w[3], w[3])
        self.up2 = UpConcat(w[3], w[2], w[2])
        self.up1 = UpConcat(w[2], w[1], w[1])
        self.up0 = UpConcat(w[1], w[0], w[0])
        self.head = nn.Conv2d(w[0], out_ch, 1)
        init_weights(self)

    def _pos(self, h, w):
        if (h, w) == (self.grid, self.grid):
            return self.pos
        return F.interpolate(self.pos, size=(h, w), mode="bicubic", align_corners=False)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        t = self.patch(s3)
        b, c, h, w = t.shape
        t = self.drop(t + self._pos(h, w))
        t = t.flatten(2).transpose(1, 2)               # [B, N, C]
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).transpose(1, 2).reshape(b, c, h, w)
        y = self.bottleneck(t)
        y = self.up3(y, s3)
        y = self.up2(y, s2)
        y = self.up1(y, s1)
        y = self.up0(y, s0)
        return self.head(y)
