"""SegFormer-style model (Xie et al., 2021): hierarchical Mix Transformer + all-MLP decoder.

Default widths follow MiT-B0 (dims 32/64/160/256, depths 2/2/2/2), trained from
scratch. Efficient self-attention uses spatial reduction (sr_ratios) so the
cost stays manageable at high resolution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import init_weights


class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, dim, k, s):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, k, s, k // 2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)
        b, c, h, w = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), h, w


class EfficientAttention(nn.Module):
    def __init__(self, dim, heads, sr):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr = sr
        if sr > 1:
            self.sr_conv = nn.Conv2d(dim, dim, sr, sr)
            self.sr_norm = nn.LayerNorm(dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.heads, c // self.heads).transpose(1, 2)
        if self.sr > 1:
            xs = x.transpose(1, 2).reshape(b, c, h, w)
            xs = self.sr_norm(self.sr_conv(xs).flatten(2).transpose(1, 2))
        else:
            xs = x
        kv = self.kv(xs).reshape(b, -1, 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class MixFFN(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        hid = dim * ratio
        self.fc1 = nn.Linear(dim, hid)
        self.dw = nn.Conv2d(hid, hid, 3, 1, 1, groups=hid)
        self.fc2 = nn.Linear(hid, dim)

    def forward(self, x, h, w):
        x = self.fc1(x)
        b, n, c = x.shape
        x = self.dw(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class MiTBlock(nn.Module):
    def __init__(self, dim, heads, sr, drop_path=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = EfficientAttention(dim, heads, sr)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim)
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x, h, w):
        x = x + self._dp(self.attn(self.n1(x), h, w))
        return x + self._dp(self.ffn(self.n2(x), h, w))


class SegFormer(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, dims=(32, 64, 160, 256), depths=(2, 2, 2, 2), heads=(1, 2, 5, 8),
                 sr_ratios=(8, 4, 2, 1), decoder_dim=256, drop_path=0.1):
        super().__init__()
        self.embeds = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        dp = torch.linspace(0, drop_path, sum(depths)).tolist()
        k = 0
        for i in range(4):
            cin = in_ch if i == 0 else dims[i - 1]
            self.embeds.append(OverlapPatchEmbed(cin, dims[i], 7 if i == 0 else 3, 4 if i == 0 else 2))
            self.stages.append(nn.ModuleList([MiTBlock(dims[i], heads[i], sr_ratios[i], dp[k + j]) for j in range(depths[i])]))
            self.norms.append(nn.LayerNorm(dims[i]))
            k += depths[i]
        self.linears = nn.ModuleList([nn.Conv2d(d, decoder_dim, 1) for d in dims])
        self.fuse = nn.Sequential(nn.Conv2d(decoder_dim * 4, decoder_dim, 1, bias=False),
                                  nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head = nn.Conv2d(decoder_dim, out_ch, 1)
        init_weights(self)

    def forward(self, x):
        size = x.shape[-2:]
        feats = []
        for embed, blocks, norm in zip(self.embeds, self.stages, self.norms):
            t, h, w = embed(x)
            for blk in blocks:
                t = blk(t, h, w)
            x = norm(t).transpose(1, 2).reshape(t.shape[0], -1, h, w)
            feats.append(x)
        target = feats[0].shape[-2:]
        ups = [F.interpolate(lin(f), size=target, mode="bilinear", align_corners=False) if i else lin(f)
               for i, (lin, f) in enumerate(zip(self.linears, feats))]
        y = self.head(self.fuse(torch.cat(ups[::-1], dim=1)))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)
