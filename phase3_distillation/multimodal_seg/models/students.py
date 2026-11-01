"""Extra 2D student architectures for SAM2 -> U-Net distillation.

All models map [B, in_ch, H, W] -> [B, out_ch, H, W] logits (H, W divisible by 16) and have a
stride-16 bottleneck, so feature distillation against the SAM2 image embedding (S/16 grid) works.

With ``deep_supervision=True`` the model returns, *in training mode only*, a list
``[main (H), aux (H/2), aux (H/4), aux (H/8)]`` of logits; in eval mode it always returns the
main full-resolution logits, so benchmark_multimodal.py / predict_nifti.py work unchanged.

    resenc_unet    nnU-Net "ResEnc" style: residual encoder, InstanceNorm + LeakyReLU, strided-conv
                   downsampling. InstanceNorm normalises each slice's contrast, which matters when CT
                   and many different MRI sequences share one network.
    convnext_unet  ConvNeXt encoder (7x7 depthwise, LayerNorm, GELU, layer-scale) + conv decoder.
                   Much larger receptive field per parameter than 3x3 stacks.
    unet_mhsa      U-Net with a transformer bottleneck (global self-attention on the 16x16 grid) and
                   scSE-recalibrated skips. Global context for coronal / sagittal MRI where both
                   kidneys + liver/spleen must be told apart.
    mobile_unet    MobileNetV2-style inverted-residual U-Net with SE (~1 M params), deployment-sized.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import init_weights


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """LayerNorm over channels for NCHW tensors."""

    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


def _norm(kind: str, ch: int) -> nn.Module:
    if kind == "in":
        return nn.InstanceNorm2d(ch, affine=True)
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "gn":
        return nn.GroupNorm(min(8, ch), ch)
    if kind == "ln":
        return LayerNorm2d(ch)
    raise ValueError(kind)


def _act(kind: str) -> nn.Module:
    return {"lrelu": nn.LeakyReLU(0.01, inplace=True), "relu": nn.ReLU(inplace=True), "gelu": nn.GELU(),
            "silu": nn.SiLU(inplace=True)}[kind]


class ConvNormAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, norm="in", act="lrelu", groups=1):
        layers = [nn.Conv2d(cin, cout, k, s, (k - 1) // 2, groups=groups, bias=False), _norm(norm, cout)]
        if act:
            layers.append(_act(act))
        super().__init__(*layers)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class SE(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(ch // r, 8)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1), nn.SiLU(inplace=True),
                                nn.Conv2d(mid, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class SCSE(nn.Module):
    """Concurrent spatial & channel squeeze-excitation (Roy et al., 2018)."""

    def __init__(self, ch, r=8):
        super().__init__()
        self.cse = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, max(ch // r, 4), 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(max(ch // r, 4), ch, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class DSHeads(nn.Module):
    """Deep-supervision heads. `feats` are decoder outputs ordered fine -> coarse."""

    def __init__(self, chs: List[int], out_ch: int, enabled: bool, n_aux: int = 3):
        super().__init__()
        self.enabled = enabled
        self.main = nn.Conv2d(chs[0], out_ch, 1)
        self.aux = nn.ModuleList([nn.Conv2d(c, out_ch, 1) for c in chs[1:1 + n_aux]]) if enabled else nn.ModuleList()

    def forward(self, feats):
        main = self.main(feats[0])
        if not (self.enabled and self.training):
            return main
        return [main] + [h(f) for h, f in zip(self.aux, feats[1:])]


class Up(nn.Module):
    """Transposed-conv upsample, concat skip, two conv-norm-act."""

    def __init__(self, cin, cskip, cout, norm="in", act="lrelu", attn=None):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cskip, 2, 2, bias=False)
        self.attn = attn(cskip) if attn else nn.Identity()
        self.fuse = nn.Sequential(ConvNormAct(2 * cskip, cout, norm=norm, act=act),
                                  ConvNormAct(cout, cout, norm=norm, act=act))

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([self.attn(skip), x], 1))


# ---------------------------------------------------------------------------
# 1) Residual-encoder U-Net (nnU-Net ResEnc style)
# ---------------------------------------------------------------------------


class ResBlockIN(nn.Module):
    def __init__(self, cin, cout, stride=1, norm="in", act="lrelu"):
        super().__init__()
        self.c1 = ConvNormAct(cin, cout, 3, stride, norm, act)
        self.c2 = ConvNormAct(cout, cout, 3, 1, norm, act=None)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                                      nn.Conv2d(cin, cout, 1, bias=False), _norm(norm, cout))
        self.act = _act(act)

    def forward(self, x):
        return self.act(self.c2(self.c1(x)) + (x if self.skip is None else self.skip(x)))


class ResEncUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, max_ch=320, blocks=(1, 3, 4, 6, 6), norm="in",
                 deep_supervision=False):
        super().__init__()
        w = [min(base * 2 ** i, max_ch) for i in range(5)]
        self.stem = ConvNormAct(in_ch, w[0], norm=norm)
        enc = []
        for i in range(5):
            cin = w[0] if i == 0 else w[i - 1]
            st = [ResBlockIN(cin, w[i], 1 if i == 0 else 2, norm)] + [ResBlockIN(w[i], w[i], 1, norm)
                                                                         for _ in range(blocks[i] - 1)]
            enc.append(nn.Sequential(*st))
        self.enc = nn.ModuleList(enc)
        self.dec = nn.ModuleList([Up(w[i + 1], w[i], w[i], norm) for i in reversed(range(4))])
        self.heads = DSHeads([w[0], w[1], w[2], w[3]], out_ch, deep_supervision)
        init_weights(self)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for st in self.enc:
            x = st(x)
            skips.append(x)
        x = skips.pop()
        outs = []
        for up in self.dec:
            x = up(x, skips.pop())
            outs.append(x)
        return self.heads(outs[::-1])


# ---------------------------------------------------------------------------
# 2) ConvNeXt U-Net
# ---------------------------------------------------------------------------


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, k=7, drop_path=0.0, ls_init=1e-6):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, 4 * dim, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * dim, dim, 1)
        self.gamma = nn.Parameter(ls_init * torch.ones(dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        y = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + self.dp(y * self.gamma[:, None, None])


class ConvNeXtUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, dims=None, depths=(2, 2, 4, 2), kernel=7, drop_path=0.1,
                 deep_supervision=False):
        super().__init__()
        dims = list(dims or [base * 2, base * 4, base * 8, base * 10])
        w = [base] + dims  # strides 1, 2, 4, 8, 16
        self.stem = nn.Sequential(ConvNormAct(in_ch, base, norm="gn", act="gelu"),
                                  ConvNormAct(base, base, norm="gn", act="gelu"))
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.downs, self.stages = nn.ModuleList(), nn.ModuleList()
        k = 0
        for i in range(4):
            self.downs.append(nn.Sequential(LayerNorm2d(w[i]), nn.Conv2d(w[i], w[i + 1], 2, 2)))
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(w[i + 1], kernel, dpr[k + j]) for j in range(depths[i])]))
            k += depths[i]
        self.dec = nn.ModuleList([Up(w[i + 1], w[i], w[i], norm="gn", act="gelu") for i in reversed(range(4))])
        self.heads = DSHeads([w[0], w[1], w[2], w[3]], out_ch, deep_supervision)
        init_weights(self)
        for m in self.modules():  # ConvNeXt init
            if isinstance(m, ConvNeXtBlock):
                nn.init.trunc_normal_(m.pw1.weight, std=0.02)
                nn.init.trunc_normal_(m.pw2.weight, std=0.02)

    def forward(self, x):
        x = self.stem(x)
        skips = [x]
        for d, s in zip(self.downs, self.stages):
            x = s(d(x))
            skips.append(x)
        x = skips.pop()
        outs = []
        for up in self.dec:
            x = up(x, skips.pop())
            outs.append(x)
        return self.heads(outs[::-1])


# ---------------------------------------------------------------------------
# 3) U-Net + transformer bottleneck + scSE skips
# ---------------------------------------------------------------------------


class TransformerBottleneck(nn.Module):
    def __init__(self, ch, dim=256, depth=4, heads=8, grid=16, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.inp = nn.Conv2d(ch, dim, 1)
        self.pos = nn.Parameter(torch.zeros(1, dim, grid, grid))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, int(dim * mlp_ratio), drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Conv2d(dim, ch, 1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        b, _, h, w = x.shape
        t = self.inp(x)
        pos = self.pos if self.pos.shape[-2:] == (h, w) else F.interpolate(self.pos, (h, w), mode="bilinear",
                                                                             align_corners=False)
        t = (t + pos).flatten(2).transpose(1, 2)
        t = self.tf(t).transpose(1, 2).reshape(b, -1, h, w)
        return F.relu(x + self.out(t))


class UNetMHSA(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, tf_dim=256, tf_depth=4, tf_heads=8, deep_supervision=False):
        super().__init__()
        w = [base * 2 ** i for i in range(5)]
        enc = [nn.Sequential(ConvNormAct(in_ch, w[0], norm="bn", act="relu"), ConvNormAct(w[0], w[0], norm="bn", act="relu"))]
        for i in range(1, 5):
            enc.append(nn.Sequential(nn.MaxPool2d(2), ConvNormAct(w[i - 1], w[i], norm="bn", act="relu"),
                                     ConvNormAct(w[i], w[i], norm="bn", act="relu")))
        self.enc = nn.ModuleList(enc)
        self.bottleneck = TransformerBottleneck(w[4], tf_dim, tf_depth, tf_heads)
        self.dec = nn.ModuleList([Up(w[i + 1], w[i], w[i], norm="bn", act="relu", attn=SCSE) for i in reversed(range(4))])
        self.heads = DSHeads([w[0], w[1], w[2], w[3]], out_ch, deep_supervision)
        init_weights(self)

    def forward(self, x):
        skips = []
        for st in self.enc:
            x = st(x)
            skips.append(x)
        x = self.bottleneck(skips.pop())
        outs = []
        for up in self.dec:
            x = up(x, skips.pop())
            outs.append(x)
        return self.heads(outs[::-1])


# ---------------------------------------------------------------------------
# 4) Mobile U-Net (inverted residuals + SE)
# ---------------------------------------------------------------------------


class InvRes(nn.Module):
    def __init__(self, cin, cout, stride=1, expand=4, se=True):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.body = nn.Sequential(
            ConvNormAct(cin, mid, 1, norm="bn", act="silu"),
            ConvNormAct(mid, mid, 3, stride, norm="bn", act="silu", groups=mid),
            SE(mid) if se else nn.Identity(),
            ConvNormAct(mid, cout, 1, norm="bn", act=None))

    def forward(self, x):
        y = self.body(x)
        return x + y if self.use_res else y


class MobileUp(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.red = ConvNormAct(cin, cskip, 1, norm="bn", act="silu")
        self.fuse = nn.Sequential(InvRes(2 * cskip, cout, 1, 2, se=False), InvRes(cout, cout, 1, 2, se=False))

    def forward(self, x, skip):
        x = F.interpolate(self.red(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([skip, x], 1))


class MobileUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, widths=(16, 24, 48, 96, 160), repeats=(1, 2, 3, 3, 2),
                 deep_supervision=False):
        super().__init__()
        w = list(widths)
        enc = [nn.Sequential(ConvNormAct(in_ch, w[0], norm="bn", act="silu"), InvRes(w[0], w[0], 1, 1))]
        for i in range(1, 5):
            enc.append(nn.Sequential(InvRes(w[i - 1], w[i], 2),
                                     *[InvRes(w[i], w[i], 1) for _ in range(repeats[i] - 1)]))
        self.enc = nn.ModuleList(enc)
        self.dec = nn.ModuleList([MobileUp(w[i + 1], w[i], w[i]) for i in reversed(range(4))])
        self.heads = DSHeads([w[0], w[1], w[2], w[3]], out_ch, deep_supervision)
        init_weights(self)

    def forward(self, x):
        skips = []
        for st in self.enc:
            x = st(x)
            skips.append(x)
        x = skips.pop()
        outs = []
        for up in self.dec:
            x = up(x, skips.pop())
            outs.append(x)
        return self.heads(outs[::-1])


STUDENT_MODELS = {
    "resenc_unet": ResEncUNet,
    "convnext_unet": ConvNeXtUNet,
    "unet_mhsa": UNetMHSA,
    "mobile_unet": MobileUNet,
}

STUDENT_DISPLAY = {
    "resenc_unet": "ResEnc U-Net (nnU-Net style)",
    "convnext_unet": "ConvNeXt U-Net",
    "unet_mhsa": "U-Net + transformer bottleneck",
    "mobile_unet": "Mobile U-Net",
}

STUDENT_FAMILY = {
    "resenc_unet": "CNN (residual, InstanceNorm)",
    "convnext_unet": "CNN (ConvNeXt, large kernel)",
    "unet_mhsa": "CNN + self-attention bottleneck",
    "mobile_unet": "CNN (inverted residual, mobile)",
}

STUDENT_PRESETS = {
    "small": {
        "resenc_unet": dict(base=16, max_ch=160, blocks=(1, 2, 2, 3, 3)),
        "convnext_unet": dict(base=16, depths=(1, 1, 3, 1)),
        "unet_mhsa": dict(base=16, tf_dim=128, tf_depth=2, tf_heads=4),
        "mobile_unet": dict(widths=(16, 24, 32, 64, 96), repeats=(1, 2, 2, 2, 2)),
    },
    "base": {
        "resenc_unet": dict(base=32, max_ch=320, blocks=(1, 2, 3, 4, 4)),
        "convnext_unet": dict(base=32, depths=(2, 2, 4, 2)),
        "unet_mhsa": dict(base=32, tf_dim=256, tf_depth=4, tf_heads=8),
        "mobile_unet": dict(widths=(16, 24, 48, 96, 160), repeats=(1, 2, 3, 3, 2)),
    },
}

# stride-16 bottleneck module name (for feature distillation hooks)
STUDENT_FEATURE_LAYERS = {
    "resenc_unet": "enc.4",
    "convnext_unet": "stages.3",
    "unet_mhsa": "bottleneck",
    "mobile_unet": "enc.4",
}
