"""Shared building blocks for the 2D / 3D segmentation architectures."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm2d(ch: int, kind: str = "bn") -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "in":
        return nn.InstanceNorm2d(ch, affine=True)
    if kind == "gn":
        return nn.GroupNorm(min(8, ch), ch)
    raise ValueError(kind)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, d=1, groups=1, act=True):
        pad = d * (k - 1) // 2
        layers = [nn.Conv2d(cin, cout, k, s, pad, dilation=d, groups=groups, bias=False), nn.BatchNorm2d(cout)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class DoubleConv(nn.Sequential):
    """(conv3x3 -> BN -> ReLU) x 2, the classic U-Net block."""

    def __init__(self, cin, cout, mid=None):
        mid = mid or cout
        super().__init__(ConvBNAct(cin, mid), ConvBNAct(mid, cout))


class ResBlock(nn.Module):
    """Basic residual block (ResNet-18 style) with optional stride / dilation."""

    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = ConvBNAct(cout, cout, 3, 1, dilation, act=False)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        idt = x if self.skip is None else self.skip(x)
        return self.act(self.conv2(self.conv1(x)) + idt)


class UpConcat(nn.Module):
    """Upsample the deeper feature, concatenate with the skip, then fuse."""

    def __init__(self, cin_deep, cin_skip, cout, block=DoubleConv, transpose=True):
        super().__init__()
        if transpose:
            self.up = nn.ConvTranspose2d(cin_deep, cin_deep // 2, 2, 2)
            cin_deep = cin_deep // 2
        else:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.fuse = block(cin_deep + cin_skip, cout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([skip, x], dim=1))


def init_weights(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm, nn.InstanceNorm2d, nn.LayerNorm)):
            if getattr(m, "weight", None) is not None:
                nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
