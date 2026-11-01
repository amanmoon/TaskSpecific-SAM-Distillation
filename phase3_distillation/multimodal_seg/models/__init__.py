"""Model registry.

`build_model(name, in_ch, img_size, size)` returns a model mapping
[B, in_ch, H, W] -> [B, 1, H, W] kidney logits (2D models) or
[B, 1, D, H, W] -> [B, 1, D, H, W] (unet3d).

`size` picks a width preset: "small" (CPU pilot) or "base" (GPU / full scale).
"""

from __future__ import annotations

from .deeplabv3plus import DeepLabV3Plus
from .segformer import SegFormer
from .transunet import TransUNet
from .unet3d import UNet3D
from .unet_family import AttentionUNet, ResUNet, UNet, UNetPlusPlus
from .students import STUDENT_DISPLAY, STUDENT_FAMILY, STUDENT_MODELS, STUDENT_PRESETS

ARCHITECTURES = ["unet", "attention_unet", "resunet", "unetpp", "deeplabv3plus", "transunet", "segformer", "unet3d"]
# distillation students (multimodal_seg/models/students.py); appended so existing choices are unchanged
STUDENT_ARCHITECTURES = list(STUDENT_MODELS)
ALL_ARCHITECTURES = ARCHITECTURES + STUDENT_ARCHITECTURES
MODEL_2D = [a for a in ALL_ARCHITECTURES if a != "unet3d"]

DISPLAY_NAMES = {
    "unet": "U-Net",
    "attention_unet": "Attention U-Net",
    "resunet": "Residual U-Net",
    "unetpp": "UNet++",
    "deeplabv3plus": "DeepLabV3+",
    "transunet": "TransUNet",
    "segformer": "SegFormer",
    "unet3d": "3D U-Net",
    **STUDENT_DISPLAY,
}

FAMILY = {
    "unet": "CNN", "attention_unet": "CNN + attention gates", "resunet": "CNN (residual)",
    "unetpp": "CNN (nested skips)", "deeplabv3plus": "CNN (atrous / ASPP)",
    "transunet": "CNN + ViT hybrid", "segformer": "Hierarchical transformer", "unet3d": "3D CNN",
    **STUDENT_FAMILY,
}

PRESETS = {
    # CPU pilot (128 px): ~1-3M params each
    "small": {
        "unet": dict(base=16),
        "attention_unet": dict(base=16),
        "resunet": dict(base=16),
        "unetpp": dict(base=16),
        "deeplabv3plus": dict(base=24, aspp_ch=128),
        "transunet": dict(base=16, embed_dim=192, depth=4, heads=6),
        "segformer": dict(dims=(32, 64, 128, 192), depths=(2, 2, 2, 2), heads=(1, 2, 4, 6), decoder_dim=128),
        "unet3d": dict(base=8),
    },
    # GPU / full scale (256 px)
    "base": {
        "unet": dict(base=32),
        "attention_unet": dict(base=32),
        "resunet": dict(base=32),
        "unetpp": dict(base=32),
        "deeplabv3plus": dict(base=64, aspp_ch=256),
        "transunet": dict(base=32, embed_dim=384, depth=8, heads=8),
        "segformer": dict(dims=(32, 64, 160, 256), depths=(2, 2, 2, 2), heads=(1, 2, 5, 8), decoder_dim=256),
        "unet3d": dict(base=16),
    },
}


def build_model(name: str, in_ch: int = 3, img_size: int = 256, size: str = "base", **overrides):
    if name in STUDENT_MODELS:
        kw = dict(STUDENT_PRESETS[size][name])
        kw.update(overrides)
        return STUDENT_MODELS[name](in_ch, 1, **kw)
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{name}'. Choose from {ALL_ARCHITECTURES}")
    kw = dict(PRESETS[size][name])
    kw.update(overrides)
    if name == "unet":
        return UNet(in_ch, 1, **kw)
    if name == "attention_unet":
        return AttentionUNet(in_ch, 1, **kw)
    if name == "resunet":
        return ResUNet(in_ch, 1, **kw)
    if name == "unetpp":
        return UNetPlusPlus(in_ch, 1, **kw)
    if name == "deeplabv3plus":
        return DeepLabV3Plus(in_ch, 1, **kw)
    if name == "transunet":
        return TransUNet(in_ch, 1, img_size=img_size, **kw)
    if name == "segformer":
        return SegFormer(in_ch, 1, **kw)
    if name == "unet3d":
        return UNet3D(1, 1, **kw)
    raise AssertionError


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
