#!/usr/bin/env python3
"""Larger click-prompted kidney segmenter, trained on GROUND TRUTH, aimed at the MRI weak spots.

Same task and interface as distill_point_prompt.py / train_point_prompt_gt.py: one axial slice + one
click per kidney (CT + MRI in one model, axial-acquired cases only) -> mask of the clicked kidneys.
Runs are used with predict_point_prompt.py exactly like the other runs.

Why MRI was weaker (runs_point/unet_2click_kd, test: CT 0.955 / MRI 0.861 Dice)
--------------------------------------------------------------------------------
  * clicked but nothing predicted on kidneys that look unusual (subtraction / odd contrasts,
    enlarged cystic kidneys): ~15 % of the old training clicks had an EMPTY target (background
    clicks, slices without kidney), which taught the model that a click may be a miss
  * MRI contrasts differ a lot between sequences (kidney bright on some, dark on others)
  * kidney-like blobs predicted far from both clicks (gallbladder, cysts)
  * under-segmentation in general (bad MRI slices predict ~half the kidney area)

What this script changes
------------------------
  1. Architecture: U-Net decoder on an ImageNet-pretrained torchvision encoder (default ConvNeXt-Tiny,
     ~32 M params; convnext_small / convnext_base / resnet50 / resnet34 also available). The image
     goes to the encoder as 3 ImageNet-normalised channels; the click heat-map is a 4th input
     channel of the first conv (zero-initialised, so the pretrained filters start intact), feeds a
     full-resolution conv stem, and is re-injected (max-pooled) at every decoder level, so the click
     cannot get lost on the way through the network.
  2. Clicks are trusted: by default every training click is on a kidney (--neg-click-p 0,
     --pos-frac 1). Clicking only one of two kidneys (--one-click-p) still teaches "segment only
     what was clicked".
  3. MRI contrast augmentation: random non-monotonic intensity curves (kidney can turn bright / dark,
     background stays dark), smooth bias fields, low-resolution simulation, on top of the usual
     rotation / scale / flip / gamma / contrast / noise.
  4. MRI gets a larger share of the batches (--mri-frac 0.6).
  5. Loss: BCE + per-slice soft Dice (every slice counts equally, like the reported Dice).
  6. EMA of the weights (validation, checkpoints and test use the EMA model).
  7. Inference: flip test-time augmentation and "keep only blobs at the clicks" post-processing.
     The test reports raw / +TTA / +TTA+keep-clicked so each step is visible; predict_point_prompt.py
     uses TTA + keep-clicked by default for these runs (--no-tta, --no-keep-clicked-components).

Run (from phase3_distillation/)
---
    python train_point_prompt_large.py --cache-dir ../data/multimodal_cache_256 \
        --out-dir runs_point/convnext_t_2click_gt --iters 40000 --batch-size 32

    # bigger encoder
    python train_point_prompt_large.py ... --encoder convnext_small --out-dir runs_point/convnext_s_2click_gt

    # re-run only the test of a finished run
    python train_point_prompt_large.py --cache-dir ../data/multimodal_cache_256 \
        --out-dir runs_point/convnext_t_2click_gt --eval-only

    # use it (same as any click run)
    python predict_point_prompt.py --run runs_point/convnext_t_2click_gt --modality MRI --input scan.nii.gz \
        --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png

The first run downloads the ImageNet weights once (torchvision, ~110 MB for ConvNeXt-Tiny); use
--no-pretrained when offline. Test results are written to test_metrics.json; its top-level numbers
are the default inference setting (TTA + keep-clicked) and "variants" holds all three.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, WeightedRandomSampler

from distill_point_prompt import (AXIAL_AXIS, IN_CH, MAX_CLICKS, augment_clicks, evaluate, fmt, lr_lambda,
                                  main_logit, make_input)
from distillation.trainer import EMA
from multimodal_seg.data import MODALITY_ID, load_cache_meta, load_index, seed_worker, select
from multimodal_seg.inference import autocast_ctx
from train_point_prompt_gt import ClickGTDataset

MODEL_MODULE = "train_point_prompt_large"  # predict_point_prompt.py imports build_click_model from here
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# encoder -> (torchvision name, channels of the stride 4 / 8 / 16 / 32 features)
ENCODERS = {
    "convnext_tiny": ("convnext_tiny", (96, 192, 384, 768)),
    "convnext_small": ("convnext_small", (96, 192, 384, 768)),
    "convnext_base": ("convnext_base", (128, 256, 512, 1024)),
    "resnet34": ("resnet34", (64, 128, 256, 512)),
    "resnet50": ("resnet50", (256, 512, 1024, 2048)),
}
DECODER_CH = (256, 128, 96, 64, 32)  # stride 16, 8, 4, 2, 1


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class _Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(_conv_bn(cin, cout), _conv_bn(cout, cout))


def _expand_first_conv(conv: nn.Conv2d, extra: int = 1) -> nn.Conv2d:
    """3-channel pretrained conv -> (3 + extra) channels; the extra (click) weights start at zero."""
    new = nn.Conv2d(conv.in_channels + extra, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :conv.in_channels] = conv.weight
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class ClickUNet(nn.Module):
    """U-Net with a pretrained torchvision encoder for (image, click heat-map) input.

    forward(x): x (B, 2, S, S) = [image in [0, 1], click heat-map] (distill_point_prompt.make_input)
    -> (B, 1, S, S) logits. S must be a multiple of 32."""

    def __init__(self, encoder: str = "convnext_tiny", pretrained: bool = True):
        super().__init__()
        from torchvision.models import get_model

        tv_name, chans = ENCODERS[encoder]
        net = get_model(tv_name, weights="DEFAULT" if pretrained else None)
        self.kind = "convnext" if encoder.startswith("convnext") else "resnet"
        if self.kind == "convnext":
            net.features[0][0] = _expand_first_conv(net.features[0][0])
            self.stages = nn.ModuleList([nn.Sequential(net.features[0], net.features[1]),  # stride 4
                                         nn.Sequential(net.features[2], net.features[3]),  # 8
                                         nn.Sequential(net.features[4], net.features[5]),  # 16
                                         nn.Sequential(net.features[6], net.features[7])])  # 32
        else:
            net.conv1 = _expand_first_conv(net.conv1)
            self.stages = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                                         net.layer2, net.layer3, net.layer4])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        # full- and half-resolution stem for fine boundaries (the encoder starts at stride 4)
        self.hr1 = _Block(2, 32)
        self.hr2 = nn.Sequential(_conv_bn(32, 64, stride=2), _conv_bn(64, 64))
        skips = (chans[2], chans[1], chans[0], 64, 32)
        dec, cin = [], chans[3]
        for skip, cout in zip(skips, DECODER_CH):
            dec.append(_Block(cin + skip + 1, cout))  # + 1: click heat-map at this scale
            cin = cout
        self.decoder = nn.ModuleList(dec)
        self.head = nn.Conv2d(DECODER_CH[-1], 1, 1)

    def encoder_parameters(self):
        return self.stages.parameters()

    def forward(self, x):
        img, heat = x[:, :1], x[:, 1:2]
        rgb = (img.expand(-1, 3, -1, -1) - self.mean) / self.std
        f = torch.cat([rgb, heat], 1)
        feats = []
        for st in self.stages:
            f = st(f)
            feats.append(f)
        h1 = self.hr1(x)
        h2 = self.hr2(h1)
        d = feats[3]
        for blk, skip in zip(self.decoder, (feats[2], feats[1], feats[0], h2, h1)):
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hs = heat if heat.shape[-2:] == skip.shape[-2:] else F.adaptive_max_pool2d(heat, skip.shape[-2:])
            d = blk(torch.cat([d, skip, hs.to(d.dtype)], 1))
        return self.head(d)


def build_click_model(cfg: dict, pretrained: bool = False) -> nn.Module:
    """Used by predict_point_prompt.py (cfg = the run's config.json)."""
    return ClickUNet(cfg["encoder"], pretrained=pretrained)


# ---------------------------------------------------------------------------
# Inference helpers: flip TTA and keep-clicked-components (also used by predict_point_prompt.py)
# ---------------------------------------------------------------------------


class FlipTTA(nn.Module):
    """Average of the logits for the input and its two flips (image and clicks flipped together)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = main_logit(self.model(x))
        for dims in ([-1], [-2]):
            out = out + torch.flip(main_logit(self.model(torch.flip(x, dims))), dims)
        return out / 3


class KeepClickedComponents(nn.Module):
    """Drops every predicted blob that is not under a click (or within `max_dist` px of one).
    The clicks are read back from the heat-map channel of the input."""

    def __init__(self, model, max_dist: float = 10.0):
        super().__init__()
        self.model, self.max_dist = model, max_dist

    def forward(self, x):
        logit = main_logit(self.model(x))
        pred = (logit[:, 0] >= 0).cpu().numpy()
        heat = (x[:, 1] > 0.97).cpu().numpy()  # only the peak of each click's Gaussian (sigma >= 4 px)
        drop = np.zeros_like(pred)
        eight = np.ones((3, 3), bool)
        for b in range(len(pred)):
            lab, n = ndimage.label(pred[b], structure=eight)
            if n == 0:
                continue
            spots, ns = ndimage.label(heat[b])
            if ns == 0:
                continue
            dist, (ri, ci) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
            keep = set()
            for r, c in ndimage.center_of_mass(heat[b], spots, range(1, ns + 1)):
                r, c = int(round(r)), int(round(c))
                if dist[r, c] <= self.max_dist:
                    keep.add(int(lab[ri[r, c], ci[r, c]]))
            drop[b] = (lab > 0) & ~np.isin(lab, list(keep))
        drop_t = torch.from_numpy(drop).to(logit.device)[:, None]
        return torch.where(drop_t, torch.full_like(logit, -20.0), logit)


def inference_model(model, tta: bool, keep_clicked: bool):
    m = FlipTTA(model) if tta else model
    return (KeepClickedComponents(m) if keep_clicked else m).eval()


# ---------------------------------------------------------------------------
# MRI-oriented intensity augmentation (on top of augment_clicks)
# ---------------------------------------------------------------------------


@torch.no_grad()
def augment_contrast(img, is_mri, p_curve=0.5, p_bias=0.3, p_lowres=0.25, ct_scale=0.2, n_points=6):
    """img (B, 1, S, S) in [0, 1]; is_mri (B,) bool. CT uses ct_scale x the probabilities.
      curve  : random piecewise-linear intensity map through n_points control points, the first one
               near 0 (background stays dark), the others anywhere in [0, 1] (non-monotonic ->
               the kidney can become brighter or darker than its surroundings, like another sequence)
      bias   : smooth multiplicative field (coil inhomogeneity), x exp(+-0.3)
      lowres : down- then up-sampling by 1-2x (thick / blurry slices)"""
    b, _, h, w = img.shape
    dev = img.device
    scale = torch.where(is_mri, 1.0, ct_scale).to(dev)

    def coin(p):
        return (torch.rand(b, device=dev) < p * scale).view(b, 1, 1, 1)

    x = img.clamp(0, 1)
    # random intensity curve
    ys = torch.rand(b, n_points, device=dev)
    ys[:, 0] = torch.rand(b, device=dev) * 0.1
    pos = x * (n_points - 1)
    i0 = pos.floor().clamp(0, n_points - 2).long()
    frac = pos - i0
    yb = ys.view(b, 1, 1, 1, n_points).expand(b, 1, h, w, n_points)
    y0 = yb.gather(-1, i0.unsqueeze(-1)).squeeze(-1)
    y1 = yb.gather(-1, (i0 + 1).unsqueeze(-1)).squeeze(-1)
    x = torch.where(coin(p_curve), y0 + (y1 - y0) * frac, x)
    # bias field
    field = F.interpolate(torch.randn(b, 1, 4, 4, device=dev), size=(h, w), mode="bicubic", align_corners=False)
    field = field / field.flatten(1).abs().amax(1).clamp_min(1e-6).view(b, 1, 1, 1)
    x = torch.where(coin(p_bias), (x * torch.exp(0.3 * field)).clamp(0, 1), x)
    # low resolution
    f = float(np.random.uniform(1.0, 2.0))
    small = F.interpolate(x, scale_factor=1 / f, mode="bilinear", align_corners=False, antialias=True)
    lowres = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    x = torch.where(coin(p_lowres), lowres, x)
    return x.clamp(0, 1)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def bce_dice_per_slice(logit, y, smooth: float = 1.0):
    """BCE + soft Dice computed per slice and averaged (each slice counts equally)."""
    p = torch.sigmoid(logit)
    inter = (p * y).flatten(1).sum(1)
    den = (p + y).flatten(1).sum(1)
    dice = 1 - (2 * inter + smooth) / (den + smooth)
    return F.binary_cross_entropy_with_logits(logit, y) + dice.mean()


# ---------------------------------------------------------------------------
# Test: raw / +TTA / +TTA+keep-clicked
# ---------------------------------------------------------------------------


def run_test(model, out: Path, cfg: dict, test_cases, device, amp, args):
    best = out / "best.pt"
    if not best.exists():
        print(f"no {best}; skipping the test evaluation")
        return None
    st = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"])
    model.to(device).eval()
    variants = {"raw": (False, False), "tta": (True, False), "tta_keep_clicked": (True, True)}
    res: Dict[str, dict] = {}
    rows_default: list = []
    default = "tta_keep_clicked"
    t0 = time.time()
    for name, (tta, keep) in variants.items():
        rows = rows_default if name == default else None
        res[name] = evaluate(inference_model(model, tta, keep), test_cases, cfg, device, amp, slice_stride=1,
                             random_clicks=args.test_random_clicks, single=True, seed=args.seed, rows=rows,
                             score_modalities=args.modalities, batch=32)
        print(f"  [test {name:16s}] " + " | ".join(
            f"{m} both {fmt(res[name], m)} random {fmt(res[name], m + '_random')} one {fmt(res[name], m + '_single')}"
            for m in args.modalities))
    v = dict(res[default], inference=default, variants=res, checkpoint_step=int(st.get("step", -1)),
             n_test_cases={m: len(select(test_cases, None, [m])) for m in args.modalities}, plane="axial",
             grid=f"{cfg['img_size']} px cache grid", seconds=round(time.time() - t0, 1))
    (out / "test_metrics.json").write_text(json.dumps(v, indent=1))
    if rows_default:
        with (out / "test_per_slice.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows_default[0]))
            wr.writeheader()
            wr.writerows(rows_default)
    print(f"\n[test] axial kidney slices, Dice on the cache grid ({default})")
    for m in args.modalities:
        if m in v:
            print(f"  {m:3s}: centre click per kidney {v[m]:.4f} | random clicks {fmt(v, m + '_random')} | "
                  f"one kidney clicked {fmt(v, m + '_single')} | per-case mean {v[m + '_case_mean']:.4f} | "
                  f"{v[m + '_n_slices']} slices")
    print(f"  wrote {out / 'test_metrics.json'}")
    return v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="multimodal cache (prepare_multimodal_data.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-only", action="store_true", help="only evaluate <out-dir>/best.pt on the test split")
    g = ap.add_argument_group("model")
    g.add_argument("--encoder", default="convnext_tiny", choices=list(ENCODERS))
    g.add_argument("--no-pretrained", action="store_true", help="random encoder init (no ImageNet download)")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("clicks (one per kidney)")
    g.add_argument("--click-sigma", type=float, default=5.0, help="Gaussian click encoding, pixels on the S grid")
    g.add_argument("--side-gap", type=int, default=8,
                   help="kidney pieces whose row (left-right) extents are closer than this (px) are one kidney")
    g.add_argument("--min-area", type=int, default=16, help="smallest kidney cross-section (px on the S grid) to click")
    g.add_argument("--one-click-p", type=float, default=0.2,
                   help="probability that a two-kidney slice gets a click on only one kidney (target = that kidney)")
    g.add_argument("--neg-click-p", type=float, default=0.0,
                   help="probability that a kidney's click misses (empty target for it); 0 = always trust the click")
    g.add_argument("--pos-frac", type=float, default=1.0,
                   help="share of sampled slices with kidney; < 1 adds slices without kidney (background clicks)")
    g.add_argument("--uniform-click-p", type=float, default=0.6,
                   help="share of uniform clicks; the rest are centre-biased")
    g.add_argument("--click-margin", type=float, default=1.0, help="training clicks stay this far (px) inside the kidney")
    g.add_argument("--neg-margin", type=float, default=8.0, help="background clicks are this far (px) from any kidney")
    g = ap.add_argument_group("data / augmentation")
    g.add_argument("--mri-frac", type=float, default=0.6, help="share of MRI slices in the batches (0.5 = balanced)")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--curve-p", type=float, default=0.5, help="random intensity curve probability (MRI)")
    g.add_argument("--bias-p", type=float, default=0.3, help="bias field probability (MRI)")
    g.add_argument("--lowres-p", type=float, default=0.25, help="low-resolution simulation probability (MRI)")
    g.add_argument("--ct-aug-scale", type=float, default=0.2, help="CT uses this fraction of the MRI probabilities")
    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=5e-4, help="decoder learning rate")
    g.add_argument("--encoder-lr-mult", type=float, default=0.2, help="encoder lr = lr x this (pretrained weights)")
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--ema", type=float, default=0.999, help="EMA decay (0 = off)")
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--val-stride", type=int, default=2, help="validate on every n-th kidney slice")
    g.add_argument("--test-random-clicks", type=int, default=3, help="sets of random clicks per slice in the test")
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--threads", type=int, default=None)
    g.add_argument("--device", default="auto")
    g.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data: axial cases only (same selection as the other click scripts) ------------------
    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    if img_size % 32:
        raise SystemExit(f"cache size {img_size} is not a multiple of 32")
    all_cases = select(load_index(cache_dir), None, args.modalities)
    cases = [c for c in all_cases if c.axis == AXIAL_AXIS]
    train_cases, val_cases, test_cases = (select(cases, s, None) for s in ("train", "val", "test"))
    print(f"axial cases: {len(cases)} of {len(all_cases)} (skipped {len(all_cases) - len(cases)} coronal / "
          f"sagittal-acquired volumes)")
    for m in args.modalities:
        print(f"  {m:3s}: train {len(select(train_cases, None, [m]))} | val {len(select(val_cases, None, [m]))} "
              f"| test {len(select(test_cases, None, [m]))}")

    out = Path(args.out_dir)
    cfg_path = out / "config.json"
    if args.eval_only:
        if not cfg_path.exists():
            raise SystemExit(f"--eval-only: {cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        run_test(build_click_model(cfg).to(device), out, cfg, test_cases, device, amp, args)
        return

    # ---- model -----------------------------------------------------------------------------
    try:
        model = ClickUNet(args.encoder, pretrained=not args.no_pretrained).to(device)
    except Exception as e:  # typically: no internet for the ImageNet weights
        raise SystemExit(f"could not build {args.encoder} with ImageNet weights ({e}); "
                         f"retry with internet access or pass --no-pretrained")
    n_params = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder_parameters())
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), arch=f"click_unet_{args.encoder}", model_module=MODEL_MODULE, encoder=args.encoder,
               in_ch=IN_CH, context=0, img_size=img_size, model_size=None, model_kwargs={}, device=str(device),
               amp=amp, prompt="point", max_clicks=MAX_CLICKS, plane="axial", slice_axis=AXIAL_AXIS,
               params=n_params, pretrained=not args.no_pretrained,
               inference=dict(tta=True, keep_clicked=True),
               input_channels=["image", f"max of one Gaussian per click (sigma {args.click_sigma} px)"],
               click_order="(row, col) on the S x S slice = (canonical x, canonical y) after centre-pad + resize",
               preprocessing=dict(ct_window=meta.get("ct_window"), mri_percentiles=meta.get("mri_percentiles"),
                                  note="multimodal_seg.data.normalize -> square_resize -> uint8, as the cache"),
               display_name=f"Click U-Net ({args.encoder}{', ImageNet' if not args.no_pretrained else ''})",
               family="CNN encoder-decoder, click prompts, trained on ground truth",
               teacher=None, training="ground truth only (BCE + per-slice Dice), EMA",
               n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
               n_val_cases={m: len(select(val_cases, None, [m])) for m in args.modalities})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    print(f"Click U-Net, {args.encoder} encoder ({'ImageNet' if not args.no_pretrained else 'random init'}): "
          f"{n_params / 1e6:.1f}M params ({n_enc / 1e6:.1f}M encoder) | device {device} | amp {amp}")

    ds = ClickGTDataset(train_cases, args.side_gap, args.min_area, args.one_click_p, args.neg_click_p,
                        args.uniform_click_p, args.click_margin, args.neg_margin)
    w = ds.sampling_weights(args.pos_frac, True).double()
    mods = np.asarray(ds.modality)
    if "MRI" in args.modalities and "CT" in args.modalities:
        w[torch.from_numpy(mods == "MRI")] *= args.mri_frac / 0.5
        w[torch.from_numpy(mods == "CT")] *= (1 - args.mri_frac) / 0.5
    print(f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney) | MRI share of batches {args.mri_frac:.2f}")

    enc_ids = {id(p) for p in model.encoder_parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) in enc_ids], "lr": args.lr * args.encoder_lr_mult},
              {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": args.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.iters, warm))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    ema = EMA(model, args.ema) if args.ema > 0 else None

    start_step, best, best_step, t_prev = 0, -1.0, 0, 0.0
    hist_path, last_path = out / "history.csv", out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        if ema is not None and st.get("ema") is not None:
            ema.model.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_step, best, best_step = int(st["step"]), float(st["best"]), int(st["best_step"])
        t_prev = float(st.get("train_seconds", 0.0))
        print(f"Resumed from step {start_step} (best {best:.4f} @ {best_step})")
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["step", "train_loss", "mri_share", "lr", "val_ct_dice", "val_mri_dice",
                                     "val_score", "elapsed_min"])

    n_samples = max(args.iters - start_step, 0) * args.batch_size
    sampler = WeightedRandomSampler(w, max(n_samples, 1), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed + start_step))
    loader = DataLoader(ds, args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True,
                        worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0 and n_samples > 0)

    acc_loss = acc_mri = 0.0
    n_acc = 0
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    for img, y, pts, valid, on_kid, mod in (loader if n_samples > 0 else []):
        ts = time.time()
        img, y = img.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pts, valid, on_kid = (v.to(device).float() for v in (pts, valid, on_kid))
        is_mri = mod.to(device) == MODALITY_ID["MRI"]
        if not args.no_aug:  # augment_clicks also warps a teacher map; the GT is passed in its place
            img, y, _, pts = augment_clicks(img, y, y, pts, valid, on_kid)
            img = augment_contrast(img, is_mri, args.curve_p, args.bias_p, args.lowres_p, args.ct_aug_scale)
        x = make_input(img, pts, valid, args.click_sigma)
        with autocast_ctx(device, amp):
            logit = main_logit(model(x))
        loss = bce_dice_per_slice(logit, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if ema is not None:
            ema.update(model, step)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - ts
        step += 1
        acc_loss += float(loss.detach())
        acc_mri += float(is_mri.float().mean())
        n_acc += 1

        if step % 50 == 0:
            n = max(n_acc, 1)
            print(f"step {step}/{args.iters} loss {acc_loss / n:.4f} (BCE + Dice) | MRI {acc_mri / n:.2f} | "
                  f"lr {sched.get_last_lr()[-1]:.2e} {t_train / max(step - start_step, 1):.2f}s/it", flush=True)
        if step % args.val_every == 0 or step == args.iters:
            net = ema.model if ema is not None else model
            v = evaluate(net, val_cases, cfg, device, amp, slice_stride=args.val_stride,
                         score_modalities=args.modalities, batch=32)
            n = max(n_acc, 1)
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, round(acc_loss / n, 5), round(acc_mri / n, 3), sched.get_last_lr()[-1],
                                         round(v.get("CT", float("nan")), 5), round(v.get("MRI", float("nan")), 5),
                                         round(v["score"], 5), round(elapsed, 2)])
            print(f"  [val] step {step}: Dice with a centre click per kidney CT {fmt(v, 'CT')} | MRI {fmt(v, 'MRI')} | "
                  f"score {v['score']:.4f} | {elapsed:.1f} min", flush=True)
            acc_loss = acc_mri = 0.0
            n_acc = 0
            if v["score"] > best:
                best, best_step = v["score"], step
                torch.save({"model": net.state_dict(), "step": step, "val": v}, out / "best.pt")
                print(f"  new best {best:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "ema": ema.model.state_dict() if ema is not None else None,
                        "step": step, "val": v, "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "best": best, "best_step": best_step,
                        "train_seconds": t_train}, last_path)
            model.train()
        if step >= args.iters:
            break

    summary = dict(arch=cfg["arch"], encoder=args.encoder, pretrained=not args.no_pretrained,
                   prompt="one click per kidney", plane="axial", training="ground truth only", params=n_params,
                   best_val_score=best, best_step=best_step, iters=args.iters, train_minutes=round(t_train / 60, 2),
                   wall_minutes=round((time.time() - t0) / 60, 2), sec_per_iter=round(t_train / max(step, 1), 4),
                   modalities=args.modalities)
    test = run_test(model, out, cfg, test_cases, device, amp, args)
    if test is not None:
        summary["test"] = {name: {m: {"centre_clicks_dice": r.get(m), "random_clicks_dice": r.get(f"{m}_random"),
                                      "one_kidney_clicked_dice": r.get(f"{m}_single")}
                                  for m in args.modalities if m in r}
                           for name, r in test["variants"].items()}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
