#!/usr/bin/env python3
"""Click U-Net v3: ONE click-prompted model for CT and MRI, built to push MRI further.

Starts from train_point_prompt_v2.py (coverage targets, 2.5D input, native 3D Dice model selection)
and adds, each behind a flag so that experiments can be compared one change at a time:

  per-modality grids    --ct-cache ../data/multimodal_cache_512_ct --mri-cache ../data/multimodal_cache_256
                        CT is read at its native 512 px (the change that took CT from 0.963 to 0.973),
                        MRI from its own cache; training uses --crop 256 windows of every slice, so one
                        batch mixes both and a step costs the same as a 256 px run. Val / test run on
                        whole slices of each modality's own grid.
  correction clicks     --prompt corrective: positive AND negative clicks. Training simulates the user
                        (RITM-style): after the first click per kidney the model is run, a click is put
                        in the middle of its biggest mistake (positive in missed kidney, negative in a
                        false kidney) and this repeats up to --max-corrections times. Fixes what one click
                        cannot: enlarged kidneys drawn too small, the renal sinus that some labels exclude,
                        leaks. Without correction clicks the model behaves like a one-click model.
  encoders              --encoder convnext_tiny | convnext_small | convnext_base | swin_t | swin_s |
                        swin_v2_t | resnet34 | resnet50 (ImageNet weights from torchvision)
  losses                --loss bce_dice | focal_dice | bce_dice_boundary | bce_lovasz
                        (+ --deep-supervision: extra heads at strides 16, 8, 4)
  inputs                --context k (2k + 1 adjacent slices), --train-planes axial coronal sagittal
                        (also learn from the 179 MRI volumes acquired coronally / sagittally)

Pixel settings (--click-sigma, --side-gap, --min-area, --min-click-area, --click-margin) are given
for a 256 px grid and scaled to each modality's grid, so clicks keep their physical size.

Evaluation = the benchmark protocol (benchmark_click_models.py): one oracle click per kidney piece
at its centre on every kidney slice, Dice per volume at native resolution. Corrective runs are also
scored after k = 1, 2, 3 oracle correction clicks per slice (the click goes to the centre of the
biggest error on that slice, as in training; only where an error at least 3 x 3 px of a 256 px grid
is left), and the number of clicks per volume is reported.

    cd phase3_distillation
    # one CT + MRI model, CT at 512 px, MRI at 256 px, one click per kidney
    python train_point_prompt_v3.py --ct-cache ../data/multimodal_cache_512_ct \
        --mri-cache ../data/multimodal_cache_256 --out-dir runs_point/v3_base
    # + positive / negative correction clicks
    python train_point_prompt_v3.py ... --prompt corrective --out-dir runs_point/v3_corr
    # quick start from an earlier click run (any of v1 / v2 / v3; new input channels start at zero)
    python train_point_prompt_v3.py ... --init-from runs_point/convnext_t_v2 --iters 10000
    # re-test a finished run
    python train_point_prompt_v3.py --ct-cache ... --mri-cache ... --out-dir runs_point/v3_corr --eval-only

See ../run_point_v3_experiments.sh for the experiment queue and summarize_click_runs.py for the table.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from distill_point_prompt import AXIAL_AXIS, MAX_CLICKS, lr_lambda, main_logit
from distillation.trainer import EMA
from multimodal_seg.data import MODALITY_ID, load_cache_meta, load_index, seed_worker, select, stack_context
from multimodal_seg.inference import autocast_ctx
from train_point_prompt_large import DECODER_CH, ENCODERS, IMAGENET_MEAN, IMAGENET_STD, _Block, _conv_bn, \
    _expand_first_conv
from train_point_prompt_v2 import (PLANE_AXIS, ClickV2Dataset, FlipTTA, NativeGT, SoftTargets, augment_contrast,
                                   augment_v2, load_gts, native_overlap, oracle_items, seg_loss, zsmooth_stack)

MODEL_MODULE = "train_point_prompt_v3"  # predict_point_prompt.py / benchmark / demo import build_click_model from here
ENCODERS_V3 = dict(ENCODERS, swin_t=("swin_t", (96, 192, 384, 768)), swin_s=("swin_s", (96, 192, 384, 768)),
                   swin_v2_t=("swin_v2_t", (96, 192, 384, 768)))
PIXEL_ARGS = {"click_sigma": (5.0, 1), "click_margin": (1.0, 1), "side_gap": (8, 1), "min_area": (4, 2),
              "min_click_area": (4, 2)}   # name -> (default on a 256 px grid, power of the grid scale)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ClickUNetV3(nn.Module):
    """ClickUNetV2 with n_prompt click channels (1: positive clicks; 2: positive + negative) and a
    choice of encoders, optionally with deep-supervision heads.

    forward(x): x (B, n_img + n_prompt, S, S) = [2 * context + 1 slices in [0, 1] (centre slice in the
    middle), positive-click map, (negative-click map)] -> (B, 1, S, S) logits of the centre slice.
    An input without the negative map (n_img + 1 channels, as benchmark_click_models.py, predict and
    the demo build for one-click models) gets an empty one. The prompt maps go into the encoder's
    first conv, the full-resolution branch and every decoder level."""

    def __init__(self, encoder: str = "convnext_tiny", context: int = 1, n_prompt: int = 2, pretrained: bool = True,
                 deep_supervision: bool = False):
        super().__init__()
        from torchvision.models import get_model

        tv_name, chans = ENCODERS_V3[encoder]
        net = get_model(tv_name, weights="DEFAULT" if pretrained else None)
        self.encoder_name, self.n_img, self.n_prompt = encoder, 2 * int(context) + 1, int(n_prompt)
        extra = max(self.n_img - 3, 0) + self.n_prompt
        if encoder.startswith(("convnext", "swin")):
            self.kind = "swin" if encoder.startswith("swin") else "convnext"
            net.features[0][0] = _expand_first_conv(net.features[0][0], extra)
            self.stages = nn.ModuleList([nn.Sequential(net.features[0], net.features[1]),
                                         nn.Sequential(net.features[2], net.features[3]),
                                         nn.Sequential(net.features[4], net.features[5]),
                                         nn.Sequential(net.features[6], net.features[7])])
        else:
            self.kind = "resnet"
            net.conv1 = _expand_first_conv(net.conv1, extra)
            self.stages = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                                         net.layer2, net.layer3, net.layer4])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.hr1 = _Block(self.n_img + self.n_prompt, 32)
        self.hr2 = nn.Sequential(_conv_bn(32, 64, stride=2), _conv_bn(64, 64))
        skips = (chans[2], chans[1], chans[0], 64, 32)
        dec, cin = [], chans[3]
        for skip, cout in zip(skips, DECODER_CH):
            dec.append(_Block(cin + skip + self.n_prompt, cout))
            cin = cout
        self.decoder = nn.ModuleList(dec)
        self.head = nn.Conv2d(DECODER_CH[-1], 1, 1)
        self.aux = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in DECODER_CH[:3]]) if deep_supervision else None

    def encoder_parameters(self):
        return self.stages.parameters()

    def forward(self, x):
        if x.shape[1] == self.n_img + self.n_prompt - 1 and self.n_prompt == 2:
            x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)   # no negative clicks given
        img, prm = x[:, :self.n_img], x[:, self.n_img:]
        c = self.n_img // 2
        if self.n_img == 1:
            rgb, rest = img.expand(-1, 3, -1, -1), img[:, :0]
        else:
            rgb, rest = img[:, c - 1:c + 2], torch.cat([img[:, :c - 1], img[:, c + 2:]], 1)
        f = torch.cat([(rgb - self.mean) / self.std, rest, prm], 1)
        feats = []
        for st in self.stages:
            f = st(f)
            feats.append(f.permute(0, 3, 1, 2) if self.kind == "swin" else f)   # swin works channels-last
        h1 = self.hr1(x)
        h2 = self.hr2(h1)
        d = feats[3]
        aux = []
        for i, (blk, skip) in enumerate(zip(self.decoder, (feats[2], feats[1], feats[0], h2, h1))):
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            ps = prm if prm.shape[-2:] == skip.shape[-2:] else F.adaptive_max_pool2d(prm, skip.shape[-2:])
            d = blk(torch.cat([d, skip.contiguous(), ps.to(d.dtype)], 1))
            if self.aux is not None and self.training and i < len(self.aux):
                aux.append(self.aux[i](d))
        out = self.head(d)
        return [out] + aux if aux else out


class EnsembleV3(nn.Module):
    """Mean logit of several click models (v2 / v3) that share the grids. Each member gets its own
    number of slices (centred on the clicked slice) and prompt maps from the widest input."""

    def __init__(self, members: Sequence[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.n_img = max(int(m.n_img) for m in members)
        self.n_prompt = max(int(getattr(m, "n_prompt", 1)) for m in members)

    def forward(self, x):
        if x.shape[1] == self.n_img + self.n_prompt - 1 and self.n_prompt == 2:
            x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
        c = self.n_img // 2
        outs = []
        for m in self.members:
            k = int(m.n_img) // 2
            xi = torch.cat([x[:, c - k:c + k + 1], x[:, self.n_img:self.n_img + int(getattr(m, "n_prompt", 1))]], 1)
            outs.append(main_logit(m(xi)))
        return torch.stack(outs).mean(0)


def build_click_model(cfg: dict, pretrained: bool = False) -> nn.Module:
    """Used by predict_point_prompt.py, benchmark_click_models.py and demo.py (cfg = config.json)."""
    if cfg.get("ensemble"):
        import importlib

        return EnsembleV3([importlib.import_module(m["model_module"]).build_click_model(m) for m in cfg["ensemble"]])
    return ClickUNetV3(cfg["encoder"], int(cfg.get("context", 0)), int(cfg.get("n_prompt", 1)), pretrained=pretrained,
                       deep_supervision=bool(cfg.get("deep_supervision")))


def init_from_run(model: ClickUNetV3, run_dir: Path) -> str:
    """Start from best.pt of an earlier click run (train_point_prompt_large / v2 / v3) with the same
    encoder. Layers whose input channels changed (first conv, full-resolution stem, decoder blocks)
    keep the old filters on the matching channels (RGB slices, positive clicks, decoder features);
    new channels (more slices, negative clicks) start at zero, so the start model behaves like the
    old one."""
    run_dir = Path(run_dir)
    old_cfg = json.loads((run_dir / "config.json").read_text())
    if old_cfg.get("encoder") and old_cfg["encoder"] != model.encoder_name:
        raise SystemExit(f"--init-from {run_dir}: encoder {old_cfg['encoder']} != {model.encoder_name}")
    old_n = 2 * int(old_cfg.get("context", 0) or 0) + 1
    old_p = int(old_cfg.get("n_prompt", 1) or 1)
    old = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["model"]
    new = model.state_dict()
    first = "stages.0.0.0.weight" if model.kind in ("convnext", "swin") else "stages.0.0.weight"
    n_img, n_p = model.n_img, model.n_prompt
    adapted, skipped = [], []
    for k, v in new.items():
        if k not in old:
            skipped.append(k)
            continue
        o = old[k]
        if o.shape == v.shape:
            new[k] = o
            continue
        if o.dim() != 4 or o.shape[0] != v.shape[0] or o.shape[2:] != v.shape[2:]:
            skipped.append(k)
            continue
        w = torch.zeros_like(v)
        if k == first:                       # [3 RGB slices, extra slices, prompts]
            oe, ne = max(old_n - 3, 0), max(n_img - 3, 0)
            w[:, :3] = o[:, :3]
            if oe == ne:
                w[:, 3:3 + ne] = o[:, 3:3 + oe]
            for j in range(min(old_p, n_p)):
                w[:, 3 + ne + j] = o[:, 3 + oe + j]
        elif k == "hr1.0.0.weight":          # [slices z-c..z+c, prompts]: match slices by offset from z
            for j in range(old_n):
                t = n_img // 2 + j - old_n // 2
                if 0 <= t < n_img:
                    w[:, t] = o[:, j]
            for j in range(min(old_p, n_p)):
                w[:, n_img + j] = o[:, old_n + j]
        elif k.startswith("decoder.") and k.endswith(".0.0.weight"):   # [features, skip, prompts]
            ob, nb = o.shape[1] - old_p, v.shape[1] - n_p
            if ob != nb:
                skipped.append(k)
                continue
            w[:, :nb] = o[:, :ob]
            for j in range(min(old_p, n_p)):
                w[:, nb + j] = o[:, ob + j]
        else:
            skipped.append(k)
            continue
        new[k] = w
        adapted.append(k)
    model.load_state_dict(new)
    return (f"initialised from {run_dir} ({old_n} slice(s), {old_p} prompt map(s) -> {n_img}, {n_p}); "
            f"adapted {len(adapted)} tensors" + (f"; {len(skipped)} kept at init: {skipped[:4]}" if skipped else ""))


# ---------------------------------------------------------------------------
# Inference wrappers (positive clicks = channel n_img, negative clicks = channel n_img + 1)
# ---------------------------------------------------------------------------


class KeepClickedComponentsV3(nn.Module):
    """Drops every predicted blob that is not under a positive click (or within max_dist px of one;
    px of a 256 px grid, scaled to the input size)."""

    def __init__(self, model, pos_channel: int, max_dist: float = 10.0):
        super().__init__()
        self.model, self.pos_channel, self.max_dist = model, pos_channel, max_dist

    def forward(self, x):
        logit = main_logit(self.model(x))
        pred = (logit[:, 0] >= 0).cpu().numpy()
        heat = (x[:, self.pos_channel] > 0.97).cpu().numpy()
        drop = np.zeros_like(pred)
        eight = np.ones((3, 3), bool)
        max_dist = self.max_dist * x.shape[-1] / 256.0
        for b in range(len(pred)):
            lab, n = ndimage.label(pred[b], structure=eight)
            spots, ns = ndimage.label(heat[b])
            if n == 0 or ns == 0:
                continue
            dist, (ri, ci) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
            keep = set()
            for r, c in ndimage.center_of_mass(heat[b], spots, range(1, ns + 1)):
                r, c = int(round(r)), int(round(c))
                if dist[r, c] <= max_dist:
                    keep.add(int(lab[ri[r, c], ci[r, c]]))
            drop[b] = (lab > 0) & ~np.isin(lab, list(keep))
        drop_t = torch.from_numpy(drop).to(logit.device)[:, None]
        return torch.where(drop_t, torch.full_like(logit, -20.0), logit)


def _core(model):
    while hasattr(model, "model"):
        model = model.model
    return model


def inference_model(model, tta: bool, keep_clicked: bool):
    m = FlipTTA(model) if tta else model
    if keep_clicked:
        m = KeepClickedComponentsV3(m, int(getattr(_core(model), "n_img", 1)))
    return m.eval()


# ---------------------------------------------------------------------------
# Clicks: Gaussian maps and the correction oracle
# ---------------------------------------------------------------------------


def click_maps(pts: torch.Tensor, valid: torch.Tensor, size: int, sigma: torch.Tensor) -> torch.Tensor:
    """pts (B, K, 2) (row, col), valid (B, K), sigma (B,) px -> (B, 1, S, S): pixel-wise max of one
    Gaussian (peak 1) per valid click (as distill_point_prompt.click_heatmap, per-sample sigma)."""
    b = pts.shape[0]
    if pts.shape[1] == 0:
        return torch.zeros(b, 1, size, size, device=pts.device)
    r = torch.arange(size, device=pts.device, dtype=torch.float32)
    p = pts.float()
    d2 = (r.view(1, 1, -1, 1) - p[..., 0, None, None]) ** 2 + (r.view(1, 1, 1, -1) - p[..., 1, None, None]) ** 2
    s2 = 2.0 * sigma.float().view(b, 1, 1, 1) ** 2
    return (torch.exp(-d2 / s2) * valid.float()[..., None, None]).amax(1, keepdim=True)


def build_input(img, pos, pos_v, neg, neg_v, sigma, n_prompt: int):
    maps = [click_maps(pos, pos_v, img.shape[-1], sigma)]
    if n_prompt == 2:
        maps.append(click_maps(neg, neg_v, img.shape[-1], sigma))
    return torch.cat([img] + [m.to(img.dtype) for m in maps], 1)


def erosion_depth(mask: torch.Tensor, iters: int) -> torch.Tensor:
    """(B, 1, S, S) {0, 1} -> number of 3 x 3 erosions each pixel survives (1 on the region's edge,
    capped at iters): the chessboard distance to the region's border."""
    cur = mask.float()
    depth = cur.clone()
    for _ in range(iters - 1):
        cur = -F.max_pool2d(-cur, 3, 1, 1)
        depth = depth + cur
    return depth


@torch.no_grad()
def deepest_error_click(pred: torch.Tensor, target: torch.Tensor, min_depth=2, iters: int = 24):
    """Correction oracle. pred, target (B, 1, S, S) bool -> click (B, 2) (row, col) at the deepest pixel
    of the thickest error region, positive (B,) = missed kidney (else false kidney), ok (B,) = an error
    region at least min_depth px deep exists (2 = at least 3 x 3 px; int or (B,) tensor)."""
    b, _, h, w = pred.shape
    d_fn = erosion_depth(target & ~pred, iters)
    d_fp = erosion_depth(~target & pred, iters)
    m_fn, m_fp = d_fn.flatten(1).amax(1), d_fp.flatten(1).amax(1)
    positive = m_fn >= m_fp
    depth = torch.where(positive.view(b, 1, 1, 1), d_fn, d_fp)
    idx = (depth + torch.rand_like(depth) * 0.5).flatten(1).argmax(1)
    click = torch.stack([idx // w, idx % w], -1).float()
    return click, positive, torch.maximum(m_fn, m_fp) >= min_depth


@torch.no_grad()
def simulate_corrections(model, img, y, pos, pos_v, neg, neg_v, sigma, rounds, device, amp, min_depth=2):
    """Training-time user: rounds (B,) correction clicks per sample, each placed on the current
    model's biggest error (RITM-style iterative sampling, model in eval mode, no gradients).
    min_depth: int or (B,) tensor (px of each sample's grid)."""
    n_rounds = int(rounds.max()) if rounds.numel() else 0
    if n_rounds == 0:
        return pos, pos_v, neg, neg_v
    was = model.training
    model.eval()
    target = y >= 0.5
    for r in range(n_rounds):
        with autocast_ctx(device, amp):
            logit = main_logit(model(build_input(img, pos, pos_v, neg, neg_v, sigma, 2)))
        click, positive, ok = deepest_error_click(logit.float() >= 0, target, min_depth)
        act = ok & (rounds > r)
        pos, neg = torch.cat([pos, click[:, None]], 1), torch.cat([neg, click[:, None]], 1)
        pos_v = torch.cat([pos_v, (act & positive).float()[:, None]], 1)
        neg_v = torch.cat([neg_v, (act & ~positive).float()[:, None]], 1)
    if was:
        model.train()
    return pos, pos_v, neg, neg_v


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def soft_dice_loss(logit, y, mode: str = "slice", smooth: float = 1.0):
    p = torch.sigmoid(logit.float())
    if mode == "slice":
        inter, den = (p * y).flatten(1).sum(1), (p + y).flatten(1).sum(1)
        return (1 - (2 * inter + smooth) / (den + smooth)).mean()
    return 1 - (2 * (p * y).sum() + smooth) / ((p + y).sum() + smooth)


def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if len(gt_sorted) > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_hinge(logit, y):
    """Lovasz hinge (Berman et al. 2018), per image, binary target y >= 0.5: a convex surrogate of IoU."""
    losses = []
    for lg, lb in zip(logit.float().flatten(1), (y >= 0.5).float().flatten(1)):
        signs = 2.0 * lb - 1.0
        err = 1.0 - lg * signs
        err_sorted, perm = torch.sort(err, descending=True)
        losses.append(torch.dot(F.relu(err_sorted), _lovasz_grad(lb[perm])))
    return torch.stack(losses).mean()


def boundary_loss(logit, y, radius: int = 16):
    """Kervadec et al. boundary loss with a chessboard signed distance capped at radius px (inside < 0):
    mean(p * sdf / radius). Weighs errors by how far they are from the true boundary."""
    t = y >= 0.5
    sdf = (erosion_depth(~t, radius) - erosion_depth(t, radius)) / radius
    return (torch.sigmoid(logit.float()) * sdf).mean()


def base_loss(logit, y, args, frac: float):
    if args.loss == "focal_dice":
        p = torch.sigmoid(logit.float())
        bce = F.binary_cross_entropy_with_logits(logit.float(), y, reduction="none")
        return (bce * (y - p).abs().pow(args.focal_gamma)).mean() * 4.0 + soft_dice_loss(logit, y, args.dice)
    if args.loss == "bce_lovasz":
        return F.binary_cross_entropy_with_logits(logit.float(), y) + lovasz_hinge(logit, y)
    loss = seg_loss(logit, y, args.dice)
    if args.loss == "bce_dice_boundary":
        loss = loss + args.boundary_weight * min(1.0, frac / 0.3) * boundary_loss(logit, y)
    return loss


def compute_loss(out, y, args, frac: float):
    main, aux = (out[0], out[1:]) if isinstance(out, (list, tuple)) else (out, [])
    loss = base_loss(main, y, args, frac)
    if aux:
        ws = (0.5, 0.25, 0.125)[:len(aux)]
        for wk, a in zip(ws, aux):
            a = F.interpolate(a.float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + wk * seg_loss(a, y, args.dice)
        loss = loss / (1 + sum(ws))
    return loss


# ---------------------------------------------------------------------------
# Data: one dataset per modality (each on its own grid), mixed in every batch
# ---------------------------------------------------------------------------


class WithSigma(Dataset):
    """Adds the modality's click sigma (px on its grid) to every ClickV2Dataset item."""

    def __init__(self, ds: ClickV2Dataset, sigma: float):
        self.ds, self.sigma = ds, float(sigma)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return (*self.ds[i], self.sigma)


def mcfg(cfg: dict, key: str, modality: str):
    """Per-modality value of a pixel setting (v3 runs) or the run-wide one (v1 / v2 runs)."""
    return (cfg.get(f"{key}_by_modality") or {}).get(modality, cfg.get(key))


# ---------------------------------------------------------------------------
# Evaluation: benchmark protocol + correction clicks
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_slices(net, vol, zs, pos, neg, context, sigma, n_prompt, device, amp, batch):
    """Grid probabilities (len(zs), S, S); pos / neg = per slice lists of (row, col) clicks."""
    out = []
    for s in range(0, len(zs), batch):
        sl = slice(s, s + batch)
        x = torch.from_numpy(np.stack([stack_context(vol, z, context) for z in zs[sl]])).to(device).float() / 255.0
        b = x.shape[0]

        def pack(lists):
            k = max([len(c) for c in lists] + [0])
            p, v = torch.zeros(b, k, 2, device=device), torch.zeros(b, k, device=device)
            for i, cl in enumerate(lists):
                for j, rc in enumerate(cl):
                    p[i, j] = torch.tensor(rc, dtype=torch.float32, device=device)
                    v[i, j] = 1.0
            return p, v

        pp, pv = pack(pos[sl])
        npt, nv = pack(neg[sl])
        sig = torch.full((b,), float(sigma), device=device)
        with autocast_ctx(device, amp):
            logit = main_logit(net(build_input(x, pp, pv, npt, nv, sig, n_prompt)))
        out.append(torch.sigmoid(logit.float())[:, 0].cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + vol.shape[1:], np.float32)


@torch.no_grad()
def add_corrections(prob, msk, zs, pos, neg, device, min_depth=2, allow_negative=True, batch=64):
    """One oracle correction click per slice where an error region >= min_depth px deep is left."""
    added = 0
    for s in range(0, len(zs), batch):
        p = torch.from_numpy(np.ascontiguousarray(prob[s:s + batch])).to(device)[:, None] >= 0.5
        t = torch.from_numpy(np.stack([np.asarray(msk[z]) > 0 for z in zs[s:s + batch]])).to(device)[:, None]
        click, positive, ok = deepest_error_click(p, t, min_depth)
        for i in range(len(p)):
            if not bool(ok[i]) or (not allow_negative and not bool(positive[i])):
                continue
            rc = (float(click[i, 0]), float(click[i, 1]))
            (pos if bool(positive[i]) else neg)[s + i].append(rc)
            added += 1
    return added


def evaluate_v3(net, cases, gts: Dict[str, NativeGT], cfg: dict, device, amp: str, ks: Sequence[int] = (0,),
                zsmooth: bool = False, mode: str = "centre", seed: int = 0, rows: Optional[list] = None,
                eval_batch: int = 32) -> dict:
    """Mean per-volume Dice per modality after k correction clicks per slice for every k in ks
    (k = 0: the benchmark's one click per kidney). Keys: 'CT', 'MRI' (k = 0), 'CT@2', ..., plus
    precision / recall / volume ratio at k = 0 and clicks per volume at every k."""
    was = net.training
    net.eval()
    rng = np.random.default_rng(seed)
    n_prompt = int(cfg.get("n_prompt", 1))
    context = int(cfg.get("context", 0))
    kmax = max(ks)
    per: Dict[tuple, list] = {}
    for c in cases:
        m = c.modality
        vol = np.load(c.img_path, mmap_mode="r")
        msk = np.load(c.msk_path, mmap_mode="r")
        size = vol.shape[-1]
        batch = max(1, int(round(eval_batch * (256 / size) ** 2)))
        items = oracle_items(msk, int(mcfg(cfg, "side_gap", m)), int(mcfg(cfg, "min_click_area", m) or 4), mode, rng)
        zs = [z for z, _ in items]
        pos = [list(cl) for _, cl in items]
        neg = [[] for _ in items]
        n_clicks = sum(len(p) for p in pos)
        g = gts[f"{m}/{c.case_id}"]
        for k in range(kmax + 1):
            prob = predict_slices(net, vol, zs, pos, neg, context, float(mcfg(cfg, "click_sigma", m)), n_prompt,
                                  device, amp, batch)
            if k in ks:
                p2 = zsmooth_stack(prob, zs) if zsmooth else prob
                tp, pv = native_overlap(p2, zs, c, g, device)
                r = dict(modality=m, case_id=c.case_id, corrections=k, dice=2 * tp / (pv + g.total) if pv + g.total else 1.0,
                         precision=tp / pv if pv else float(g.total == 0), recall=tp / g.total if g.total else 1.0,
                         vol_ratio=pv / max(g.total, 1), gt_voxels=g.total, pred_voxels=pv, clicked_slices=len(zs),
                         clicks=n_clicks)
                per.setdefault((m, k), []).append(r)
                if rows is not None:
                    rows.append(r)
            if k < kmax:
                n_clicks += add_corrections(prob, msk, zs, pos, neg, device, allow_negative=n_prompt == 2,
                                            min_depth=max(2, int(round(2 * size / 256))))
    if was:
        net.train()
    out = {}
    for (m, k), rs in per.items():
        key = m if k == 0 else f"{m}@{k}"
        out[key] = float(np.mean([r["dice"] for r in rs]))
        out[f"{key}_clicks"] = float(np.mean([r["clicks"] for r in rs]))
        if k == 0:
            out[f"{m}_n"] = len(rs)
            for q in ("precision", "recall"):
                out[f"{m}_{q}"] = float(np.mean([r[q] for r in rs]))
            out[f"{m}_vol_ratio"] = float(np.median([r["vol_ratio"] for r in rs]))
    return out


def score_of(v: dict, ks: Sequence[int]) -> float:
    vals = [v[m if k == 0 else f"{m}@{k}"] for m in ("CT", "MRI") for k in ks if (m if k == 0 else f"{m}@{k}") in v]
    return float(np.mean(vals)) if vals else float("nan")


INFERENCE_VARIANTS = {  # name -> (flip TTA, keep clicked blobs, z-smoothing)
    "raw": (False, False, False),
    "tta": (True, False, False),
    "tta_keep": (True, True, False),
    "tta_zsmooth": (True, False, True),
    "tta_keep_zsmooth": (True, True, True),
}


def _line(v: dict, ks=(0,)) -> str:
    parts = []
    for m in ("CT", "MRI"):
        if m in v:
            s = f"{m} {v[m]:.4f}"
            s += "".join(f" @{k} {v[f'{m}@{k}']:.4f}" for k in ks if k and f"{m}@{k}" in v)
            parts.append(s)
    return " | ".join(parts)


def run_test(model, out: Path, cfg: dict, val_cases, test_cases, device, amp, args):
    best = out / "best.pt"
    if not best.exists():
        print(f"no {best}; skipping the test")
        return None
    st = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"])
    model.to(device).eval()
    names = list(INFERENCE_VARIANTS)
    ks = sorted(set([0] + (list(args.test_corrections) if int(cfg.get("n_prompt", 1)) == 2 else [])))
    t0 = time.time()
    print("\n[val] choosing the inference setting (one click per kidney)")
    val_gts = load_gts(val_cases)
    val = {}
    for name in names:
        tta, keep, zsm = INFERENCE_VARIANTS[name]
        val[name] = evaluate_v3(inference_model(model, tta, keep), val_cases, val_gts, cfg, device, amp, zsmooth=zsm,
                                eval_batch=args.eval_batch)
        val[name]["score"] = score_of(val[name], (0,))
        print(f"  [{name:16s}] {_line(val[name])} | score {val[name]['score']:.4f}", flush=True)
    chosen = max(names, key=lambda n: (round(val[n]["score"], 4), -names.index(n)))
    tta, keep, zsm = INFERENCE_VARIANTS[chosen]
    cfg["inference"] = dict(tta=tta, keep_clicked=keep, zsmooth=zsm, chosen_on="val", variant=chosen)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"  -> {chosen} (written to config.json 'inference')")

    print("\n[test] axial test volumes, Dice per volume at native resolution")
    gts = load_gts(test_cases)
    test, rows = {}, []
    for name in names:
        t, z_ = INFERENCE_VARIANTS[name][:2], INFERENCE_VARIANTS[name][2]
        r = [] if name == chosen else None
        test[name] = evaluate_v3(inference_model(model, *t), test_cases, gts, cfg, device, amp,
                                 ks=ks if name == chosen else (0,), zsmooth=z_, rows=r, eval_batch=args.eval_batch)
        if r is not None:
            rows = r
        print(f"  [{name:16s}] {_line(test[name], ks)}", flush=True)
    rnd = evaluate_v3(inference_model(model, tta, keep), test_cases, gts, cfg, device, amp, zsmooth=zsm,
                      mode="random", seed=args.seed, eval_batch=args.eval_batch)
    ch = test[chosen]
    v = dict(ch, inference=chosen, random_clicks=rnd, variants={n: {m: r.get(m) for m in ("CT", "MRI") if m in r}
                                                                  for n, r in test.items()},
             val_variants={n: {m: r.get(m) for m in ("CT", "MRI") if m in r} for n, r in val.items()},
             corrections={str(k): {m: ch.get(m if k == 0 else f"{m}@{k}") for m in ("CT", "MRI") if m in ch} for k in ks},
             clicks_per_volume={str(k): {m: ch.get(f"{m if k == 0 else f'{m}@{k}'}_clicks") for m in ("CT", "MRI")
                                         if m in ch} for k in ks},
             checkpoint_step=int(st.get("step", -1)), plane="axial",
             metric="Dice per volume at native resolution (benchmark_click_models.py protocol); "
                    "@k = after k oracle correction clicks per kidney slice",
             seconds=round(time.time() - t0, 1))
    (out / "test_metrics.json").write_text(json.dumps(v, indent=1))
    with (out / "test_per_case.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n[test] {chosen}: {_line(ch, ks)} | random clicks {_line(rnd)}")
    print(f"  wrote {out / 'test_metrics.json'}, {out / 'test_per_case.csv'}")
    return v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=None, help="cache for every modality without its own --ct / --mri-cache")
    ap.add_argument("--ct-cache", default=None, help="CT cache, e.g. ../data/multimodal_cache_512_ct (native 512 px)")
    ap.add_argument("--mri-cache", default=None, help="MRI cache, e.g. ../data/multimodal_cache_256")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-only", action="store_true", help="only test <out-dir>/best.pt")
    g = ap.add_argument_group("model")
    g.add_argument("--encoder", default="convnext_tiny", choices=sorted(ENCODERS_V3))
    g.add_argument("--no-pretrained", action="store_true", help="random encoder init (no ImageNet download)")
    g.add_argument("--context", type=int, default=1, help="slices above / below the clicked slice (2.5D input)")
    g.add_argument("--deep-supervision", action="store_true", help="extra loss heads at strides 16, 8, 4")
    g.add_argument("--init-from", default=None, metavar="RUN_DIR",
                   help="start from best.pt of an earlier click run with the same encoder (v1 / v2 / v3)")
    g.add_argument("--freeze-encoder", action="store_true", help="train only the decoder (quick fine-tunes)")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("prompt")
    g.add_argument("--prompt", default="click", choices=["click", "corrective"],
                   help="click: one positive click per kidney; corrective: + positive / negative correction clicks")
    g.add_argument("--max-corrections", type=int, default=3, help="most simulated correction clicks per training slice")
    g.add_argument("--corr-p", type=float, default=0.8, help="share of training slices that get correction clicks")
    g.add_argument("--corr-min-depth", type=int, default=2,
                   help="a correction click needs an error region at least this deep (2 = 3 x 3 px of a 256 px grid; "
                        "scaled with the grid)")
    g.add_argument("--val-corrections", type=int, nargs="+", default=None,
                   help="correction counts averaged for model selection (default: 0, or 0 2 for --prompt corrective)")
    g.add_argument("--test-corrections", type=int, nargs="+", default=[1, 2, 3])
    g = ap.add_argument_group("targets / loss")
    g.add_argument("--targets", default="soft", choices=["soft", "binary"])
    g.add_argument("--dice", default="slice", choices=["slice", "batch"])
    g.add_argument("--loss", default="bce_dice", choices=["bce_dice", "focal_dice", "bce_dice_boundary", "bce_lovasz"])
    g.add_argument("--boundary-weight", type=float, default=1.0, help="bce_dice_boundary: weight after the ramp-up")
    g.add_argument("--focal-gamma", type=float, default=2.0)
    g = ap.add_argument_group("clicks (one per kidney); pixel values are for a 256 px grid and scaled per modality")
    for name, (dflt, _) in PIXEL_ARGS.items():
        g.add_argument("--" + name.replace("_", "-"), type=type(dflt), default=dflt)
    g.add_argument("--one-click-p", type=float, default=0.2)
    g.add_argument("--uniform-click-p", type=float, default=0.6)
    g = ap.add_argument_group("data / augmentation")
    g.add_argument("--crop", type=int, default=256,
                   help="training window (multiple of 32); grids larger than this are cropped around the clicks")
    g.add_argument("--train-planes", nargs="+", default=["axial"], choices=sorted(PLANE_AXIS))
    g.add_argument("--mri-frac", type=float, default=0.6, help="MRI share of the training batches")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--aug-scale", type=float, default=1.35)
    g.add_argument("--aug-rot", type=float, default=15.0)
    g.add_argument("--curve-p", type=float, default=0.5)
    g.add_argument("--bias-p", type=float, default=0.3)
    g.add_argument("--lowres-p", type=float, default=0.25)
    g.add_argument("--ct-aug-scale", type=float, default=0.2)
    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=30000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=5e-4)
    g.add_argument("--encoder-lr-mult", type=float, default=0.2)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--ema", type=float, default=0.999)
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--val-max-cases", type=int, default=0, help="limit validation volumes per modality (0 = all)")
    g.add_argument("--eval-batch", type=int, default=32, help="slices per forward pass at 256 px (scaled per grid)")
    g = ap.add_argument_group("system")
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--threads", type=int, default=0)
    g.add_argument("--device", default="auto")
    g.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.val_corrections is None:
        args.val_corrections = [0, 2] if args.prompt == "corrective" else [0]
    return args


def split_cases(cache_of: Dict[str, Path], modalities, train_planes=("axial",), val_max: int = 0):
    """Train cases (the given acquisition planes) and axial val / test cases, each modality from its cache."""
    axes = {PLANE_AXIS[p] for p in train_planes}
    train, val, test = [], [], []
    for m in modalities:
        all_m = select(load_index(Path(cache_of[m])), None, [m])
        train += [c for c in select(all_m, "train", None) if c.axis in axes]
        va = [c for c in select(all_m, "val", None) if c.axis == AXIAL_AXIS]
        val += va[:val_max] if val_max else va
        test += [c for c in select(all_m, "test", None) if c.axis == AXIAL_AXIS]
    return train, val, test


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
    n_prompt = 2 if args.prompt == "corrective" else 1

    # caches: one per modality, each on its own grid
    cache_of, size_of = {}, {}
    for m in args.modalities:
        d = {"CT": args.ct_cache, "MRI": args.mri_cache}[m] or args.cache_dir
        if d is None:
            raise SystemExit(f"no cache for {m}: give --cache-dir or --{m.lower()}-cache")
        cache_of[m] = Path(d)
        size_of[m] = int(load_cache_meta(cache_of[m])["size"])
        if size_of[m] % 32:
            raise SystemExit(f"{d}: grid size {size_of[m]} is not a multiple of 32")
    crop = int(args.crop or 0)
    if crop:
        if crop % 32 or crop > min(size_of.values()):
            raise SystemExit(f"--crop {crop}: must be a multiple of 32 and <= every grid ({size_of})")
    elif len(set(size_of.values())) > 1:
        raise SystemExit(f"grids of different sizes {size_of} need --crop (e.g. 256) so that batches can mix them")
    px = {m: {} for m in args.modalities}
    for m in args.modalities:
        f = size_of[m] / 256.0
        for name, (_, power) in PIXEL_ARGS.items():
            v = getattr(args, name) * f ** power
            px[m][name] = max(1, int(round(v))) if name in ("side_gap", "min_area", "min_click_area") else float(v)

    train_cases, val_cases, test_cases = split_cases(cache_of, args.modalities, args.train_planes, args.val_max_cases)
    for m in args.modalities:
        print(f"  {m:3s}: {cache_of[m]} ({size_of[m]} px) | train {sum(c.modality == m for c in train_cases)} "
              f"({'/'.join(args.train_planes)}) | val {sum(c.modality == m for c in val_cases)} | test "
              f"{sum(c.modality == m for c in test_cases)} (axial) | click sigma {px[m]['click_sigma']:g} px, side gap "
              f"{px[m]['side_gap']}, min area {px[m]['min_area']} / oracle {px[m]['min_click_area']} px")

    out = Path(args.out_dir)
    cfg_path = out / "config.json"
    if args.eval_only:
        if not cfg_path.exists():
            raise SystemExit(f"--eval-only: {cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        run_test(build_click_model(cfg).to(device), out, cfg, val_cases, test_cases, device, amp, args)
        return

    try:
        model = ClickUNetV3(args.encoder, args.context, n_prompt, pretrained=not args.no_pretrained,
                            deep_supervision=args.deep_supervision).to(device)
    except Exception as e:  # typically: no internet for the ImageNet weights
        raise SystemExit(f"could not build {args.encoder} with ImageNet weights ({e}); retry online or --no-pretrained")
    if args.init_from:
        print(init_from_run(model, Path(args.init_from)))
    if args.freeze_encoder:
        for p in model.encoder_parameters():
            p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    out.mkdir(parents=True, exist_ok=True)

    datasets, mods = [], []
    for m in args.modalities:
        soft = None
        cm = [c for c in train_cases + val_cases + test_cases if c.modality == m]
        if args.targets == "soft":
            native = all(max(c.slice_hw) == size_of[m] for c in cm)
            if (cache_of[m] / "soft_index.json").exists() or not native:
                soft = SoftTargets(cache_of[m])
            else:
                print(f"  {m}: native-resolution grid, the cache masks are the exact ground truth (coverage targets)")
        tr = [c for c in train_cases if c.modality == m]
        if not tr:
            continue
        ds = ClickV2Dataset(tr, soft, args.context, px[m]["side_gap"], px[m]["min_area"], args.one_click_p,
                            args.uniform_click_p, px[m]["click_margin"], crop=crop if crop < size_of[m] else 0)
        datasets.append(WithSigma(ds, px[m]["click_sigma"]))
        mods += ds.modality
    ds_all = ConcatDataset(datasets)
    mods = np.asarray(mods)
    present = [m for m in ("CT", "MRI") if (mods == m).any()]
    share = {"CT": 1 - args.mri_frac, "MRI": args.mri_frac} if len(present) == 2 else {present[0]: 1.0}
    w = np.zeros(len(mods))
    for m in present:
        w[mods == m] = share[m] / (mods == m).sum()
    w = torch.from_numpy(w)

    tag = {"click": "1 click / kidney", "corrective": f"click + up to {args.max_corrections} corrections"}[args.prompt]
    grids = ", ".join(f"{m} {size_of[m]} px" for m in args.modalities)
    cfg = dict(vars(args), arch=f"click_unet_v3_{args.encoder}", model_module=MODEL_MODULE, encoder=args.encoder,
               context=args.context, n_prompt=n_prompt, in_ch=2 * args.context + 1 + n_prompt,
               img_size=size_of.get("MRI", next(iter(size_of.values()))), img_size_by_modality=size_of,
               caches={m: str(d) for m, d in cache_of.items()}, cache_dir=str(cache_of[args.modalities[0]]),
               crop=crop, pixel_args_256={k: getattr(args, k) for k in PIXEL_ARGS},
               **{f"{k}_by_modality": {m: px[m][k] for m in args.modalities} for k in PIXEL_ARGS},
               **{k: px[args.modalities[-1]][k] for k in PIXEL_ARGS},
               model_size=None, model_kwargs={}, device=str(device), amp=amp, max_clicks=MAX_CLICKS, plane="axial",
               slice_axis=AXIAL_AXIS, params=n_params, pretrained=not args.no_pretrained,
               inference=dict(tta=True, keep_clicked=True, zsmooth=False, chosen_on="default (not yet tested)"),
               input_channels=[f"slices z-{args.context}..z+{args.context}", "positive clicks (Gaussian max)"]
               + (["negative clicks (Gaussian max)"] if n_prompt == 2 else []),
               click_order="(row, col) on the S x S slice = (canonical x, canonical y) after centre-pad + resize",
               preprocessing=dict(note="multimodal_seg.data.normalize -> square_resize -> uint8, as the caches"),
               display_name=f"Click U-Net v3 ({args.encoder}, 2.5D ±{args.context}, {tag}, {args.loss}"
                            + (", deep sup." if args.deep_supervision else "")
                            + (", all planes" if len(args.train_planes) > 1 else "") + f"; {grids})",
               family="CNN encoder-decoder, click prompts, trained on ground truth", teacher=None,
               prompt="point", negative_clicks=n_prompt == 2, prompt_mode=args.prompt,
               training=f"ground truth only ({args.targets} targets, {args.loss}), EMA",
               n_train_cases={m: sum(c.modality == m for c in train_cases) for m in args.modalities},
               n_val_cases={m: sum(c.modality == m for c in val_cases) for m in args.modalities})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    init = (f"from {args.init_from}" if args.init_from else "ImageNet" if not args.no_pretrained else "random init")
    print(f"Click U-Net v3, {args.encoder} ({init}), {2 * args.context + 1} slices + {n_prompt} prompt map(s): "
          f"{n_params / 1e6:.1f}M params | {tag} | {args.loss} | device {device} | amp {amp}")
    print(f"train kidney slices: {len(ds_all)} ({', '.join(f'{m} {(mods == m).sum()}' for m in present)}) | "
          f"MRI share of batches {share.get('MRI', 0):.2f} | {crop} px training windows")
    print("loading native ground truth of the validation volumes")
    val_gts = load_gts(val_cases)

    enc_ids = {id(p) for p in model.encoder_parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if id(p) in enc_ids], "lr": args.lr * args.encoder_lr_mult},
              {"params": [p for p in params if id(p) not in enc_ids], "lr": args.lr}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=args.weight_decay)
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
    vks = sorted(set(args.val_corrections))
    hist_cols = (["step", "train_loss", "mri_share", "lr", "val_ct_dice", "val_mri_dice", "val_ct_vol_ratio",
                  "val_mri_vol_ratio"] + [f"val_{m.lower()}_dice_at{k}" for k in vks if k for m in ("CT", "MRI")]
                 + ["val_score", "elapsed_min"])
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(hist_cols)

    n_samples = max(args.iters - start_step, 0) * args.batch_size
    sampler = WeightedRandomSampler(w, max(n_samples, 1), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed + start_step))
    loader = DataLoader(ds_all, args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True,
                        worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0 and n_samples > 0)

    acc_loss = acc_mri = acc_corr = 0.0
    n_acc = 0
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    for img, y, pts, valid, mod, sigma in (loader if n_samples > 0 else []):
        ts = time.time()
        img, y = img.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pts, valid = pts.to(device).float(), valid.to(device).float()
        sigma = sigma.to(device).float()
        is_mri = mod.to(device) == MODALITY_ID["MRI"]
        if not args.no_aug:
            img, y, pts = augment_v2(img, y, pts, valid, soft=args.targets == "soft", scale=args.aug_scale,
                                     rot_deg=args.aug_rot)
            img = augment_contrast(img, is_mri, args.curve_p, args.bias_p, args.lowres_p, args.ct_aug_scale)
        b = img.shape[0]
        neg, neg_v = torch.zeros(b, 0, 2, device=device), torch.zeros(b, 0, device=device)
        if n_prompt == 2 and args.max_corrections > 0:
            rounds = torch.randint(1, args.max_corrections + 1, (b,), device=device)
            rounds = torch.where(torch.rand(b, device=device) < args.corr_p, rounds, torch.zeros_like(rounds))
            depth = (args.corr_min_depth * sigma / args.click_sigma).round().clamp_min(args.corr_min_depth)
            pts, valid, neg, neg_v = simulate_corrections(model, img, y, pts, valid, neg, neg_v, sigma, rounds, device,
                                                          amp, depth)
            acc_corr += float((valid.sum(1) - valid[:, :MAX_CLICKS].sum(1) + neg_v.sum(1)).mean())
        x = build_input(img, pts, valid, neg, neg_v, sigma, n_prompt)
        with autocast_ctx(device, amp):
            out_ = model(x)
        loss = compute_loss(out_, y, args, step / max(args.iters, 1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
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
            print(f"step {step}/{args.iters} loss {acc_loss / n:.4f} | MRI {acc_mri / n:.2f}"
                  + (f" | corrections/slice {acc_corr / n:.2f}" if n_prompt == 2 else "")
                  + f" | lr {sched.get_last_lr()[-1]:.2e} {t_train / max(step - start_step, 1):.2f}s/it", flush=True)
        if step % args.val_every == 0 or step == args.iters:
            net = ema.model if ema is not None else model
            tv = time.time()
            v = evaluate_v3(net, val_cases, val_gts, cfg, device, amp, ks=vks, eval_batch=args.eval_batch)
            v["score"] = score_of(v, vks)
            n = max(n_acc, 1)
            elapsed = (time.time() - t0) / 60
            row = [step, round(acc_loss / n, 5), round(acc_mri / n, 3), sched.get_last_lr()[-1],
                   round(v.get("CT", float("nan")), 5), round(v.get("MRI", float("nan")), 5),
                   round(v.get("CT_vol_ratio", float("nan")), 4), round(v.get("MRI_vol_ratio", float("nan")), 4)]
            row += [round(v.get(f"{m}@{k}", float("nan")), 5) for k in vks if k for m in ("CT", "MRI")]
            row += [round(v["score"], 5), round(elapsed, 2)]
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow(row)
            print(f"  [val] step {step}: native 3D Dice {_line(v, vks)} | score {v['score']:.4f} | "
                  f"{time.time() - tv:.0f}s | {elapsed:.1f} min", flush=True)
            acc_loss = acc_mri = acc_corr = 0.0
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

    summary = dict(arch=cfg["arch"], encoder=args.encoder, context=args.context, prompt=args.prompt, loss=args.loss,
                   deep_supervision=args.deep_supervision, targets=args.targets, train_planes=args.train_planes,
                   grids=size_of, pretrained=not args.no_pretrained, init_from=args.init_from, plane="axial",
                   training="ground truth only", params=n_params, best_val_score=best, best_step=best_step,
                   iters=args.iters, train_minutes=round(t_train / 60, 2), wall_minutes=round((time.time() - t0) / 60, 2),
                   sec_per_iter=round(t_train / max(step - start_step, 1), 4), modalities=args.modalities)
    test = run_test(model, out, cfg, val_cases, test_cases, device, amp, args)
    if test is not None:
        summary["test"] = test["variants"]
        summary["test_inference"] = test["inference"]
        summary["test_corrections"] = test["corrections"]
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
