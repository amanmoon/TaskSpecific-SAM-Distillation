#!/usr/bin/env python3
"""Click-prompted kidney segmenter, version 2: fixes what capped convnext_t_2click_gt at
CT 0.963 / MRI 0.902 Dice (3D, native resolution, oracle click per kidney on every kidney slice).

Same task, interface and test protocol as train_point_prompt_large.py (one axial slice + one click
per kidney, CT + MRI in one model). Runs are used with predict_point_prompt.py,
benchmark_click_models.py and demo.py exactly like the other click runs.

What was wrong (see DIAGNOSIS_point_unet.md next to this file)
--------------------------------------------------------------------
  1. Biased training masks. The cache masks (<case>_msk.npy) are area-downsampled and thresholded
     at >= 0.5, so they are ~3 % larger than the native ground truth, and on MRI slices <= 256 px
     they are shifted by up to 1 px against the image (torch 'nearest'). Even a model that
     reproduces them perfectly is capped at CT 0.978 / MRI 0.977; the trained model inherited the
     bias (predictions 3.1 % too large, CT precision 0.951 < recall 0.976).
  2. One slice at a time: no 3D context, so the kidney boundary flickers from slice to slice,
     worst on MRI (thick slices, low contrast).
  3. Model selection on the wrong metric: per-slice Dice on the cache grid (every tiny pole slice
     counts as much as a mid-kidney slice), not the reported per-volume native Dice.
  4. MRI over-fits after ~10 k iterations (val MRI 0.890 at 10 k -> 0.881 at 40 k) with 320
     axial MRI training volumes.
  5. The 256 px grid itself: 70 % of the wrong CT voxels touch the ground-truth boundary, and one
     grid pixel is 2 x 2 native CT pixels. Fixing the bias (1.) alone adds only ~0.001 Dice (a CPU
     check); CT needs the native 512 px grid (--crop below).

What this script changes (each one is a flag, so you can ablate)
-----------------------------------------------------------------
  --targets soft      train on kidney COVERAGE maps (make_soft_targets.py): unbiased and
                      pixel-aligned; BCE + soft Dice with fractional targets -> calibrated
                      partial-volume probabilities -> the benchmark's bilinear + 0.5 threshold
                      gives unbiased native boundaries (perfect-model ceiling 0.993 / 0.992)
  --context 1         2.5D input: slices z-1, z, z+1 go into the encoder's three RGB channels
                      (natural fit for an ImageNet stem); the click heat-map is the 4th channel
  validation          the benchmark's own metric: per-volume Dice at native resolution on the val
                      split with oracle centre clicks; best.pt = best mean(CT, MRI)
  --aug-scale 1.35    wider zoom range (enlarged polycystic kidneys / small kidneys)
  --min-area 4        clicks on every kidney piece >= 4 px, like the benchmark oracle (was 16: the
                      model was trained to ignore 4-15 px pole pieces that the test clicks)
  --train-planes      optionally also train on MRI volumes acquired coronally / sagittally (179
                      more MRI patients; val / test stay axial). Off by default - try it.
  z-smoothing         test-time option: average the probabilities of neighbouring clicked slices
                      (0.25 / 0.5 / 0.25) before thresholding
  --init-from RUN     start from an earlier click run instead of ImageNet (quick fine-tune)
  --crop N            train on N x N crops of a larger grid, test on whole slices. With a 512 px CT
                      cache (native resolution, prepare_multimodal_data.py --split-from) this removes
                      the 256 px grid as the limit on CT boundaries at the cost per step of a 256 px
                      run; the cache masks are then the exact ground truth (no coverage maps needed)
  Pixel settings (click sigma, side gap, smallest clicked piece, click margin) default to their
  256 px values scaled to the cache's grid size, so clicks and the oracle keep their physical size.
  The inference setting (TTA / keep-clicked / z-smoothing) used by predict / benchmark / demo is
  the one that is best on the VALIDATION split, written to config.json "inference".

Run (from phase3_distillation/)
---
    python make_soft_targets.py --cache-dir ../data/multimodal_cache_256          # once, ~10 min
    python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_256 \
        --out-dir runs_point/convnext_t_v2 --iters 40000 --batch-size 32

    # quick: fine-tune the existing run with the new targets / 3-slice input (~1 h)
    python train_point_prompt_v2.py ... --init-from runs_point/convnext_t_2click_gt --iters 10000 \
        --out-dir runs_point/convnext_t_v2_ft

    # CT at native resolution (512 px), same split as the 256 px cache (see ../run_point_v2_ct512.sh)
    python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
        --split-from ../data/multimodal_cache_256/index.json
    python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_512_ct --modalities CT --crop 256 \
        --out-dir runs_point/convnext_t_v2_ct512

    # bigger encoder / more MRI data
    python train_point_prompt_v2.py ... --encoder convnext_small --out-dir runs_point/convnext_s_v2
    python train_point_prompt_v2.py ... --train-planes axial coronal sagittal --out-dir runs_point/convnext_t_v2_allplanes

    # re-test a finished run
    python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_256 --out-dir runs_point/convnext_t_v2 --eval-only

    # full benchmark row (HD95 etc.), same as the other click runs
    python benchmark_click_models.py --cache-dir ../data/multimodal_cache_256 \
        --runs runs_point/convnext_t_2click_gt runs_point/convnext_t_v2 --out-dir results/click_v2 \
        --compare convnext_t_2click_gt:convnext_t_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from distill_point_prompt import (AXIAL_AXIS, MAX_CLICKS, centre_click, fmt, kidney_instances, lr_lambda, main_logit,
                                  make_input, sample_click, territory)
from distillation.trainer import EMA
from multimodal_seg.augment import _affine
from multimodal_seg.data import (MODALITY_ID, _MemmapPicklingMixin, load_cache_meta, load_index, load_native_gt,
                                 seed_worker, select, stack_context, to_slices)
from multimodal_seg.inference import autocast_ctx
from train_point_prompt_large import (DECODER_CH, ENCODERS, IMAGENET_MEAN, IMAGENET_STD, _Block, _conv_bn,
                                      _expand_first_conv)

MODEL_MODULE = "train_point_prompt_v2"  # predict_point_prompt.py / benchmark / demo import build_click_model from here
PLANE_AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}


# ---------------------------------------------------------------------------
# Model: Click U-Net with a 2.5D input
# ---------------------------------------------------------------------------


class ClickUNetV2(nn.Module):
    """U-Net decoder on a pretrained torchvision encoder (as train_point_prompt_large.ClickUNet) with
    2 * context + 1 adjacent slices as image input.

    forward(x): x (B, C + 1, S, S) = [C slices in [0, 1] (centre slice in the middle), click heat-map]
    -> (B, 1, S, S) logits of the centre slice. The three central slices feed the encoder's RGB
    channels (one slice is replicated when context = 0); further slices and the heat-map are extra,
    zero-initialised input channels of the first conv, so the pretrained filters start intact."""

    def __init__(self, encoder: str = "convnext_tiny", context: int = 1, pretrained: bool = True):
        super().__init__()
        from torchvision.models import get_model

        tv_name, chans = ENCODERS[encoder]
        net = get_model(tv_name, weights="DEFAULT" if pretrained else None)
        self.n_img = 2 * int(context) + 1
        self.encoder_name = encoder
        extra = max(self.n_img - 3, 0) + 1
        self.kind = "convnext" if encoder.startswith("convnext") else "resnet"
        if self.kind == "convnext":
            net.features[0][0] = _expand_first_conv(net.features[0][0], extra)
            self.stages = nn.ModuleList([nn.Sequential(net.features[0], net.features[1]),
                                         nn.Sequential(net.features[2], net.features[3]),
                                         nn.Sequential(net.features[4], net.features[5]),
                                         nn.Sequential(net.features[6], net.features[7])])
        else:
            net.conv1 = _expand_first_conv(net.conv1, extra)
            self.stages = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
                                         net.layer2, net.layer3, net.layer4])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.hr1 = _Block(self.n_img + 1, 32)
        self.hr2 = nn.Sequential(_conv_bn(32, 64, stride=2), _conv_bn(64, 64))
        skips = (chans[2], chans[1], chans[0], 64, 32)
        dec, cin = [], chans[3]
        for skip, cout in zip(skips, DECODER_CH):
            dec.append(_Block(cin + skip + 1, cout))
            cin = cout
        self.decoder = nn.ModuleList(dec)
        self.head = nn.Conv2d(DECODER_CH[-1], 1, 1)

    def encoder_parameters(self):
        return self.stages.parameters()

    def forward(self, x):
        img, heat = x[:, :-1], x[:, -1:]
        c = self.n_img // 2
        if self.n_img == 1:
            rgb, rest = img.expand(-1, 3, -1, -1), img[:, :0]
        else:
            rgb, rest = img[:, c - 1:c + 2], torch.cat([img[:, :c - 1], img[:, c + 2:]], 1)
        f = torch.cat([(rgb - self.mean) / self.std, rest, heat], 1)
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
    """Used by predict_point_prompt.py, benchmark_click_models.py and demo.py (cfg = config.json)."""
    return ClickUNetV2(cfg["encoder"], int(cfg.get("context", 0)), pretrained=pretrained)


def init_from_run(model: ClickUNetV2, run_dir: Path) -> str:
    """Start from the weights of an earlier click run with the same encoder: a ClickUNet of
    train_point_prompt_large.py (1 slice) or a v2 run with any context. Layers whose input
    channels changed (the encoder's first conv and the full-resolution stem) get the old filters on
    the matching channels (centre slice, RGB, click heat-map) and zeros on the new ones."""
    run_dir = Path(run_dir)
    old_cfg = json.loads((run_dir / "config.json").read_text())
    if old_cfg.get("encoder") and old_cfg["encoder"] != getattr(model, "encoder_name", old_cfg["encoder"]):
        raise SystemExit(f"--init-from {run_dir}: encoder {old_cfg['encoder']} != {model.encoder_name}")
    old_n = 2 * int(old_cfg.get("context", 0) or 0) + 1
    old = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["model"]
    new = model.state_dict()
    first = "stages.0.0.0.weight" if model.kind == "convnext" else "stages.0.0.weight"
    adapted, skipped = [], []
    for k, v in new.items():
        if k not in old:
            skipped.append(k)
            continue
        o = old[k]
        if o.shape == v.shape:
            new[k] = o
        elif k == "hr1.0.0.weight":  # in: [slices..., heat]
            w = torch.zeros_like(v)
            w[:, model.n_img // 2] = o[:, old_n // 2]
            w[:, -1] = o[:, -1]
            new[k], _ = w, adapted.append(k)
        elif k == first:  # in: [3 RGB slices, extra slices..., heat]
            w = torch.zeros_like(v)
            w[:, :3] = o[:, :3]
            w[:, -1] = o[:, -1]
            new[k], _ = w, adapted.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(new)
    return (f"initialised from {run_dir} ({old_n} slice(s) -> {model.n_img}); adapted {adapted or 'none'}"
            + (f"; {len(skipped)} tensors kept at init: {skipped[:4]}" if skipped else ""))


# ---------------------------------------------------------------------------
# Inference wrappers (the click heat-map is the LAST input channel)
# ---------------------------------------------------------------------------


class FlipTTA(nn.Module):
    """Mean logit over the input and its two in-plane flips (image slices and clicks flipped together)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = main_logit(self.model(x))
        for dims in ([-1], [-2]):
            out = out + torch.flip(main_logit(self.model(torch.flip(x, dims))), dims)
        return out / 3


class KeepClickedComponents(nn.Module):
    """Drops every predicted blob that is not under a click (or within max_dist px of one; px of a
    256 px grid, scaled to the input size)."""

    def __init__(self, model, max_dist: float = 10.0):
        super().__init__()
        self.model, self.max_dist = model, max_dist

    def forward(self, x):
        logit = main_logit(self.model(x))
        pred = (logit[:, 0] >= 0).cpu().numpy()
        heat = (x[:, -1] > 0.97).cpu().numpy()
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


def inference_model(model, tta: bool, keep_clicked: bool):
    m = FlipTTA(model) if tta else model
    return (KeepClickedComponents(m) if keep_clicked else m).eval()


def zsmooth_stack(prob: np.ndarray, zs: Sequence[int], weights=(0.25, 0.5, 0.25)) -> np.ndarray:
    """Average each predicted slice with its predicted neighbours (z-1, z+1) only: nothing spreads
    into slices without a click. prob (n, S, S) for slices zs (ascending)."""
    if len(zs) < 2:
        return prob
    pos = {int(z): i for i, z in enumerate(zs)}
    out = np.empty_like(prob)
    for i, z in enumerate(zs):
        acc, wsum = weights[1] * prob[i], weights[1]
        for dz, wk in ((-1, weights[0]), (1, weights[2])):
            j = pos.get(int(z) + dz)
            if j is not None:
                acc = acc + wk * prob[j]
                wsum += wk
        out[i] = acc / wsum
    return out


# ---------------------------------------------------------------------------
# Data: coverage targets + clicks
# ---------------------------------------------------------------------------


class SoftTargets:
    """Index of the coverage maps written by make_soft_targets.py."""

    def __init__(self, cache_dir: Path):
        path = Path(cache_dir) / "soft_index.json"
        if not path.exists():
            raise SystemExit(f"{path} not found - run: python make_soft_targets.py --cache-dir {cache_dir}")
        self.index = json.loads(path.read_text())
        self.meta = self.index.pop("_meta", {})

    def entry(self, case):
        e = self.index.get(f"{case.modality}/{case.case_id}")
        if e is None or not self.path(case).exists():
            raise SystemExit(f"no coverage map for {case.modality}/{case.case_id} - run make_soft_targets.py")
        return e

    @staticmethod
    def path(case) -> Path:
        return Path(case.msk_path).with_name(f"{case.case_id}_soft.npy")


class ClickV2Dataset(_MemmapPicklingMixin, Dataset):
    """Kidney slices (2.5D) + simulated clicks, one per kidney, with coverage (or binary) targets.

    Item: img (C, S, S), y (1, S, S) clicked kidneys in [0, 1], clicks (MAX_CLICKS, 2) (row, col),
          valid (MAX_CLICKS,), modality id. Every click is on a kidney (the oracle never misses).
    With crop < S (e.g. 256 px crops of a 512 px native-resolution cache) the item is a random
    crop x crop window around one of the clicks; see _crop."""

    _mmap_attrs = ("imgs", "msks", "softs")

    def __init__(self, cases, soft: Optional[SoftTargets], context: int, side_gap: int, min_area: int,
                 one_click_p: float, uniform_click_p: float, click_margin: float, crop: int = 0):
        self.cases = list(cases)
        self.context, self.side_gap, self.min_area = context, side_gap, min_area
        self.one_click_p, self.uniform_click_p, self.click_margin = one_click_p, uniform_click_p, click_margin
        self.crop = int(crop or 0)
        self.use_soft = soft is not None
        self.z0 = [int(soft.entry(c)["z0"]) if soft else 0 for c in self.cases]
        self.soft_paths = [str(soft.path(c)) if soft else None for c in self.cases]
        self._open()
        self.items, self.modality = [], []
        for ci, c in enumerate(self.cases):
            if self.use_soft:
                s = self.softs[ci]
                if len(s) == 0:
                    continue
                px = (np.asarray(s).reshape(len(s), -1) >= 128).sum(1)
                zs = np.where(px >= min_area)[0] + self.z0[ci]
            else:
                m = self.msks[ci]
                zs = np.where(np.asarray(m.reshape(m.shape[0], -1).sum(1)) >= min_area)[0]
            self.items += [(ci, int(z)) for z in zs]
            self.modality += [c.modality] * len(zs)
        self.is_pos = [True] * len(self.items)

    def _open(self):
        self.imgs = [np.load(c.img_path, mmap_mode="r") for c in self.cases]
        self.msks = [np.load(c.msk_path, mmap_mode="r") for c in self.cases]
        self.softs = [np.load(p, mmap_mode="r") if p else None for p in self.soft_paths]

    def __len__(self):
        return len(self.items)

    def sampling_weights(self, mri_frac: float) -> torch.Tensor:
        mods = np.asarray(self.modality)
        w = np.zeros(len(mods), np.float64)
        present = [m for m in ("CT", "MRI") if (mods == m).any()]
        share = {"CT": 1 - mri_frac, "MRI": mri_frac} if len(present) == 2 else {present[0]: 1.0}
        for m in present:
            w[mods == m] = share[m] / (mods == m).sum()
        return torch.from_numpy(w)

    def target(self, ci: int, z: int) -> np.ndarray:
        if self.use_soft:
            k = z - self.z0[ci]
            s = self.softs[ci]
            if 0 <= k < len(s):
                return np.asarray(s[k], np.float32) / 255.0
            return np.zeros(self.imgs[ci].shape[1:], np.float32)
        return np.asarray(self.msks[ci][z], np.float32)

    def __getitem__(self, i):
        ci, z = self.items[i]
        rng = np.random.default_rng(np.random.randint(1 << 31))  # worker-seeded (seed_worker)
        img = stack_context(self.imgs[ci], z, self.context).astype(np.float32) / 255.0
        y = self.target(ci, z)
        lab, areas = kidney_instances(y >= 0.5, self.side_gap)
        kid = [k for k in range(1, len(areas)) if areas[k] >= self.min_area]
        if not kid:  # every piece is tiny: click the largest one anyway
            kid = [int(np.argmax(areas[1:])) + 1]
        chosen = list(kid)
        if len(chosen) == 2 and rng.random() < self.one_click_p:
            chosen = [chosen[int(rng.integers(2))]]
        if len(chosen) == int(lab.max()):
            tgt = y
        else:  # only some kidneys clicked: keep the coverage in their territory (incl. the soft fringe)
            tgt = y * np.isin(territory(lab), chosen)
        pts = np.zeros((MAX_CLICKS, 2), np.float32)
        valid = np.zeros(MAX_CLICKS, np.float32)
        order = rng.permutation(len(chosen))
        kid_of = [chosen[k] for k in order[:MAX_CLICKS]]
        for j, k in enumerate(kid_of):
            pts[j] = sample_click(lab == k, rng, self.uniform_click_p, self.click_margin)
            valid[j] = 1.0
        if 0 < self.crop < img.shape[-1]:
            img, tgt, pts, valid = self._crop(img, tgt, pts, valid, lab, kid_of, rng)
        return (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(tgt.astype(np.float32))[None],
                torch.from_numpy(pts), torch.from_numpy(valid), MODALITY_ID[self.cases[ci].modality])

    def _crop(self, img, tgt, pts, valid, lab, kid_of, rng, p_all: float = 0.7):
        """crop x crop window placed uniformly among those that keep the clicks >= crop/8 px from the
        window edge: all clicks when they fit (with probability p_all, as at test time both kidneys
        are clicked), otherwise one randomly chosen click. A click that falls outside the window is
        dropped together with its kidney's territory, as in one-click training: the model segments
        clicked kidneys only."""
        s, h, w = self.crop, img.shape[-2], img.shape[-1]
        m = s // 8
        on = [j for j in range(len(kid_of)) if valid[j] > 0]
        keep = on if len(on) > 1 and rng.random() < p_all else [on[int(rng.integers(len(on)))]]
        rs, cs = pts[keep, 0], pts[keep, 1]
        if rs.max() - rs.min() > s - 2 * m - 2 or cs.max() - cs.min() > s - 2 * m - 2:
            keep = [keep[int(rng.integers(len(keep)))]]  # the clicks do not fit in one window
            rs, cs = pts[keep, 0], pts[keep, 1]

        def start(x_lo, x_hi, n):
            lo = max(0, min(n - s, math.ceil(x_hi - s + 1 + m)))
            hi = max(lo, min(n - s, math.floor(x_lo - m)))
            return int(rng.integers(lo, hi + 1))

        r0, c0 = start(rs.min(), rs.max(), h), start(cs.min(), cs.max(), w)
        terr = None
        for j in on:
            rr = min(max(math.floor(float(pts[j, 0]) + 0.5), 0), h - 1)
            cc = min(max(math.floor(float(pts[j, 1]) + 0.5), 0), w - 1)
            if r0 <= rr < r0 + s and c0 <= cc < c0 + s:
                pts[j] -= (r0, c0)
                continue
            if terr is None:
                terr = territory(lab)
            tgt = tgt * (terr != kid_of[j])
            pts[j], valid[j] = 0.0, 0.0
        return img[:, r0:r0 + s, c0:c0 + s], tgt[r0:r0 + s, c0:c0 + s], pts, valid


# ---------------------------------------------------------------------------
# Augmentation (image slices, target, clicks warped together; target stays fractional)
# ---------------------------------------------------------------------------


@torch.no_grad()
def augment_v2(img, y, pts, valid, soft: bool = True, p_spatial=0.8, rot_deg=15.0, scale=1.35, shift=0.08,
               flip_p=0.5, p_gamma=0.5, p_contrast=0.5, p_noise=0.3):
    """img (B, C, S, S), y (B, 1, S, S), clicks (B, K, 2) (row, col). A sample stays un-warped if
    a click would leave the image or its kidney."""
    b, _, h, w = img.shape
    dev = img.device
    theta = _affine(b, dev, rot_deg, scale, shift, flip_p)
    keep = torch.rand(b, device=dev) >= p_spatial
    theta[keep] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev)
    grid = F.affine_grid(theta, (b, 1, h, w), align_corners=False)
    img2 = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y2 = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if not soft:
        y2 = (y2 > 0.5).float()
    p_in = torch.stack([(2 * pts[..., 1] + 1) / w - 1, (2 * pts[..., 0] + 1) / h - 1], -1)
    A, bv = theta[:, None, :, :2], theta[:, None, :, 2]
    p_out = torch.linalg.solve(A.expand(-1, pts.shape[1], -1, -1), (p_in - bv).unsqueeze(-1)).squeeze(-1)
    pts2 = torch.stack([((p_out[..., 1] + 1) * h - 1) / 2, ((p_out[..., 0] + 1) * w - 1) / 2], -1)
    ri, cj = pts2[..., 0].round().long(), pts2[..., 1].round().long()
    inside = (ri >= 0) & (ri < h) & (cj >= 0) & (cj < w)
    bi = torch.arange(b, device=dev)[:, None].expand_as(ri)
    on_y = y2[bi, 0, ri.clamp(0, h - 1), cj.clamp(0, w - 1)] >= 0.5
    ok = ((inside & on_y) | (valid < 0.5)).all(dim=1)
    sel = ok.view(-1, 1, 1, 1)
    img, y = torch.where(sel, img2, img), torch.where(sel, y2, y)
    pts = torch.where(ok[:, None, None], pts2, pts)

    shape = (b, 1, 1, 1)
    g = torch.exp((torch.rand(shape, device=dev) * 2 - 1) * math.log(1.5))
    use = (torch.rand(shape, device=dev) < p_gamma).float()
    img = img.clamp(0, 1) ** (use * g + (1 - use))
    use = (torch.rand(shape, device=dev) < p_contrast).float()
    mult = 1 + (torch.rand(shape, device=dev) * 2 - 1) * 0.25 * use
    add = (torch.rand(shape, device=dev) * 2 - 1) * 0.1 * use
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    img = (img - mean) * mult + mean + add
    use = (torch.rand(shape, device=dev) < p_noise).float()
    img = (img + torch.randn_like(img) * torch.rand(shape, device=dev) * 0.05 * use).clamp(0, 1)
    return img, y, pts


@torch.no_grad()
def augment_contrast(img, is_mri, p_curve=0.5, p_bias=0.3, p_lowres=0.25, ct_scale=0.2, n_points=6):
    """train_point_prompt_large.augment_contrast for C-slice inputs: one random intensity curve,
    bias field and low-resolution simulation per sample, applied to all of its slices."""
    b, c, h, w = img.shape
    dev = img.device
    scale = torch.where(is_mri, 1.0, ct_scale).to(dev)

    def coin(p):
        return (torch.rand(b, device=dev) < p * scale).view(b, 1, 1, 1)

    x = img.clamp(0, 1)
    ys = torch.rand(b, n_points, device=dev)
    ys[:, 0] = torch.rand(b, device=dev) * 0.1
    pos = x * (n_points - 1)
    i0 = pos.floor().clamp(0, n_points - 2).long()
    frac = pos - i0
    yb = ys.view(b, 1, 1, 1, n_points).expand(b, c, h, w, n_points)
    y0 = yb.gather(-1, i0.unsqueeze(-1)).squeeze(-1)
    y1 = yb.gather(-1, (i0 + 1).unsqueeze(-1)).squeeze(-1)
    x = torch.where(coin(p_curve), y0 + (y1 - y0) * frac, x)
    field = F.interpolate(torch.randn(b, 1, 4, 4, device=dev), size=(h, w), mode="bicubic", align_corners=False)
    field = field / field.flatten(1).abs().amax(1).clamp_min(1e-6).view(b, 1, 1, 1)
    x = torch.where(coin(p_bias), (x * torch.exp(0.3 * field)).clamp(0, 1), x)
    f = float(np.random.uniform(1.0, 2.0))
    small = F.interpolate(x, scale_factor=1 / f, mode="bilinear", align_corners=False, antialias=True)
    lowres = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    x = torch.where(coin(p_lowres), lowres, x)
    return x.clamp(0, 1)


def seg_loss(logit, y, dice: str = "slice", smooth: float = 1.0):
    """BCE + soft Dice; both accept fractional (coverage) targets."""
    logit = logit.float()
    p = torch.sigmoid(logit)
    if dice == "slice":
        inter = (p * y).flatten(1).sum(1)
        den = (p + y).flatten(1).sum(1)
        d = (1 - (2 * inter + smooth) / (den + smooth)).mean()
    else:
        d = 1 - (2 * (p * y).sum() + smooth) / ((p + y).sum() + smooth)
    return F.binary_cross_entropy_with_logits(logit, y) + d


# ---------------------------------------------------------------------------
# Evaluation with the benchmark protocol: per-volume Dice at native resolution
# ---------------------------------------------------------------------------


class NativeGT:
    """Native ground truth of one volume along the cache slicing axis, kept bit-packed in RAM."""

    def __init__(self, case):
        gt = to_slices(load_native_gt(case), case.axis)  # (D, h, w)
        fg = np.where(gt.reshape(len(gt), -1).any(1))[0]
        self.shape = gt.shape
        self.total = int(gt.sum())
        self.z0 = int(fg.min()) if fg.size else 0
        slab = gt[self.z0:int(fg.max()) + 1] if fg.size else gt[:0]
        self.n = len(slab)
        self.bits = np.packbits(slab.ravel())

    def slices(self, zs: Sequence[int]) -> np.ndarray:
        """(len(zs), h, w) bool native GT of cache slices zs."""
        h, w = self.shape[1:]
        slab = np.unpackbits(self.bits)[: self.n * h * w].reshape(self.n, h, w).astype(bool)
        out = np.zeros((len(zs), h, w), bool)
        for i, z in enumerate(zs):
            k = int(z) - self.z0
            if 0 <= k < self.n:
                out[i] = slab[k]
        return out


def oracle_items(msk: np.ndarray, side_gap: int, min_area: int, mode: str = "centre", rng=None):
    """Benchmark oracle (benchmark_click_models.py): one click per kidney piece >= min_area px on every
    slice whose CACHE mask has kidney. Returns [(z, [(row, col), ...]), ...]."""
    items = []
    for z in np.where(msk.reshape(len(msk), -1).any(1))[0]:
        lab, areas = kidney_instances(np.asarray(msk[z]) > 0, side_gap)
        kid = [k for k in range(1, len(areas)) if areas[k] >= min_area]
        if not kid:
            continue
        cl = [centre_click(lab == k) if mode == "centre" else sample_click(lab == k, rng, 1.0, 1.0) for k in kid]
        items.append((int(z), cl[:MAX_CLICKS]))
    return items


@torch.no_grad()
def predict_items(net, vol: np.ndarray, items, context: int, sigma: float, device, amp: str, batch: int = 32):
    """Probabilities (len(items), S, S) of the clicked slices."""
    out = []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        x = torch.from_numpy(np.stack([stack_context(vol, z, context) for z, _ in chunk])).to(device).float() / 255.0
        pts = torch.zeros(len(chunk), MAX_CLICKS, 2, device=device)
        val = torch.zeros(len(chunk), MAX_CLICKS, device=device)
        for i, (_, cl) in enumerate(chunk):
            for j, rc in enumerate(cl):
                pts[i, j] = torch.tensor(rc, device=device)
                val[i, j] = 1.0
        with autocast_ctx(device, amp):
            logit = main_logit(net(make_input(x, pts, val, sigma)))
        out.append(torch.sigmoid(logit.float())[:, 0].cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + vol.shape[1:], np.float32)


@torch.no_grad()
def native_overlap(prob: np.ndarray, zs: Sequence[int], case, gt: NativeGT, device, threshold: float = 0.5):
    """Grid probabilities of slices zs -> native masks (bilinear, as multimodal_seg.inference.to_native)
    -> (TP, predicted voxels). The prediction is empty on every other slice."""
    if len(zs) == 0:
        return 0, 0
    h, w = case.slice_hw
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    g_all = gt.slices(zs)
    tp = pv = 0
    for s in range(0, len(zs), 16):
        t = torch.from_numpy(np.ascontiguousarray(prob[s:s + 16], np.float32)).to(device)[:, None]
        t = F.interpolate(t, size=(p, p), mode="bilinear", align_corners=False)[:, 0, ph:ph + h, pw:pw + w]
        pred = t >= threshold
        g = torch.from_numpy(g_all[s:s + 16]).to(device)
        tp += int((pred & g).sum())
        pv += int(pred.sum())
    return tp, pv


def evaluate_native(net, cases, gts: Dict[str, NativeGT], cfg: dict, device, amp: str, zsmooth: bool = False,
                    mode: str = "centre", seed: int = 0, rows: Optional[list] = None, batch: int = 32) -> dict:
    """Mean per-volume Dice (+ precision / recall / volume ratio) per modality, benchmark protocol."""
    was = net.training
    net.eval()
    rng = np.random.default_rng(seed)
    per: Dict[str, list] = {}
    for c in cases:
        vol = np.load(c.img_path, mmap_mode="r")
        msk = np.load(c.msk_path, mmap_mode="r")
        items = oracle_items(msk, cfg["side_gap"], cfg.get("min_click_area", 4), mode, rng)
        zs = [z for z, _ in items]
        prob = predict_items(net, vol, items, int(cfg.get("context", 0)), cfg["click_sigma"], device, amp, batch)
        if zsmooth:
            prob = zsmooth_stack(prob, zs)
        g = gts[f"{c.modality}/{c.case_id}"]
        tp, pv = native_overlap(prob, zs, c, g, device)
        d = 2 * tp / (pv + g.total) if pv + g.total else 1.0
        r = dict(modality=c.modality, case_id=c.case_id, dice=d, precision=tp / pv if pv else float(g.total == 0),
                 recall=tp / g.total if g.total else 1.0, vol_ratio=pv / max(g.total, 1), gt_voxels=g.total,
                 pred_voxels=pv, clicked_slices=len(zs))
        per.setdefault(c.modality, []).append(r)
        if rows is not None:
            rows.append(r)
    if was:
        net.train()
    out = {}
    for m, rs in per.items():
        out[m] = float(np.mean([r["dice"] for r in rs]))
        out[f"{m}_n"] = len(rs)
        out[f"{m}_precision"] = float(np.mean([r["precision"] for r in rs]))
        out[f"{m}_recall"] = float(np.mean([r["recall"] for r in rs]))
        out[f"{m}_vol_ratio"] = float(np.median([r["vol_ratio"] for r in rs]))
    keys = [m for m in ("CT", "MRI") if m in out]
    out["score"] = float(np.mean([out[m] for m in keys])) if keys else float("nan")
    return out


INFERENCE_VARIANTS = {  # name -> (flip TTA, keep clicked blobs, z-smoothing)
    "raw": (False, False, False),
    "tta": (True, False, False),
    "tta_keep": (True, True, False),
    "tta_zsmooth": (True, False, True),
    "tta_keep_zsmooth": (True, True, True),
}


def evaluate_variants(model, cases, gts, cfg, device, amp, names, rows_of=None, mode="centre", seed=0, batch=32):
    res = {}
    for name in names:
        tta, keep, zs = INFERENCE_VARIANTS[name]
        rows = [] if rows_of is not None else None
        res[name] = evaluate_native(inference_model(model, tta, keep), cases, gts, cfg, device, amp, zsmooth=zs,
                                    mode=mode, seed=seed, rows=rows, batch=batch)
        if rows_of is not None:
            rows_of[name] = rows
        print(f"  [{name:16s}] " + " | ".join(f"{m} {res[name][m]:.4f} (vol x{res[name][m + '_vol_ratio']:.3f})"
                                              for m in ("CT", "MRI") if m in res[name]) +
              f" | score {res[name]['score']:.4f}", flush=True)
    return res


def load_gts(cases) -> Dict[str, NativeGT]:
    t0 = time.time()
    gts = {f"{c.modality}/{c.case_id}": NativeGT(c) for c in cases}
    print(f"  native ground truth of {len(gts)} volumes loaded ({time.time() - t0:.0f}s)")
    return gts


def run_test(model, out: Path, cfg: dict, val_cases, test_cases, device, amp, args):
    best = out / "best.pt"
    if not best.exists():
        print(f"no {best}; skipping the test")
        return None
    st = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"])
    model.to(device).eval()
    names = list(INFERENCE_VARIANTS)
    t0 = time.time()
    # 1. pick the inference setting on the VALIDATION split
    print("\n[val] choosing the inference setting")
    val = evaluate_variants(model, val_cases, load_gts(val_cases), cfg, device, amp, names, batch=args.eval_batch)
    chosen = max(names, key=lambda n: (round(val[n]["score"], 4), -names.index(n)))
    tta, keep, zs = INFERENCE_VARIANTS[chosen]
    cfg["inference"] = dict(tta=tta, keep_clicked=keep, zsmooth=zs, chosen_on="val", variant=chosen)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"  -> {chosen} (written to config.json 'inference')")
    # 2. test every variant (centre clicks) + the chosen one with random clicks
    print("\n[test] axial test volumes, Dice per volume at native resolution")
    gts = load_gts(test_cases)
    rows_of: dict = {}
    test = evaluate_variants(model, test_cases, gts, cfg, device, amp, names, rows_of=rows_of, batch=args.eval_batch)
    rnd = evaluate_native(inference_model(model, tta, keep), test_cases, gts, cfg, device, amp, zsmooth=zs,
                          mode="random", seed=args.seed, batch=args.eval_batch)
    v = dict(test[chosen], inference=chosen, random_clicks=rnd, variants=test, val_variants=val,
             checkpoint_step=int(st.get("step", -1)), n_test_cases={m: test[chosen].get(f"{m}_n") for m in ("CT", "MRI")},
             plane="axial", metric="Dice per volume at native resolution (benchmark_click_models.py protocol)",
             seconds=round(time.time() - t0, 1))
    (out / "test_metrics.json").write_text(json.dumps(v, indent=1))
    with (out / "test_per_case.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_of[chosen][0]))
        wr.writeheader()
        wr.writerows(rows_of[chosen])
    print(f"\n[test] {chosen}: " + " | ".join(f"{m} {v[m]:.4f}" for m in ("CT", "MRI") if m in v) +
          " | random clicks " + " | ".join(f"{m} {rnd[m]:.4f}" for m in ("CT", "MRI") if m in rnd))
    print(f"  wrote {out / 'test_metrics.json'}, {out / 'test_per_case.csv'}")
    return v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="multimodal cache (prepare_multimodal_data.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-only", action="store_true", help="only test <out-dir>/best.pt")
    g = ap.add_argument_group("model")
    g.add_argument("--encoder", default="convnext_tiny", choices=list(ENCODERS))
    g.add_argument("--no-pretrained", action="store_true", help="random encoder init (no ImageNet download)")
    g.add_argument("--context", type=int, default=1, help="slices above / below the clicked slice (2.5D input)")
    g.add_argument("--init-from", default=None, metavar="RUN_DIR",
                   help="start from best.pt of an earlier click run with the same encoder (e.g. "
                        "runs_point/convnext_t_2click_gt) instead of ImageNet; then ~10 k --iters are enough")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("targets")
    g.add_argument("--targets", default="soft", choices=["soft", "binary"],
                   help="soft = coverage maps of make_soft_targets.py (recommended); binary = the old *_msk.npy")
    g.add_argument("--dice", default="slice", choices=["slice", "batch"], help="soft Dice per slice or over the batch")
    g = ap.add_argument_group("clicks (one per kidney); pixel defaults are for a 256 px grid and are scaled "
                                     "to the cache size (512 px: sigma 10, side gap 16, min areas 16)")
    g.add_argument("--click-sigma", type=float, default=None, help="default 5 (256 px grid)")
    g.add_argument("--side-gap", type=int, default=None, help="default 8 (256 px grid)")
    g.add_argument("--min-area", type=int, default=None,
                   help="smallest kidney piece that gets a training click; default 4 px of a 256 px grid, like the "
                        "benchmark oracle")
    g.add_argument("--min-click-area", type=int, default=None,
                   help="oracle clicks in val / test; default 4 px of a 256 px grid (benchmark)")
    g.add_argument("--one-click-p", type=float, default=0.2)
    g.add_argument("--uniform-click-p", type=float, default=0.6)
    g.add_argument("--click-margin", type=float, default=None, help="default 1 px (256 px grid)")
    g = ap.add_argument_group("data / augmentation")
    g.add_argument("--crop", type=int, default=0,
                   help="train on random crop x crop windows around the clicks (multiple of 32), e.g. 256 on a 512 px "
                        "native-resolution cache: same cost per step as 256 px, native detail; val / test use "
                        "whole slices. 0 = whole slices")
    g.add_argument("--train-planes", nargs="+", default=["axial"], choices=list(PLANE_AXIS),
                   help="acquisition planes used for TRAINING (val / test are always axial)")
    g.add_argument("--mri-frac", type=float, default=0.6, help="share of MRI slices in the batches")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--aug-scale", type=float, default=1.35, help="zoom range [1/s, s]")
    g.add_argument("--aug-rot", type=float, default=15.0)
    g.add_argument("--curve-p", type=float, default=0.5)
    g.add_argument("--bias-p", type=float, default=0.3)
    g.add_argument("--lowres-p", type=float, default=0.25)
    g.add_argument("--ct-aug-scale", type=float, default=0.2)
    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=5e-4)
    g.add_argument("--encoder-lr-mult", type=float, default=0.2)
    g.add_argument("--weight-decay", type=float, default=0.05)
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--ema", type=float, default=0.999)
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--val-max-cases", type=int, default=None, help="validate on at most this many volumes per modality")
    g.add_argument("--eval-batch", type=int, default=None,
                   help="slices per forward pass in val / test (default 32 at 256 px, 8 at 512 px)")
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--threads", type=int, default=None)
    g.add_argument("--device", default="auto")
    g.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true")
    return ap.parse_args()


def scale_pixel_defaults(args, img_size: int) -> None:
    """Pixel-unit defaults are for a 256 px grid: scale the unset ones to the cache size so that clicks,
    left / right splitting and the oracle's smallest clicked piece keep their physical size."""
    f = img_size / 256.0
    for name, base, power in (("click_sigma", 5.0, 1), ("click_margin", 1.0, 1), ("side_gap", 8, 1),
                              ("min_area", 4, 2), ("min_click_area", 4, 2)):
        if getattr(args, name) is None:
            v = base * f ** power
            setattr(args, name, max(1, int(round(v))) if isinstance(base, int) else float(v))
    if args.eval_batch is None:
        args.eval_batch = max(1, int(round(32 / f ** 2)))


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

    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    if img_size % 32:
        raise SystemExit(f"cache size {img_size} is not a multiple of 32")
    if args.crop and (args.crop % 32 or args.crop > img_size):
        raise SystemExit(f"--crop {args.crop}: must be a multiple of 32 and <= the cache size {img_size}")
    scale_pixel_defaults(args, img_size)
    all_cases = select(load_index(cache_dir), None, args.modalities)
    axes = {PLANE_AXIS[p] for p in args.train_planes}
    train_cases = [c for c in select(all_cases, "train", None) if c.axis in axes]
    val_cases = [c for c in select(all_cases, "val", None) if c.axis == AXIAL_AXIS]
    test_cases = [c for c in select(all_cases, "test", None) if c.axis == AXIAL_AXIS]
    if args.val_max_cases:
        val_cases = [c for m in args.modalities for c in select(val_cases, None, [m])[:args.val_max_cases]]
    for m in args.modalities:
        print(f"  {m:3s}: train {len(select(train_cases, None, [m]))} ({'/'.join(args.train_planes)}) | val "
              f"{len(select(val_cases, None, [m]))} | test {len(select(test_cases, None, [m]))} (axial)")

    out = Path(args.out_dir)
    cfg_path = out / "config.json"
    if args.eval_only:
        if not cfg_path.exists():
            raise SystemExit(f"--eval-only: {cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        run_test(build_click_model(cfg).to(device), out, cfg, val_cases, test_cases, device, amp, args)
        return

    try:
        model = ClickUNetV2(args.encoder, args.context, pretrained=not args.no_pretrained).to(device)
    except Exception as e:  # typically: no internet for the ImageNet weights
        raise SystemExit(f"could not build {args.encoder} with ImageNet weights ({e}); retry online or --no-pretrained")
    if args.init_from:
        print(init_from_run(model, Path(args.init_from)))
    n_params = sum(p.numel() for p in model.parameters())
    out.mkdir(parents=True, exist_ok=True)
    soft = None
    if args.targets == "soft":
        native = all(max(c.slice_hw) == img_size for c in train_cases + val_cases + test_cases)
        if (cache_dir / "soft_index.json").exists() or not native:
            soft = SoftTargets(cache_dir)
        else:  # e.g. the 512 px CT cache: no resampling, so the cache masks ARE the native ground truth
            print(f"{cache_dir}: every slice is at native resolution ({img_size} px), so the cache masks are the exact "
                  f"ground truth and serve as coverage targets (no make_soft_targets.py needed)")
    cfg = dict(vars(args), arch=f"click_unet_v2_{args.encoder}", model_module=MODEL_MODULE, encoder=args.encoder,
               in_ch=2 * args.context + 2, context=args.context, img_size=img_size, model_size=None, model_kwargs={},
               device=str(device), amp=amp, prompt="point", max_clicks=MAX_CLICKS, plane="axial",
               slice_axis=AXIAL_AXIS, params=n_params, pretrained=not args.no_pretrained,
               inference=dict(tta=True, keep_clicked=True, zsmooth=False, chosen_on="default (not yet tested)"),
               input_channels=[f"slices z-{args.context}..z+{args.context}",
                               f"max of one Gaussian per click (sigma {args.click_sigma} px)"],
               click_order="(row, col) on the S x S slice = (canonical x, canonical y) after centre-pad + resize",
               preprocessing=dict(ct_window=meta.get("ct_window"), mri_percentiles=meta.get("mri_percentiles"),
                                  note="multimodal_seg.data.normalize -> square_resize -> uint8, as the cache"),
               display_name=f"Click U-Net v2 ({args.encoder}, 2.5D ±{args.context}, {args.targets} targets"
                            + (f", {img_size} px" if img_size != 256 else "")
                            + (f", {'+'.join(args.modalities)} only" if sorted(args.modalities) != ["CT", "MRI"] else "")
                            + ")",
               family="CNN encoder-decoder, click prompts, trained on ground truth",
               teacher=None, training=f"ground truth only ({args.targets} targets, BCE + {args.dice} Dice), EMA",
               n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
               n_val_cases={m: len(select(val_cases, None, [m])) for m in args.modalities})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    init = (f"from {args.init_from}" if args.init_from else "ImageNet" if not args.no_pretrained else "random init")
    print(f"Click U-Net v2, {args.encoder} ({init}), "
          f"{2 * args.context + 1} slices in: {n_params / 1e6:.1f}M params | {args.targets} targets | device {device} | amp {amp}")

    ds = ClickV2Dataset(train_cases, soft, args.context, args.side_gap, args.min_area, args.one_click_p,
                        args.uniform_click_p, args.click_margin, crop=args.crop)
    w = ds.sampling_weights(args.mri_frac if len(args.modalities) == 2 else 0.5)
    print(f"train kidney slices: {len(ds)} | MRI share of batches "
          f"{args.mri_frac if len(args.modalities) == 2 else float(args.modalities == ['MRI']):.2f} | "
          + (f"{args.crop} px crops of the {img_size} px slices" if 0 < args.crop < img_size else f"{img_size} px slices")
          + f" | click sigma {args.click_sigma:g} px, side gap {args.side_gap}, min area {args.min_area} / "
            f"oracle {args.min_click_area} px")
    print("loading native ground truth of the validation volumes")
    val_gts = load_gts(val_cases)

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
                                     "val_ct_vol_ratio", "val_mri_vol_ratio", "val_score", "elapsed_min"])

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
    for img, y, pts, valid, mod in (loader if n_samples > 0 else []):
        ts = time.time()
        img, y = img.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pts, valid = pts.to(device).float(), valid.to(device).float()
        is_mri = mod.to(device) == MODALITY_ID["MRI"]
        if not args.no_aug:
            img, y, pts = augment_v2(img, y, pts, valid, soft=args.targets == "soft", scale=args.aug_scale,
                                     rot_deg=args.aug_rot)
            img = augment_contrast(img, is_mri, args.curve_p, args.bias_p, args.lowres_p, args.ct_aug_scale)
        x = make_input(img, pts, valid, args.click_sigma)
        with autocast_ctx(device, amp):
            logit = main_logit(model(x))
        loss = seg_loss(logit, y, args.dice)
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
            print(f"step {step}/{args.iters} loss {acc_loss / n:.4f} | MRI {acc_mri / n:.2f} | "
                  f"lr {sched.get_last_lr()[-1]:.2e} {t_train / max(step - start_step, 1):.2f}s/it", flush=True)
        if step % args.val_every == 0 or step == args.iters:
            net = ema.model if ema is not None else model
            tv = time.time()
            v = evaluate_native(net, val_cases, val_gts, cfg, device, amp, batch=args.eval_batch)
            n = max(n_acc, 1)
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, round(acc_loss / n, 5), round(acc_mri / n, 3), sched.get_last_lr()[-1],
                                         round(v.get("CT", float("nan")), 5), round(v.get("MRI", float("nan")), 5),
                                         round(v.get("CT_vol_ratio", float("nan")), 4),
                                         round(v.get("MRI_vol_ratio", float("nan")), 4), round(v["score"], 5),
                                         round(elapsed, 2)])
            print(f"  [val] step {step}: native 3D Dice "
                  + " | ".join(f"{m} {fmt(v, m)} (vol x{v[m + '_vol_ratio']:.3f})" for m in ("CT", "MRI") if m in v)
                  + f" | score {v['score']:.4f} | {time.time() - tv:.0f}s | {elapsed:.1f} min", flush=True)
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

    summary = dict(arch=cfg["arch"], encoder=args.encoder, context=args.context, targets=args.targets,
                   train_planes=args.train_planes, pretrained=not args.no_pretrained, prompt="one click per kidney",
                   plane="axial", training="ground truth only", params=n_params, best_val_score=best,
                   best_step=best_step, iters=args.iters, train_minutes=round(t_train / 60, 2),
                   wall_minutes=round((time.time() - t0) / 60, 2), sec_per_iter=round(t_train / max(step, 1), 4),
                   modalities=args.modalities)
    test = run_test(model, out, cfg, val_cases, test_cases, device, amp, args)
    if test is not None:
        summary["test"] = {name: {m: r.get(m) for m in ("CT", "MRI") if m in r} for name, r in test["variants"].items()}
        summary["test_inference"] = test["inference"]
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
