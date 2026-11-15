#!/usr/bin/env python3
"""Distil the fine-tuned SAM2 teacher into a small CLICK-PROMPTED kidney segmenter (axial CT + MRI).

    input : ONE axial slice (no 2.5D context) + ONE CLICK PER KIDNEY (up to two: left and right)
    output: the mask of the clicked kidney(s), (1, S, S) logits on the cache grid

ONE checkpoint serves CT and MRI (modality-balanced batches, no modality flag), like the other
students in this folder. Only axial slices are used: cases whose cache slicing axis is axial
(axis 2 of the canonical RAS volume) are kept, coronal / sagittal-acquired MRI is skipped.

Kidneys on a slice
------------------
On an axial slice the left and right kidney lie on opposite sides of the spine, i.e. at different
positions along the slice rows (canonical x, the left-right axis). The kidney pixels of a slice are
split into at most two kidneys: connected components whose row extents overlap or are closer than
--side-gap px belong to the same kidney (pieces of one kidney near its poles / hilum); if more than
two groups remain, the two largest are the kidneys and stray pieces join the nearer one. Slices
near the top or bottom of the kidneys often show only one kidney -> one click.

How the clicks reach the network
--------------------------------
Every click is rendered as a Gaussian (sigma = --click-sigma px, peak 1); the clicks are merged with
a pixel-wise max into ONE heat-map channel (order does not matter, one or two clicks both work) and
stacked with the image -> 2 input channels -> any 2D architecture of multimodal_seg.models.
predict_point_prompt.py uses the same encoding.

Simulated clicks during training
--------------------------------
  * one click inside every kidney of the slice (centre-biased: probability ~ squared distance to
    the kidney border, or uniform with --uniform-click-p; >= --click-margin px from the border)
    -> target = all kidney pixels of the slice
  * with --one-click-p, a two-kidney slice gets a click on only one kidney -> target = that kidney,
    so the student really uses the clicks (and works when a slice shows one kidney)
  * with --neg-click-p a kidney's click is replaced by a click on background (a miss) -> that
    kidney is not in the target; slices without kidney get 1-2 background clicks -> empty target
The augmentation warps image, GT, teacher logits and the clicks together.

Teacher targets
---------------
data/teacher_masks_<S>/ (export_teacher_masks.py) holds the SAM2 teacher's soft logits, pixel
aligned with the cache, prompted with one GT box per kidney and max-merged - i.e. exactly "both
kidneys". When only some kidneys are clicked, the logits are kept in the clicked kidneys'
territory (pixels closer to them than to an unclicked kidney) and set to "certainly background"
elsewhere. The KD term is switched off where the teacher's Dice vs GT for the target is below
--min-teacher-dice. Loss (same terms and defaults as train_distilled_unet.py):

    L = gt_weight * (BCE + Dice)(student, GT)
      + kd_weight * [ T^2 KL(teacher_T || student_T) + kd_dice_weight * softDice(student, teacher) ]

Validation / test (Dice on the S x S cache grid, per kidney slice)
-----------------
  both    one click at the centre of every kidney of the slice (model selection uses this)
  random  --test-random-clicks sets of random interior clicks, one per kidney (test only)
  single  on two-kidney slices, a centre click on one kidney only; target = that kidney (test only)
The best checkpoint (mean CT / MRI val Dice) is evaluated on the test split at the end ->
test_metrics.json, test_per_slice.csv.

Output: <out-dir>/best.pt, last.pt, config.json, history.csv, train_summary.json, test_metrics.json
Keep --out-dir outside runs/ (the examples use runs_point/): demo.py and benchmark_multimodal.py load
every run under runs/ as a prompt-free model and would not know how to feed it clicks.

Examples (from phase3_distillation/)
--------
    # click-prompted U-Net (7.8 M params), CT + MRI, axial
    python distill_point_prompt.py --cache-dir ../data/multimodal_cache_256 \
        --teacher-masks ../data/teacher_masks_256 --out-dir runs_point/unet_2click_kd \
        --iters 40000 --batch-size 32

    # smaller student (1.9 M params)
    python distill_point_prompt.py ... --model-size small --out-dir runs_point/unet_small_2click_kd

    # pure distillation (teacher targets only) / GT only (no-KD baseline)
    python distill_point_prompt.py ... --gt-weight 0 --kd-weight 1 --out-dir runs_point/unet_2click_pure_kd
    python distill_point_prompt.py ... --gt-weight 1 --kd-weight 0 --out-dir runs_point/unet_2click_scratch

    # re-run only the test evaluation of a finished run
    python distill_point_prompt.py --cache-dir ../data/multimodal_cache_256 \
        --out-dir runs_point/unet_2click_kd --eval-only

    # use it: one axial slice of a NIfTI + one voxel per kidney -> kidney mask
    python predict_point_prompt.py --run runs_point/unet_2click_kd --modality CT --input scan.nii.gz \
        --voxel 180 250 45 --voxel 330 250 45 --output kidneys_slice45.nii.gz --png kidneys_slice45.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, WeightedRandomSampler

from distillation.kd import KDSliceDataset, kd_loss
from distillation.targets import TeacherStore
from distillation.teacher import FILL_LOGIT, dice_np
from distillation.trainer import GTLoss
from multimodal_seg.augment import _affine
from multimodal_seg.data import CachedCase, load_cache_meta, load_index, seed_worker, select
from multimodal_seg.inference import autocast_ctx
from multimodal_seg.models import DISPLAY_NAMES, FAMILY, MODEL_2D, build_model, count_params

AXIAL_AXIS = 2   # canonical RAS axis that multimodal_seg.data.choose_slice_axis returns for axial slicing
IN_CH = 2        # image + click heat-map
MAX_CLICKS = 2   # one per kidney
ATTENTION_ARCHS = {"transunet", "segformer", "unet_mhsa", "convnext_unet"}
_EIGHT = np.ones((3, 3), bool)


# ---------------------------------------------------------------------------
# Click encoding (shared with predict_point_prompt.py)
# ---------------------------------------------------------------------------


def click_heatmap(points: torch.Tensor, valid: torch.Tensor, size: int, sigma: float) -> torch.Tensor:
    """points (B, K, 2) = (row, col) in pixels of an S x S slice, valid (B, K) in {0, 1}
    -> (B, 1, S, S): pixel-wise max of one Gaussian (peak 1) per valid click."""
    pts = points.float()
    r = torch.arange(size, device=pts.device, dtype=torch.float32)
    d2 = (r.view(1, 1, -1, 1) - pts[..., 0, None, None]) ** 2 + (r.view(1, 1, 1, -1) - pts[..., 1, None, None]) ** 2
    g = torch.exp(-d2 / (2.0 * sigma * sigma)) * valid.float()[..., None, None]
    return g.amax(dim=1, keepdim=True)


def make_input(img: torch.Tensor, points: torch.Tensor, valid: torch.Tensor, sigma: float) -> torch.Tensor:
    """img (B, 1, S, S) in [0, 1] + clicks (B, K, 2) / valid (B, K) -> network input (B, 2, S, S)."""
    return torch.cat([img, click_heatmap(points, valid, img.shape[-1], sigma).to(img.dtype)], dim=1)


def main_logit(raw) -> torch.Tensor:
    """Model output -> the full-resolution logit map (handles deep-supervision lists)."""
    if isinstance(raw, (list, tuple)):
        if all(o.shape == raw[0].shape for o in raw):
            return torch.stack([o.float() for o in raw]).mean(0)
        return raw[0].float()
    return raw.float()


# ---------------------------------------------------------------------------
# Kidneys and clicks on one axial slice
# ---------------------------------------------------------------------------


def kidney_instances(msk: np.ndarray, side_gap: int, max_kidneys: int = MAX_CLICKS) -> Tuple[np.ndarray, np.ndarray]:
    """Split the kidney pixels of one axial slice into at most `max_kidneys` kidneys (left / right).

    Rows of the slice run along the left-right axis. Connected components whose row extents overlap
    or are closer than `side_gap` px are one kidney; extra groups (if any) join the nearer of the
    two largest. Returns (int32 label map 0..n, areas indexed by label)."""
    msk = np.asarray(msk, bool)
    lab, n = ndimage.label(msk, structure=_EIGHT)
    if n == 0:
        return np.zeros(msk.shape, np.int32), np.zeros(1, np.int64)
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    spans = sorted((sl[0].start, sl[0].stop - 1, i + 1) for i, sl in enumerate(ndimage.find_objects(lab)))
    groups: List[list] = []  # [row_lo, row_hi, [component ids]]
    for lo, hi, i in spans:
        if groups and lo <= groups[-1][1] + side_gap:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append(i)
        else:
            groups.append([lo, hi, [i]])
    if len(groups) > max_kidneys:
        size = [int(areas[g[2]].sum()) for g in groups]
        keep = sorted(int(k) for k in np.argsort(size)[::-1][:max_kidneys])
        mid = [(g[0] + g[1]) / 2 for g in groups]
        for gi in range(len(groups)):
            if gi not in keep:
                near = min(keep, key=lambda k: abs(mid[k] - mid[gi]))
                groups[near][2] += groups[gi][2]
        groups = [groups[k] for k in keep]
    to_kidney = np.zeros(n + 1, np.int32)
    for k, g in enumerate(groups, 1):
        to_kidney[g[2]] = k
    out = to_kidney[lab]
    return out, np.bincount(out.ravel(), minlength=len(groups) + 1)


def territory(lab: np.ndarray) -> np.ndarray:
    """Every pixel -> label of the nearest kidney (a Voronoi partition of the slice)."""
    if lab.max() <= 1:
        return np.full(lab.shape, lab.max(), np.int32)
    _, (ri, ci) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    return lab[ri, ci]


def _interior_distance(region: np.ndarray) -> np.ndarray:
    """Distance of every region pixel to the nearest non-region pixel (the slice edge counts as outside).
    Computed on the region's bounding box only (same result, much faster on a 256 px slice)."""
    d = np.zeros(region.shape, np.float64)
    boxes = ndimage.find_objects(region.astype(np.int8))
    if not boxes or boxes[0] is None:
        return d
    ys, xs = boxes[0]
    d[ys, xs] = ndimage.distance_transform_edt(np.pad(region[ys, xs], 1))[1:-1, 1:-1]
    return d


def centre_click(region: np.ndarray) -> Tuple[float, float]:
    """Deterministic click: the region pixel farthest from its border."""
    d = _interior_distance(region)
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(r), float(c)


def sample_click(region: np.ndarray, rng, uniform_p: float, margin: float) -> Tuple[float, float]:
    """Random click inside `region`: uniform with prob uniform_p, otherwise probability ~ squared
    distance to the border (users click near the middle). Pixels closer than `margin` to the border
    are avoided when the region is thick enough."""
    d = _interior_distance(region)
    cand = d >= margin
    if not cand.any():
        cand = d >= d.max()
    rr, cc = np.nonzero(cand)
    if rng.random() < uniform_p:
        j = int(rng.integers(len(rr)))
    else:
        w = d[rr, cc] ** 2
        j = int(rng.choice(len(rr), p=w / w.sum()))
    return float(rr[j]) + float(rng.uniform(-0.5, 0.5)), float(cc[j]) + float(rng.uniform(-0.5, 0.5))


def sample_negative_click(msk: np.ndarray, img: np.ndarray, rng, margin: float) -> Tuple[float, float]:
    """Click on background: >= margin px away from any kidney, inside the body when possible."""
    far = ndimage.distance_transform_edt(~msk) > margin if msk.any() else np.ones(msk.shape, bool)
    cand = far & (img > 10 / 255.0)
    if not cand.any():
        cand = far if far.any() else ~msk
    rr, cc = np.nonzero(cand)
    j = int(rng.integers(len(rr)))
    return float(rr[j]), float(cc[j])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ClickKDDataset(KDSliceDataset):
    """KDSliceDataset (one slice, no context) + simulated clicks (one per kidney) and click-specific targets.

    Item: img (1, S, S), y (1, S, S) clicked kidneys, t (1, S, S) teacher logits for them, w_kd scalar,
          clicks (MAX_CLICKS, 2) (row, col), valid (MAX_CLICKS,), on_kidney (MAX_CLICKS,), modality id
    """

    def __init__(self, cases, mask_store: TeacherStore, min_teacher_dice: float, side_gap: int, min_area: int,
                 one_click_p: float, neg_click_p: float, uniform_click_p: float, click_margin: float,
                 neg_margin: float):
        super().__init__(cases, 0, mask_store, None, min_teacher_dice)
        self.min_teacher_dice = min_teacher_dice
        self.side_gap, self.min_area = side_gap, min_area
        self.one_click_p, self.neg_click_p = one_click_p, neg_click_p
        self.uniform_click_p, self.click_margin, self.neg_margin = uniform_click_p, click_margin, neg_margin
        self.t_prompted = [np.asarray(i.get("prompted", [1] * i["n"]), bool) if i else None for i in self.t_info]

    def _teacher_prompted(self, ci: int, z: int) -> bool:
        info = self.t_info[ci]
        if info is None or not info["z0"] <= z < info["z0"] + info["n"]:
            return False
        return bool(self.t_prompted[ci][z - info["z0"]])

    def __getitem__(self, i):
        x, _y, t, _w, _f, _wf, mod = super().__getitem__(i)
        ci, z = self.items[i]
        rng = np.random.default_rng(np.random.randint(1 << 31))  # worker-seeded (seed_worker)
        img, msk, tt = x[0].numpy(), _y[0].numpy() > 0.5, t[0].numpy()
        lab, areas = kidney_instances(msk, self.side_gap)
        kidneys = [k for k in range(1, len(areas)) if areas[k] >= self.min_area]
        chosen = list(kidneys)
        if len(chosen) == 2 and rng.random() < self.one_click_p:
            chosen = [chosen[int(rng.integers(2))]]
        hit = [k for k in chosen if rng.random() >= self.neg_click_p]   # the rest become misses
        n_miss = len(chosen) - len(hit) if kidneys else int(rng.integers(1, MAX_CLICKS + 1))

        clicks = [(sample_click(lab == k, rng, self.uniform_click_p, self.click_margin), 1.0) for k in hit]
        clicks += [(sample_negative_click(msk, img, rng, self.neg_margin), 0.0) for _ in range(n_miss)]
        rng.shuffle(clicks)
        pts = np.zeros((MAX_CLICKS, 2), np.float32)
        valid = np.zeros(MAX_CLICKS, np.float32)
        on_kidney = np.zeros(MAX_CLICKS, np.float32)
        for j, ((r, c), on) in enumerate(clicks[:MAX_CLICKS]):
            pts[j], valid[j], on_kidney[j] = (r, c), 1.0, on

        if not hit:  # only misses -> nothing to segment, teacher says background everywhere
            y_out = np.zeros(msk.shape, np.float32)
            t_out = np.full(msk.shape, FILL_LOGIT, np.float32)
            w_out = 1.0
        else:
            tgt = np.isin(lab, hit)
            y_out = tgt.astype(np.float32)
            t_out = (tt if len(hit) == lab.max() else np.where(np.isin(territory(lab), hit), tt, FILL_LOGIT))
            t_out = t_out.astype(np.float32)
            w_out = float(self._teacher_prompted(ci, z) and dice_np(t_out > 0, tgt) >= self.min_teacher_dice)
        return (x, torch.from_numpy(y_out)[None], torch.from_numpy(t_out)[None], torch.tensor(w_out),
                torch.from_numpy(pts), torch.from_numpy(valid), torch.from_numpy(on_kidney), mod)


# ---------------------------------------------------------------------------
# Augmentation: one spatial warp for image, GT, teacher logits AND the clicks
# ---------------------------------------------------------------------------


@torch.no_grad()
def augment_clicks(img, y, t, pts, valid, on_kidney, p_spatial=0.8, rot_deg=15.0, scale=1.2, shift=0.08,
                   flip_p=0.5, p_gamma=0.5, p_contrast=0.5, p_noise=0.3, p_invert=0.0):
    """Same transforms / parameters as distillation.kd.augment_kd (itself = multimodal_seg.augment).
    Clicks are moved with the exact inverse of the sampling grid; a sample is kept un-warped if any
    of its clicks would leave the slice, leave its kidney, or (a miss) land on the target."""
    b, _, h, w = img.shape
    dev = img.device
    theta = _affine(b, dev, rot_deg, scale, shift, flip_p)
    keep = torch.rand(b, device=dev) >= p_spatial
    theta[keep] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev)
    grid = F.affine_grid(theta, img.shape, align_corners=False)

    def warp(v):
        return F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    img2 = warp(img)
    y2 = (warp(y) > 0.5).float()
    t2 = warp(t - FILL_LOGIT) + FILL_LOGIT
    # grid: output (x, y) normalised -> input = A @ out + b, so out = A^-1 (in - b)
    p_in = torch.stack([(2 * pts[..., 1] + 1) / w - 1, (2 * pts[..., 0] + 1) / h - 1], -1)  # (B, K, 2)
    A, bv = theta[:, None, :, :2], theta[:, None, :, 2]
    p_out = torch.linalg.solve(A.expand(-1, pts.shape[1], -1, -1), (p_in - bv).unsqueeze(-1)).squeeze(-1)
    pts2 = torch.stack([((p_out[..., 1] + 1) * h - 1) / 2, ((p_out[..., 0] + 1) * w - 1) / 2], -1)
    ri, cj = pts2[..., 0].round().long(), pts2[..., 1].round().long()
    inside = (ri >= 0) & (ri < h) & (cj >= 0) & (cj < w)
    bi = torch.arange(b, device=dev)[:, None].expand_as(ri)
    on_y = y2[bi, 0, ri.clamp(0, h - 1), cj.clamp(0, w - 1)] > 0.5
    good = inside & torch.where(on_kidney > 0.5, on_y, ~on_y)
    ok = (good | (valid < 0.5)).all(dim=1)
    sel = ok.view(-1, 1, 1, 1)
    img, y, t = torch.where(sel, img2, img), torch.where(sel, y2, y), torch.where(sel, t2, t)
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
    if p_invert > 0:
        inv = (torch.rand(shape, device=dev) < p_invert).float()
        img = inv * (1 - img) + (1 - inv) * img
    return img, y, t, pts


# ---------------------------------------------------------------------------
# Evaluation: one click per kidney on every kidney slice
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model, cases: Sequence[CachedCase], cfg: dict, device, amp: str, slice_stride: int = 1,
             random_clicks: int = 0, single: bool = False, seed: int = 0, batch: int = 64,
             score_modalities=None, rows: Optional[list] = None) -> dict:
    """Mean per-slice Dice of the prediction vs the clicked kidneys (cache grid), per modality.

    both   = a centre click on every kidney of the slice (used for model selection)
    random = `random_clicks` sets of random interior clicks, one per kidney
    single = (if `single`) on two-kidney slices, a centre click on one kidney; target = that kidney
    If `rows` is a list, one dict per evaluated click set is appended to it."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    sigma, side_gap, min_area = cfg["click_sigma"], cfg["side_gap"], cfg["min_area"]
    q_img, q_pts, q_val, q_tgt, q_meta = [], [], [], [], []
    res: List[tuple] = []  # (modality, case_id, kind, dice)

    def flush():
        if not q_img:
            return
        x = torch.from_numpy(np.stack(q_img)).to(device)[:, None].float() / 255.0
        p = torch.from_numpy(np.stack(q_pts)).to(device)
        v = torch.from_numpy(np.stack(q_val)).to(device)
        with autocast_ctx(device, amp):
            logit = main_logit(model(make_input(x, p, v, sigma)))
        pred = (logit[:, 0] >= 0).cpu().numpy()
        for j, meta in enumerate(q_meta):
            d = dice_np(pred[j], q_tgt[j])
            res.append((meta["modality"], meta["case_id"], meta["clicks"], d))
            if rows is not None:
                rows.append(dict(meta, dice=round(d, 5), pred_px=int(pred[j].sum()), target_px=int(q_tgt[j].sum())))
        for q in (q_img, q_pts, q_val, q_tgt, q_meta):
            q.clear()

    def push(slice_u8, clicks, tgt, meta):
        pts = np.zeros((MAX_CLICKS, 2), np.float32)
        val = np.zeros(MAX_CLICKS, np.float32)
        for j, rc in enumerate(clicks):
            pts[j], val[j] = rc, 1.0
        q_img.append(slice_u8), q_pts.append(pts), q_val.append(val), q_tgt.append(tgt)
        q_meta.append(dict(meta, click_rc=";".join(f"{r:.1f},{c:.1f}" for r, c in clicks)))
        if len(q_img) >= batch:
            flush()

    for c in cases:
        vol = np.load(c.img_path, mmap_mode="r")
        msk = np.load(c.msk_path, mmap_mode="r")
        z0, z1 = c.fg_slices
        for z in range(z0, z1 + 1, max(slice_stride, 1)):
            m = np.asarray(msk[z]) > 0
            if not m.any():
                continue
            lab, areas = kidney_instances(m, side_gap)
            kid = [k for k in range(1, len(areas)) if areas[k] >= min_area]
            if not kid:
                continue
            sl = np.asarray(vol[z])
            meta = dict(modality=c.modality, case_id=c.case_id, z=z, n_kidneys=len(kid))
            both = np.isin(lab, kid)
            push(sl, [centre_click(lab == k) for k in kid], both, dict(meta, clicks="both"))
            for _ in range(random_clicks):
                push(sl, [sample_click(lab == k, rng, 1.0, 1.0) for k in kid], both, dict(meta, clicks="random"))
            if single and len(kid) == 2:
                for k in kid:
                    push(sl, [centre_click(lab == k)], lab == k, dict(meta, clicks="single"))
    flush()
    if was_training:
        model.train()

    out: Dict[str, float] = {}
    for mod in sorted({r[0] for r in res}):
        cen = [d for m, _, k, d in res if m == mod and k == "both"]
        out[mod] = float(np.mean(cen))
        out[f"{mod}_n_slices"] = len(cen)
        per_case: Dict[str, list] = {}
        for m, cid, k, d in res:
            if m == mod and k == "both":
                per_case.setdefault(cid, []).append(d)
        out[f"{mod}_case_mean"] = float(np.mean([np.mean(v) for v in per_case.values()]))
        for kind in ("random", "single"):
            vals = [d for m, _, k, d in res if m == mod and k == kind]
            if vals:
                out[f"{mod}_{kind}"] = float(np.mean(vals))
    keys = [m for m in (score_modalities or ("CT", "MRI")) if m in out]
    out["score"] = float(np.mean([out[m] for m in keys])) if keys else float("nan")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="multimodal cache (prepare_multimodal_data.py)")
    ap.add_argument("--teacher-masks", default=None,
                    help="teacher soft-mask store (export_teacher_masks.py); required for training")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-only", action="store_true", help="only evaluate <out-dir>/best.pt on the test split")
    g = ap.add_argument_group("student")
    g.add_argument("--arch", default="unet", choices=MODEL_2D)
    g.add_argument("--model-size", default="base", choices=["small", "base"],
                   help="U-Net base: 7.8 M params, small: 1.9 M (teacher: ~217 M)")
    g.add_argument("--base-width", type=int, default=None, help="override the base width")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("clicks (one per kidney)")
    g.add_argument("--click-sigma", type=float, default=5.0, help="Gaussian click encoding, pixels on the S grid")
    g.add_argument("--side-gap", type=int, default=8,
                   help="kidney pieces whose row (left-right) extents are closer than this (px) are one kidney")
    g.add_argument("--min-area", type=int, default=16, help="smallest kidney cross-section (px on the S grid) to click")
    g.add_argument("--one-click-p", type=float, default=0.2,
                   help="probability that a two-kidney slice gets a click on only one kidney (target = that kidney)")
    g.add_argument("--neg-click-p", type=float, default=0.05,
                   help="probability that a kidney's click misses (lands on background; kidney not in the target)")
    g.add_argument("--uniform-click-p", type=float, default=0.5,
                   help="share of uniform clicks; the rest are centre-biased")
    g.add_argument("--click-margin", type=float, default=2.0, help="training clicks stay this far (px) inside the kidney")
    g.add_argument("--neg-margin", type=float, default=8.0, help="background clicks are this far (px) from any kidney")
    g = ap.add_argument_group("distillation")
    g.add_argument("--gt-weight", type=float, default=0.5)
    g.add_argument("--kd-weight", type=float, default=0.5)
    g.add_argument("--temperature", type=float, default=2.0)
    g.add_argument("--kd-dice-weight", type=float, default=1.0)
    g.add_argument("--min-teacher-dice", type=float, default=0.5,
                   help="no KD where the teacher's Dice vs GT (for the clicked kidneys) is below this")
    g.add_argument("--kd-warmup-frac", type=float, default=0.0)
    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=None, help="default 1e-3 (CNN) / 5e-4 (attention models)")
    g.add_argument("--weight-decay", type=float, default=None, help="default 1e-4 (CNN) / 5e-2 (attention models)")
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--pos-frac", type=float, default=0.9,
                   help="share of sampled slices that contain kidney (the rest get background clicks)")
    g.add_argument("--no-modality-balance", action="store_true")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--aug-invert-p", type=float, default=0.0)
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


def lr_lambda(step, total, warmup):  # same schedule as train_multimodal.py
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))


def fmt(v: dict, key: str) -> str:
    return f"{v[key]:.4f}" if key in v else "  -   "


def run_test(model, out: Path, cfg: dict, test_cases, device, amp, args):
    best = out / "best.pt"
    if not best.exists():
        print(f"no {best}; skipping the test evaluation")
        return None
    st = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(st["model"])
    model.to(device)
    rows: list = []
    t0 = time.time()
    v = evaluate(model, test_cases, cfg, device, amp, slice_stride=1, random_clicks=args.test_random_clicks,
                 single=True, seed=args.seed, rows=rows, score_modalities=args.modalities)
    v = dict(v, checkpoint_step=int(st.get("step", -1)),
             n_test_cases={m: len(select(test_cases, None, [m])) for m in args.modalities}, plane="axial",
             grid=f"{cfg['img_size']} px cache grid", seconds=round(time.time() - t0, 1))
    (out / "test_metrics.json").write_text(json.dumps(v, indent=1))
    if rows:
        with (out / "test_per_slice.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    print("\n[test] axial kidney slices, Dice on the cache grid")
    for m in args.modalities:
        if m in v:
            print(f"  {m:3s}: centre click per kidney {v[m]:.4f} | random clicks {fmt(v, m + '_random')} | "
                  f"one kidney clicked {fmt(v, m + '_single')} | per-case mean {v[m + '_case_mean']:.4f} | "
                  f"{v[m + '_n_slices']} slices")
    print(f"  wrote {out / 'test_metrics.json'}")
    return v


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
    lr = args.lr or (5e-4 if args.arch in ATTENTION_ARCHS else 1e-3)
    wd = args.weight_decay if args.weight_decay is not None else (5e-2 if args.arch in ATTENTION_ARCHS else 1e-4)

    # ---- data: axial cases only ------------------------------------------------------------
    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    all_cases = select(load_index(cache_dir), None, args.modalities)
    cases = [c for c in all_cases if c.axis == AXIAL_AXIS]
    train_cases, val_cases, test_cases = (select(cases, s, None) for s in ("train", "val", "test"))
    print(f"axial cases: {len(cases)} of {len(all_cases)} (skipped {len(all_cases) - len(cases)} coronal / "
          f"sagittal-acquired volumes)")
    for m in args.modalities:
        print(f"  {m:3s}: train {len(select(train_cases, None, [m]))} | val {len(select(val_cases, None, [m]))} "
              f"| test {len(select(test_cases, None, [m]))}")

    # ---- student ---------------------------------------------------------------------------
    out = Path(args.out_dir)
    cfg_path = out / "config.json"
    if args.eval_only:
        if not cfg_path.exists():
            raise SystemExit(f"--eval-only: {cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("max_clicks") != MAX_CLICKS:
            raise SystemExit(f"{out} was trained with an older one-click version of this script")
        for k in ("arch", "model_size", "click_sigma", "side_gap", "min_area"):
            if cfg.get(k) != getattr(args, k):
                print(f"note: using {k}={cfg.get(k)!r} from {cfg_path}")
        model = build_model(cfg["arch"], in_ch=IN_CH, img_size=img_size, size=cfg["model_size"],
                            **cfg.get("model_kwargs", {})).to(device)
        run_test(model, out, cfg, test_cases, device, amp, args)
        return

    if not args.teacher_masks:
        raise SystemExit("--teacher-masks is required for training")
    mstore = TeacherStore(args.teacher_masks)
    mmeta = mstore.meta()
    if mmeta.get("kind") != "masks" or int(mmeta.get("size", -1)) != img_size:
        raise SystemExit(f"{args.teacher_masks}: not a {img_size}px teacher-mask store (run export_teacher_masks.py)")

    model_kwargs = {"base": args.base_width} if args.base_width else {}
    model = build_model(args.arch, in_ch=IN_CH, img_size=img_size, size=args.model_size, **model_kwargs).to(device)
    n_params = count_params(model)
    out.mkdir(parents=True, exist_ok=True)

    cfg = dict(vars(args), arch=args.arch, in_ch=IN_CH, context=0, img_size=img_size, model_size=args.model_size,
               model_kwargs=model_kwargs, device=str(device), amp=amp, lr=lr, weight_decay=wd,
               prompt="point", max_clicks=MAX_CLICKS, plane="axial", slice_axis=AXIAL_AXIS,
               input_channels=["image", f"max of one Gaussian per click (sigma {args.click_sigma} px)"],
               click_order="(row, col) on the S x S slice = (canonical x, canonical y) after centre-pad + resize",
               preprocessing=dict(ct_window=meta.get("ct_window"), mri_percentiles=meta.get("mri_percentiles"),
                                  note="multimodal_seg.data.normalize -> square_resize -> uint8, as the cache"),
               display_name=f"{DISPLAY_NAMES.get(args.arch, args.arch)} (click per kidney, SAM2-distilled)",
               family=f"{FAMILY.get(args.arch, 'CNN')}, click prompts, distilled from SAM2",
               teacher=mmeta.get("teacher"), teacher_params_M=mmeta.get("teacher_params_M"),
               teacher_norm=mmeta.get("norm"),
               distillation=dict(gt_weight=args.gt_weight, kd_weight=args.kd_weight, temperature=args.temperature,
                                 kd_dice_weight=args.kd_dice_weight, min_teacher_dice=args.min_teacher_dice),
               n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
               n_val_cases={m: len(select(val_cases, None, [m])) for m in args.modalities})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    print(f"student {args.arch} ({args.model_size}{', base=' + str(args.base_width) if args.base_width else ''}): "
          f"{n_params / 1e6:.2f}M params | in_ch {IN_CH} (slice + clicks) | teacher "
          f"{mmeta.get('teacher_params_M')}M | device {device} | amp {amp}")

    ds = ClickKDDataset(train_cases, mstore, args.min_teacher_dice, args.side_gap, args.min_area, args.one_click_p,
                        args.neg_click_p, args.uniform_click_p, args.click_margin, args.neg_margin)
    good, tot = ds.kd_coverage()
    print(f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney); teacher targets on {good}/{tot} kidney slices "
          f"({100 * good / max(tot, 1):.1f}%)" + (f"; {ds.n_missing_teacher} train cases without teacher masks "
                                                   f"(GT only)" if ds.n_missing_teacher else ""))
    if good == 0 and args.kd_weight > 0:
        raise SystemExit("No usable teacher targets for the axial train cases - check --teacher-masks.")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.iters, warm))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    gt_crit = GTLoss()

    start_step, best, best_step, t_prev = 0, -1.0, 0, 0.0
    hist_path, last_path = out / "history.csv", out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_step, best, best_step = int(st["step"]), float(st["best"]), int(st["best_step"])
        t_prev = float(st.get("train_seconds", 0.0))
        print(f"Resumed from step {start_step} (best {best:.4f} @ {best_step})")
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["step", "train_loss", "gt_loss", "kd_kl", "kd_dice", "kd_frac",
                                     "kidney_clicks_per_slice", "lr", "val_ct_dice", "val_mri_dice", "val_score",
                                     "elapsed_min"])

    n_samples = max(args.iters - start_step, 0) * args.batch_size
    sampler = WeightedRandomSampler(ds.sampling_weights(args.pos_frac, not args.no_modality_balance),
                                    max(n_samples, 1), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed + start_step))
    loader = DataLoader(ds, args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True,
                        worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0 and n_samples > 0)

    keys = ("loss", "gt", "kl", "dice", "kdfrac", "hits")
    acc = dict.fromkeys(keys, 0.0)
    n_acc = 0
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    for img, y, t, wk, pts, valid, on_kid, _mod in (loader if n_samples > 0 else []):
        ts = time.time()
        img, y, t = (v.to(device, non_blocking=True) for v in (img, y, t))
        wk, pts, valid, on_kid = (v.to(device).float() for v in (wk, pts, valid, on_kid))
        if not args.no_aug:
            img, y, t, pts = augment_clicks(img, y, t, pts, valid, on_kid, p_invert=args.aug_invert_p)
        x = make_input(img, pts, valid, args.click_sigma)
        ramp = min(1.0, (step + 1) / max(args.kd_warmup_frac * args.iters, 1)) if args.kd_warmup_frac > 0 else 1.0
        with autocast_ctx(device, amp):
            raw = model(x)
        main = main_logit(raw)
        l_gt = gt_crit([main], y)
        l_kd, kl, kdd = kd_loss(main, t, wk, args.temperature, args.kd_dice_weight)
        loss = args.gt_weight * l_gt + ramp * args.kd_weight * l_kd
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - ts
        step += 1
        for k, v in zip(keys, (loss, l_gt, kl, kdd, wk.mean(), (on_kid * valid).sum(1).mean())):
            acc[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
        n_acc += 1

        if step % 50 == 0:
            n = max(n_acc, 1)
            print(f"step {step}/{args.iters} loss {acc['loss'] / n:.4f} (gt {acc['gt'] / n:.4f} | kl {acc['kl'] / n:.4f} "
                  f"| kd-dice {acc['dice'] / n:.4f} | kd on {acc['kdfrac'] / n:.2f} | kidney clicks/slice "
                  f"{acc['hits'] / n:.2f}) lr {sched.get_last_lr()[0]:.2e} {t_train / max(step - start_step, 1):.2f}s/it",
                  flush=True)
        if step % args.val_every == 0 or step == args.iters:
            v = evaluate(model, val_cases, cfg, device, amp, slice_stride=args.val_stride,
                         score_modalities=args.modalities)
            n = max(n_acc, 1)
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step] + [round(acc[k] / n, 5) for k in keys] + [
                    sched.get_last_lr()[0], round(v.get("CT", float("nan")), 5), round(v.get("MRI", float("nan")), 5),
                    round(v["score"], 5), round(elapsed, 2)])
            print(f"  [val] step {step}: Dice with a centre click per kidney CT {fmt(v, 'CT')} | MRI {fmt(v, 'MRI')} | "
                  f"score {v['score']:.4f} | {elapsed:.1f} min", flush=True)
            acc, n_acc = dict.fromkeys(keys, 0.0), 0
            if v["score"] > best:
                best, best_step = v["score"], step
                torch.save({"model": model.state_dict(), "step": step, "val": v}, out / "best.pt")
                print(f"  new best {best:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "step": step, "val": v, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": best,
                        "best_step": best_step, "train_seconds": t_train}, last_path)
            model.train()
        if step >= args.iters:
            break

    summary = dict(arch=args.arch, prompt="one click per kidney", plane="axial", params=n_params,
                   teacher_params_M=mmeta.get("teacher_params_M"),
                   compression=round(float(mmeta.get("teacher_params_M") or 0) * 1e6 / n_params, 1),
                   best_val_score=best, best_step=best_step, iters=args.iters, train_minutes=round(t_train / 60, 2),
                   wall_minutes=round((time.time() - t0) / 60, 2), sec_per_iter=round(t_train / max(step, 1), 4),
                   modalities=args.modalities, distillation=cfg["distillation"])
    test = run_test(model, out, cfg, test_cases, device, amp, args)
    if test is not None:
        summary["test"] = {m: {"centre_clicks_dice": test.get(m), "random_clicks_dice": test.get(f"{m}_random"),
                               "one_kidney_clicked_dice": test.get(f"{m}_single")}
                           for m in args.modalities if m in test}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
