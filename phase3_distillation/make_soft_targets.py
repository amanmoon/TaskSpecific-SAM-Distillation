#!/usr/bin/env python3
"""Unbiased, pixel-aligned training targets for the S x S slice cache: kidney COVERAGE maps.

Why
---
prepare_multimodal_data.py stores the training mask <case>_msk.npy as
    native mask -> centre-pad -> area-downsample to S x S -> threshold >= 0.5
which has two problems that cap the click models below 98 % Dice no matter how good they are:

  1. dilation: a grid pixel that is exactly half kidney counts as kidney (>= 0.5), so the masks
     are ~3 % larger than the native ground truth (CT +2.7 %, MRI +3.1 % volume). A model that
     reproduces these masks PERFECTLY scores only CT 0.978 / MRI 0.977 Dice at native
     resolution (benchmark protocol), and the trained models really are ~3 % too large
     (convnext_t_2click_gt: precision 0.951 < recall 0.976 on CT).
  2. misalignment: slices that are <= S px are UP-sampled with torch 'nearest', which picks
     src = floor(dst * in / out) and is offset by up to one pixel from the bilinear
     (align_corners=False) grid used for the IMAGE. On those MRI cases the mask is shifted
     against the image by ~0.5 px on average.

This script writes, for every cached case, the fraction of every S x S grid pixel covered by
kidney (0..255 = 0..100 %), computed from the native ground truth (<case>_gt.npz, already in the
cache) with exactly the image's geometry (centre-pad, then area averaging when shrinking /
bilinear when enlarging). Trained against these maps (BCE + soft Dice accept fractional targets)
a model learns calibrated partial-volume probabilities, and the benchmark's to_native()
(bilinear + threshold 0.5) then gives unbiased boundaries: a perfect model scores CT 0.993 /
MRI 0.992 instead of 0.978 / 0.977.

No raw NIfTI files are needed. Output (next to the cache files):
    <cache>/<MOD>/<case>_soft.npy   uint8 (n, S, S): slices z0 .. z0+n-1 of the cache volume
    <cache>/soft_index.json         {"MOD/case": {"z0": .., "n": .., "binary_ceiling": .., "soft_ceiling": ..}}

    python make_soft_targets.py --cache-dir ../data/multimodal_cache_256            # all cases
    python make_soft_targets.py --cache-dir ../data/multimodal_cache_256 --check    # + ceilings per split

Disk: only slices that contain kidney are stored (~1/3 of the size of the *_msk.npy files).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from multimodal_seg.data import load_index, load_native_gt, to_slices, unsquare_resize

SOFT_VERSION = 1


def coverage_maps(native_slices: np.ndarray, size: int, chunk: int = 32) -> np.ndarray:
    """(D, H, W) bool native mask slices -> (D, S, S) float32 kidney coverage in [0, 1], with the same
    geometry as square_resize() for images (centre-pad to a square; area mode when shrinking,
    bilinear align_corners=False when enlarging)."""
    d, h, w = native_slices.shape
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    out = np.empty((d, size, size), np.float32)
    for s in range(0, d, chunk):
        t = torch.from_numpy(np.ascontiguousarray(native_slices[s:s + chunk], dtype=np.float32))[:, None]
        t = F.pad(t, (pw, p - w - pw, ph, p - h - ph))
        if p > size:
            t = F.interpolate(t, size=(size, size), mode="area")
        elif p < size:
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        out[s:s + chunk] = t[:, 0].numpy()
    return np.clip(out, 0.0, 1.0)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int(np.logical_and(a, b).sum()) / s


def native_from_grid(prob: np.ndarray, case, z0: int) -> np.ndarray:
    """Grid probabilities of slices z0.. -> native boolean slices (same as multimodal_seg.inference.to_native)."""
    h, w = case.slice_hw
    return unsquare_resize(prob, h, w) >= 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--check", action="store_true",
                    help="also report the Dice a perfect model would reach with the old binary masks vs the new maps")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    meta = json.loads((cache / "index.json").read_text())
    size = int(meta["size"])
    index_path = cache / "soft_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() and not args.overwrite else {}
    index.setdefault("_meta", dict(version=SOFT_VERSION, size=size, dtype="uint8 coverage x 255",
                                   note="slices z0..z0+n-1 of the cache volume; others have no kidney"))
    cases = [c for c in load_index(cache) if c.split in args.splits]
    print(f"{len(cases)} cases, grid {size} px")
    t0 = time.time()
    stats = {}
    for i, c in enumerate(cases, 1):
        key = f"{c.modality}/{c.case_id}"
        out_path = Path(c.msk_path).with_name(f"{c.case_id}_soft.npy")
        if key in index and out_path.exists() and not args.check:
            continue
        if not c.gt_path or not Path(c.gt_path).exists():
            print(f"  skip {key}: no native ground truth ({c.gt_path})")
            continue
        gt = load_native_gt(c)                        # canonical (X, Y, Z) bool
        gs = to_slices(gt, c.axis)                    # (D, H, W) along the cache slicing axis
        fg = np.where(gs.reshape(len(gs), -1).any(1))[0]
        if fg.size == 0:
            z0, n = 0, 0
            soft = np.zeros((0, size, size), np.uint8)
        else:
            z0, z1 = int(fg.min()), int(fg.max())
            n = z1 - z0 + 1
            soft = np.round(coverage_maps(gs[z0:z1 + 1], size) * 255).astype(np.uint8)
        np.save(out_path, soft)
        entry = dict(z0=z0, n=n, split=c.split, axis=c.axis)
        if args.check and n:
            msk = np.load(c.msk_path, mmap_mode="r")
            nat_soft = native_from_grid(soft.astype(np.float32) / 255.0, c, z0)
            nat_bin = native_from_grid(np.asarray(msk[z0:z0 + n], np.float32), c, z0)
            ref = gs[z0:z0 + n]
            # (binary masks outside z0..z1 are ~never non-empty; the slab covers every native kidney slice)
            entry.update(binary_ceiling=round(dice(nat_bin, ref), 5), soft_ceiling=round(dice(nat_soft, ref), 5),
                         binary_volume_ratio=round(float(nat_bin.sum()) / max(int(ref.sum()), 1), 4))
            stats.setdefault((c.modality, c.split), []).append(entry)
        index[key] = entry
        if i % 25 == 0 or i == len(cases):
            print(f"[{i}/{len(cases)}] {key}: {n} kidney slices  ({time.time() - t0:.0f}s)", flush=True)
            index_path.write_text(json.dumps(index, indent=1))
    index_path.write_text(json.dumps(index, indent=1))
    print(f"wrote {index_path}")
    if stats:
        print("\nDice of a PERFECT grid-level model at native resolution (benchmark protocol):")
        print(f"{'modality':8s} {'split':6s} {'n':>4s} {'old binary masks':>17s} {'coverage maps':>14s} {'old volume bias':>16s}")
        for (mod, sp), v in sorted(stats.items()):
            b = np.mean([e["binary_ceiling"] for e in v])
            s = np.mean([e["soft_ceiling"] for e in v])
            r = np.mean([e["binary_volume_ratio"] for e in v])
            print(f"{mod:8s} {sp:6s} {len(v):4d} {b:17.4f} {s:14.4f} {100 * (r - 1):+15.1f}%")


if __name__ == "__main__":
    main()
