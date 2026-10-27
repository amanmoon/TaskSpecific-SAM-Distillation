#!/usr/bin/env python3
"""Distillation step 2 (optional): save SAM2 image-encoder FEATURES for feature-level distillation.

The student U-Net's bottleneck (stride 16) is trained to match the teacher's stride-16 image
embedding (256 channels, 64 x 64 for a 1024 input), average-pooled to the student's bottleneck
grid G = S / 16 (16 x 16 for S = 256). The encoder needs no prompt, so features are available
on kidney AND non-kidney slices; by default the kidney slice range +/- --margin slices is
exported (where the student has to make its hard decisions).

    <out>/<MOD>/<case>.npy    float16 (n, 256, G, G) for cache slices z0 .. z0+n-1
    <out>/<MOD>/<case>.json   z0, n
    <out>/meta.json, summary.json

Disk: 256 * G * G * 2 bytes per slice = 128 KB at S = 256  (about 1 GB per 8 000 slices).
Pass the directory to train_distilled_unet.py with --teacher-features to switch on the
feature loss. Use the same --norm-config / --source as for export_teacher_masks.py.

Example
-------
    python export_teacher_features.py --cache-dir ../data/multimodal_cache_256 \
        --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best --out ../data/teacher_features_256 \
        --norm-config ../data/teacher_norm.json --margin 16
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from distillation.targets import TeacherStore
from distillation.teacher import (CaseSlicer, SAM2Teacher, add_data_args, add_norm_args, norm_from_args,
                                  resolve_device, shard_cases)
from multimodal_seg.data import load_cache_meta, load_index, select


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--teacher", default="../phase2_finetune/checkpoints/sam2_ct_mri/best")
    ap.add_argument("--out", default=None, help="default: ../data/teacher_features_<S>")
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"])
    ap.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    ap.add_argument("--source", choices=["raw", "cache"], default="raw")
    add_data_args(ap)
    add_norm_args(ap)
    ap.add_argument("--margin", type=int, default=16, help="slices exported beyond the kidney range on each side")
    ap.add_argument("--all-slices", action="store_true", help="export every slice of every volume (large!)")
    ap.add_argument("--grid", type=int, default=None, help="feature grid G (default S / 16 = student bottleneck)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


@torch.no_grad()
def export_case(cc, teacher, slicer, grid, args):
    d = slicer.depth
    if args.all_slices or cc.fg_slices[1] < cc.fg_slices[0]:
        z0, z1 = 0, d - 1
    else:
        z0, z1 = max(cc.fg_slices[0] - args.margin, 0), min(cc.fg_slices[1] + args.margin, d - 1)
    zs_all = list(range(z0, z1 + 1))
    out = None
    for s in range(0, len(zs_all), args.batch_size):
        zs = zs_all[s:s + args.batch_size]
        emb = teacher.encode(teacher.pixel_values(slicer.images(zs, teacher.size)))
        f = teacher.embedding_features(emb, grid).cpu().numpy().astype(np.float16)
        if out is None:
            out = np.zeros((len(zs_all),) + f.shape[1:], dtype=np.float16)
        out[s:s + len(zs)] = f
    if out is None:
        out = np.zeros((0, 256, grid, grid), dtype=np.float16)
    ff = out.astype(np.float32)
    info = dict(z0=z0, n=len(zs_all), channels=int(out.shape[1]), grid=grid,
                mean_norm=round(float(np.linalg.norm(ff, axis=1).mean()), 4) if len(zs_all) else None)
    return out, info


def main():
    args = get_args()
    device = resolve_device(args.device)
    meta_c = load_cache_meta(Path(args.cache_dir))
    size = int(meta_c["size"])
    grid = args.grid or size // 16
    cases = [c for c in select(load_index(Path(args.cache_dir)), None, args.modalities) if c.split in args.splits]
    cases = shard_cases(sorted(cases, key=lambda c: (c.modality, c.case_id)), args.shard, args.num_shards)
    out_dir = Path(args.out or f"../data/teacher_features_{size}")
    norm = norm_from_args(args)

    store = TeacherStore(out_dir, kind="features")
    todo = [c for c in cases if args.overwrite or not store.done(c)]
    print(f"{len(cases)} cases (shard {args.shard}/{args.num_shards}); {len(cases) - len(todo)} done, {len(todo)} to do")
    if args.max_cases:
        todo = todo[:args.max_cases]
    if not todo:
        print("Nothing to do.")
        return

    teacher = SAM2Teacher(args.teacher, device, args.amp)
    print(f"Teacher {args.teacher}: {teacher.info.params_M}M params on {device} (amp {teacher.amp}); "
          f"features 256 x {grid} x {grid} per slice")
    store.init(dict(cache_dir=str(Path(args.cache_dir).resolve()), size=size, grid=grid, channels=256,
                    teacher=str(args.teacher), source=args.source,
                    norm=norm.to_dict() if args.source == "raw" else "cache",
                    layer="image_embeddings[-1] (stride 16) minus no_memory_embedding, avg-pooled",
                    margin=None if args.all_slices else args.margin),
               overwrite=args.overwrite, check_keys=("size", "grid", "teacher", "source", "norm"))

    t_all, n_sl = time.time(), 0
    for k, cc in enumerate(todo, 1):
        t0 = time.time()
        try:
            slicer = CaseSlicer(cc, args.source, norm, Path(args.data_root), args.ct_root, args.mri_root)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[{k}/{len(todo)}] {cc.modality} {cc.case_id}: SKIPPED - {exc}", flush=True)
            continue
        arr, info = export_case(cc, teacher, slicer, grid, args)
        info["seconds"] = round(time.time() - t0, 1)
        store.save(cc, arr, info)
        n_sl += info["n"]
        print(f"[{k}/{len(todo)}] {cc.modality} {cc.case_id}: slices {info['z0']}..{info['z0'] + info['n'] - 1} "
              f"({info['n']}) | {info['seconds']}s | {n_sl / max(time.time() - t_all, 1e-6):.1f} slices/s", flush=True)
        del slicer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summ = store.write_summary()
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min -> {out_dir}")
    for mod, row in summ["per_modality"].items():
        print(f"  {mod}: {row}")


if __name__ == "__main__":
    main()
