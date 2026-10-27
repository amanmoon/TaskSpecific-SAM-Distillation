#!/usr/bin/env python3
"""Distillation step 1: save the fine-tuned SAM2 teacher's SOFT kidney masks for the U-Net student.

For every case of the multimodal slice cache (prepare_multimodal_data.py) this runs the teacher on
each kidney slice with one GT box per kidney and stores the merged teacher logits, pixel-aligned
with the cached S x S slices:

    <out>/<MOD>/<case>.npy    float16 (n, S, S) logits for cache slices z0 .. z0+n-1
                              (the case's kidney slice range; everything else = background)
    <out>/<MOD>/<case>.json   z0, n, per-slice teacher-vs-GT Dice, case Dice
    <out>/meta.json, summary.json

Logits (not thresholded masks) are stored so the student can learn the teacher's confidence
and boundary uncertainty; train_distilled_unet.py applies the distillation temperature.

The teacher is prompted with ground-truth boxes, so targets only exist where GT exists (the
train split). Slices outside the stored range are treated as "teacher says background",
which matches the GT there.

Examples
--------
    # 0) once: build the shared CT+MRI cache (if not done already)
    python prepare_multimodal_data.py --size 256 --out ../data/multimodal_cache_256 \
        --ct-test-pool train_0001-train_0050 --mri-test-pool s0001-s0050

    # 1) teacher soft masks for the training split
    python export_teacher_masks.py --cache-dir ../data/multimodal_cache_256 \
        --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best --out ../data/teacher_masks_256 \
        --norm-config ../data/teacher_norm.json

    # two GPUs in parallel (same --out; each process takes every 2nd case)
    CUDA_VISIBLE_DEVICES=0 python export_teacher_masks.py ... --shard 0 --num-shards 2 &
    CUDA_VISIBLE_DEVICES=1 python export_teacher_masks.py ... --shard 1 --num-shards 2 &

Interrupted runs resume automatically (finished cases are skipped).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from distillation.targets import TeacherStore
from distillation.teacher import (FILL_LOGIT, LOGIT_CLIP, CaseSlicer, SAM2Teacher, add_data_args, add_norm_args,
                                  dice_np, kidney_boxes, norm_from_args, resolve_device, shard_cases,
                                  to_cache_res)
from multimodal_seg.data import load_cache_meta, load_index, select


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="multimodal cache (prepare_multimodal_data.py)")
    ap.add_argument("--teacher", default="../phase2_finetune/checkpoints/sam2_ct_mri/best", help="fine-tuned SAM2 (save_pretrained dir)")
    ap.add_argument("--out", default=None, help="default: ../data/teacher_masks_<S>")
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val", "test"],
                    help="which cache splits to export (training only needs 'train'; add 'val' for QA)")
    ap.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    ap.add_argument("--source", choices=["raw", "cache"], default="raw",
                    help="raw: re-read NIfTI at native resolution (recommended); cache: upsample cached slices")
    add_data_args(ap)
    add_norm_args(ap)
    g = ap.add_argument_group("prompts")
    g.add_argument("--min-area", type=int, default=32,
                   help="min kidney-component area (pixels at teacher resolution) that gets a box")
    g.add_argument("--max-prompts", type=int, default=4, help="max boxes per slice (largest components first)")
    g.add_argument("--box-pad", type=int, default=2, help="box padding in pixels (finetune_sam.py used 2)")
    ap.add_argument("--batch-size", type=int, default=8, help="slices per teacher forward pass")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-cases", type=int, default=None, help="debug: stop after this many cases")
    ap.add_argument("--overwrite", action="store_true", help="recompute cases that already exist")
    return ap.parse_args()


@torch.no_grad()
def export_case(cc, teacher, slicer, cache_msk, size, args):
    """Returns (logits float16 (n, S, S), info dict)."""
    z0, z1 = int(cc.fg_slices[0]), int(cc.fg_slices[1])
    n = max(z1 - z0 + 1, 0)
    out = np.full((n, size, size), FILL_LOGIT, dtype=np.float16)
    prompted = np.zeros(n, dtype=bool)
    sdice = np.full(n, -1.0, dtype=np.float32)
    n_boxes = 0
    zs_all = list(range(z0, z1 + 1))
    for s in range(0, n, args.batch_size):
        zs = zs_all[s:s + args.batch_size]
        inst = slicer.instances(zs, teacher.size)
        boxes = [kidney_boxes([m[i] for m in inst], args.min_area, args.max_prompts, args.box_pad)
                 for i in range(len(zs))]
        keep = [i for i, b in enumerate(boxes) if b]
        if not keep:
            continue
        img = slicer.images([zs[i] for i in keep], teacher.size)
        emb = teacher.encode(teacher.pixel_values(img))
        low = teacher.decode(emb, [boxes[i] for i in keep])
        logit = to_cache_res(low, size).cpu().numpy()
        for j, i in enumerate(keep):
            out[s + i] = logit[j].astype(np.float16)
            prompted[s + i] = True
            n_boxes += len(boxes[i])
    # QA against the cached GT (same S x S grid the student is trained on)
    gt = np.asarray(cache_msk[z0:z1 + 1]) > 0 if n else np.zeros((0, size, size), bool)
    pred = out.astype(np.float32) > 0
    for i in range(n):
        if prompted[i]:
            sdice[i] = dice_np(pred[i], gt[i])
    info = dict(z0=z0, n=n, n_prompted=int(prompted.sum()), n_boxes=int(n_boxes),
                n_gt_slices=int(gt.reshape(n, -1).any(1).sum()) if n else 0,
                case_dice=round(dice_np(pred, gt), 5) if n else None,
                prompted=prompted.astype(np.uint8).tolist(), slice_dice=[round(float(d), 4) for d in sdice])
    return out, info


def main():
    args = get_args()
    device = resolve_device(args.device)
    meta_c = load_cache_meta(Path(args.cache_dir))
    size = int(meta_c["size"])
    cases = [c for c in select(load_index(Path(args.cache_dir)), None, args.modalities) if c.split in args.splits]
    cases = shard_cases(sorted(cases, key=lambda c: (c.modality, c.case_id)), args.shard, args.num_shards)
    out_dir = Path(args.out or f"../data/teacher_masks_{size}")
    norm = norm_from_args(args)

    store = TeacherStore(out_dir, kind="masks")
    todo = [c for c in cases if args.overwrite or not store.done(c)]
    print(f"{len(cases)} cases in splits {args.splits} (shard {args.shard}/{args.num_shards}); "
          f"{len(cases) - len(todo)} already exported, {len(todo)} to do")
    if args.max_cases:
        todo = todo[:args.max_cases]
    if not todo:
        print("Nothing to do.")
        print(store.write_summary() if store.root.exists() else "")
        return

    print(f"Loading teacher {args.teacher} on {device}")
    teacher = SAM2Teacher(args.teacher, device, args.amp)
    print(f"  {teacher.info.params_M}M params | input {teacher.size}px | low-res mask {teacher.info.low_res}px "
          f"| amp {teacher.amp}")
    print(f"  input normalisation ({args.source}): {norm.describe() if args.source == 'raw' else 'cache (as stored)'}")
    store.init(dict(cache_dir=str(Path(args.cache_dir).resolve()), size=size, teacher=str(args.teacher),
                    teacher_params_M=teacher.info.params_M, teacher_input=teacher.size, source=args.source,
                    norm=norm.to_dict() if args.source == "raw" else "cache", logit_clip=LOGIT_CLIP,
                    fill_logit=FILL_LOGIT, min_area=args.min_area, max_prompts=args.max_prompts,
                    box_pad=args.box_pad, prompt="GT box per kidney component, max-merged"),
               overwrite=args.overwrite, check_keys=("size", "teacher", "source", "norm", "min_area", "box_pad"))

    t_all = time.time()
    n_slices = 0
    for k, cc in enumerate(todo, 1):
        t0 = time.time()
        try:
            slicer = CaseSlicer(cc, args.source, norm, Path(args.data_root), args.ct_root, args.mri_root)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[{k}/{len(todo)}] {cc.modality} {cc.case_id}: SKIPPED - {exc}", flush=True)
            continue
        arr, info = export_case(cc, teacher, slicer, np.load(cc.msk_path, mmap_mode="r"), size, args)
        info["seconds"] = round(time.time() - t0, 1)
        store.save(cc, arr, info)
        n_slices += info["n_prompted"]
        rate = n_slices / max(time.time() - t_all, 1e-6)
        print(f"[{k}/{len(todo)}] {cc.modality} {cc.case_id} ({cc.split}): {info['n_prompted']}/{info['n']} slices "
              f"prompted, {info['n_boxes']} boxes, teacher Dice vs GT {info['case_dice']} | {info['seconds']}s "
              f"| {rate:.1f} slices/s", flush=True)
        del slicer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summ = store.write_summary()
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min -> {out_dir}")
    for mod, row in summ["per_modality"].items():
        print(f"  {mod}: {row}")


if __name__ == "__main__":
    main()
