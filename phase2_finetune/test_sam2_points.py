#!/usr/bin/env python3
"""Test SAM2 (fine-tuned teacher or zero-shot) with ONE POINT PER KIDNEY instead of a box.

The report lists "a fine-tuned 1-point evaluation" and zero-shot SAM2 on the same test scans as
open. This is also the fair baseline for the click-prompted students (runs_point/*): they get
exactly the same prompt - one click per kidney on every kidney slice.

Protocol: identical to test_sam2.py (raw NIfTI -> RAS -> acquisition-plane slices -> 1024 px,
oracle prompts on every ground-truth kidney slice, slices without kidney predicted as background,
per-kidney logits max-merged, 3D metrics at native resolution), except for the prompt:

  * the kidney pixels of each slice are split into at most two kidneys (left / right) with the
    same rule as the click students (distill_point_prompt.kidney_instances, gap scaled to 1024 px)
  * each kidney gets one positive point at its centre (the pixel farthest from its border);
    --points-per-kidney N adds N-1 random interior points (the teacher was trained with 3)
  * --multimask: SAM's three candidate masks, keeping the one with the highest predicted IoU (the
    usual single-point setting for zero-shot SAM). The fine-tuned teacher was trained with one
    output mask (multimask_output=False), so leave it off for the teacher.

Outputs in --out: per_case.csv (same columns as test_sam2.py), summary.json, SUMMARY.md, previews/.

Examples (from phase2_finetune/)
--------
    # fine-tuned teacher, 1 point per kidney, full test split
    python test_sam2_points.py --checkpoint checkpoints/sam2_ct_mri/best --out results/sam2_teacher_1point

    # zero-shot SAM2.1-L, 1 point per kidney (best of 3 masks)
    python test_sam2_points.py --checkpoint facebook/sam2.1-hiera-large --multimask --out results/sam2_zeroshot_1point

    # teacher with 3 points per kidney (its training prompt)
    python test_sam2_points.py --points-per-kidney 3 --out results/sam2_teacher_3point
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import test_sam2 as base  # also puts phase3_distillation/ on sys.path
from distill_point_prompt import centre_click, kidney_instances, sample_click
from distillation.teacher import (FILL_LOGIT, CaseSlicer, SAM2Teacher, add_data_args, autocast, find_raw_case,
                                  norm_from_args, resolve_device)
from multimodal_seg.data import load_index, unsquare_resize
from multimodal_seg.metrics import all_metrics, keep_largest_components

PLANE = base.PLANE


def kidney_points(merged: np.ndarray, side_gap: int, min_area: int, n_points: int, rng):
    """One list of (x, y) points per kidney of a 2D mask (SAM input coordinates)."""
    lab, areas = kidney_instances(merged, side_gap)
    out = []
    for k in range(1, len(areas)):
        if areas[k] < min_area:
            continue
        region = lab == k
        pts = [centre_click(region)] + [sample_click(region, rng, 1.0, 2.0) for _ in range(n_points - 1)]
        out.append([[float(c), float(r)] for r, c in pts])  # (row, col) -> (x, y)
    return out


@torch.no_grad()
def decode_points(teacher: SAM2Teacher, emb, points, multimask: bool) -> torch.Tensor:
    """points[i] = list of kidneys, each a list of (x, y) points, for image i (may be empty).
    Returns merged low-res logits (B, L, L); FILL_LOGIT where no prompt. Kidneys are padded per
    batch by repeating an image's first kidney, which leaves the pixel-wise max unchanged."""
    b = emb[-1].shape[0]
    low = teacher.info.low_res
    out = torch.full((b, low, low), FILL_LOGIT, device=teacher.device, dtype=torch.float32)
    idx = [i for i, p in enumerate(points) if p]
    if not idx:
        return out
    k = max(len(points[i]) for i in idx)
    pts = torch.tensor([points[i] + [points[i][0]] * (k - len(points[i])) for i in idx],
                       dtype=torch.float32, device=teacher.device)  # (n, k, n_points, 2)
    labels = torch.ones(pts.shape[:3], dtype=torch.long, device=teacher.device)
    sel = torch.tensor(idx, device=teacher.device)
    with autocast(teacher.device, teacher.amp):
        res = teacher.model(image_embeddings=[e.index_select(0, sel) for e in emb], input_points=pts,
                            input_labels=labels, multimask_output=multimask)
    masks = res.pred_masks.float()  # (n, k, m, L', L')
    if multimask and masks.shape[2] > 1:
        best = res.iou_scores.float().argmax(-1)  # (n, k)
        masks = masks.gather(2, best[:, :, None, None, None].expand(-1, -1, 1, *masks.shape[-2:]))
    logits = masks[:, :, 0].amax(dim=1)
    if logits.shape[-1] != low:
        logits = F.interpolate(logits[:, None], size=(low, low), mode="bilinear", align_corners=False)[:, 0]
    out[sel] = logits
    return out


@torch.no_grad()
def predict_case(teacher: SAM2Teacher, slicer: CaseSlicer, args, rng):
    """Same as test_sam2.predict_case, with one point per kidney instead of boxes."""
    gt = np.zeros(slicer.img.shape, dtype=bool)
    for m in slicer.inst:
        gt |= np.asarray(m) > 0
    d, h, w = gt.shape
    pred = np.zeros((d, h, w), dtype=bool)
    zs_fg = np.where(gt.reshape(d, -1).any(1))[0].tolist()
    scale = teacher.size / 256.0  # the click students' rule is defined on the 256 px cache grid
    zs, points, n_prompts = [], [], 0
    for s in range(0, len(zs_fg), args.batch_size):
        chunk = zs_fg[s:s + args.batch_size]
        inst = slicer.instances(chunk, teacher.size)
        for i, z in enumerate(chunk):
            merged = np.zeros(inst[0][i].shape, bool)
            for m in inst:
                merged |= m[i] > 0
            p = kidney_points(merged, int(round(args.side_gap * scale)), int(round(args.min_area * scale ** 2)),
                              args.points_per_kidney, rng)
            if p:
                zs.append(z)
                points.append(p)
                n_prompts += len(p)
    slice_dice = []
    for s in range(0, len(zs), args.batch_size):
        chunk, pt = zs[s:s + args.batch_size], points[s:s + args.batch_size]
        emb = teacher.encode(teacher.pixel_values(slicer.images(chunk, teacher.size)))
        low = decode_points(teacher, emb, pt, args.multimask).cpu().numpy()
        native = unsquare_resize(low, h, w) > 0
        for i, z in enumerate(chunk):
            pred[z] = native[i]
            slice_dice.append(base.dice2d(native[i], gt[z]))
    return pred, gt, zs, slice_dice, n_prompts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/sam2_ct_mri/best",
                    help="fine-tuned folder (save_pretrained) or a HF id for a zero-shot baseline")
    ap.add_argument("--cache-dir", default="../data/multimodal_cache_256", help="cache whose index.json defines the splits")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    ap.add_argument("--axial-only", action="store_true", help="only axially acquired volumes (like the click students)")
    ap.add_argument("--max-cases", type=int, default=None, help="per modality (for a quick run)")
    ap.add_argument("--cases", nargs="+", default=None, help="only these case ids")
    ap.add_argument("--out", default="results/sam2_test_1point")
    ap.add_argument("--batch-size", type=int, default=8, help="slices per forward pass")
    ap.add_argument("--points-per-kidney", type=int, default=1)
    ap.add_argument("--multimask", action="store_true", help="best of SAM's 3 masks by predicted IoU (zero-shot)")
    ap.add_argument("--side-gap", type=int, default=8, help="kidney grouping gap, px on the 256 grid (as the students)")
    ap.add_argument("--min-area", type=int, default=4, help="smallest kidney that gets a point, px on the 256 grid")
    ap.add_argument("--postprocess", action="store_true", help="keep the two largest 3D components")
    ap.add_argument("--n-preview", type=int, default=3)
    ap.add_argument("--save-nifti", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    add_data_args(ap)
    g = ap.add_argument_group("input normalisation (as test_sam2.py)")
    g.add_argument("--norm-config", default="../data/teacher_norm.json")
    g.add_argument("--ct-window", nargs=2, type=float, default=[-150.0, 250.0])
    g.add_argument("--mri-norm", choices=["percentile", "window", "minmax"], default="percentile")
    g.add_argument("--mri-window", nargs=2, type=float, default=[-150.0, 250.0])
    g.add_argument("--mri-pct", nargs=2, type=float, default=[0.5, 99.5])
    args = ap.parse_args()

    if args.norm_config and not Path(args.norm_config).exists():
        print(f"note: {args.norm_config} not found, using the --ct-window / --mri-* flags")
        args.norm_config = None
    norm = norm_from_args(args)
    cases = [c for c in load_index(Path(args.cache_dir))
             if c.split == args.split and c.modality in args.modalities and c.fg_voxels > 0]
    if args.axial_only:
        cases = [c for c in cases if c.axis == 2]
    if args.cases:
        cases = [c for c in cases if c.case_id in set(args.cases)]
    if args.max_cases:
        cases = [c for m in args.modalities for c in [x for x in cases if x.modality == m][:args.max_cases]]
    if not cases:
        raise SystemExit("no cases selected")

    device = resolve_device(args.device)
    teacher = SAM2Teacher(args.checkpoint, device, args.amp)
    prompt = f"{args.points_per_kidney} GT point(s) per kidney" + (" (best of 3 masks)" if args.multimask else "")
    print(f"SAM2 {args.checkpoint} ({teacher.info.params_M}M) on {device} | amp {teacher.amp} | {prompt}")
    print(f"{len(cases)} {args.split} cases | {norm.describe()}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fields = ["modality", "case_id", "plane", "dice", "iou", "precision", "recall", "hd95", "assd",
              "slice_dice_mean", "prompted_slices", "gt_slices", "n_prompts", "gt_voxels", "pred_voxels", "seconds"]
    rows = []
    with (out / "per_case.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        pbar = tqdm(cases, desc="cases")
        for cc in pbar:
            t0 = time.time()
            try:
                slicer = CaseSlicer(cc, "raw", norm, Path(args.data_root), args.ct_root, args.mri_root)
            except (FileNotFoundError, ValueError) as exc:
                tqdm.write(f"skip {cc.modality} {cc.case_id}: {exc}")
                continue
            pred, gt, zs, sd, n_prompts = predict_case(teacher, slicer, args, rng)
            if args.postprocess:
                pred = keep_largest_components(pred)
            m = all_metrics(pred, gt, cc.spacing_slices())
            row = dict(modality=cc.modality, case_id=cc.case_id, plane=PLANE.get(cc.axis, cc.axis),
                       dice=round(m["dice"], 5), iou=round(m["iou"], 5), precision=round(m["precision"], 5),
                       recall=round(m["recall"], 5), hd95=round(m["hd95"], 3), assd=round(m["assd"], 3),
                       slice_dice_mean=round(float(np.mean(sd)), 5) if sd else None,
                       prompted_slices=len(zs), gt_slices=int(gt.reshape(gt.shape[0], -1).any(1).sum()),
                       n_prompts=n_prompts, gt_voxels=m["gt_voxels"], pred_voxels=m["pred_voxels"],
                       seconds=round(time.time() - t0, 1))
            rows.append(row)
            writer.writerow(row)
            fh.flush()
            if args.save_nifti:
                raw = find_raw_case(cc, Path(args.data_root), args.ct_root, args.mri_root)
                base.save_nifti(pred, cc.axis, raw["image"], out / "preds" / f"{cc.modality}_{cc.case_id}.nii.gz")
            pbar.set_postfix(dice=f"{row['dice']:.3f}", mean=f"{np.mean([r['dice'] for r in rows]):.3f}")
    if not rows:
        raise SystemExit("no case could be evaluated - check --data-root")

    if args.n_preview > 0:
        by_id = {(c.modality, c.case_id): c for c in cases}
        for mod in args.modalities:
            rs = sorted([r for r in rows if r["modality"] == mod], key=lambda r: r["dice"])
            for i in np.unique(np.linspace(0, len(rs) - 1, min(args.n_preview, len(rs))).round().astype(int)) if rs else []:
                r = rs[i]
                slicer = CaseSlicer(by_id[(mod, r["case_id"])], "raw", norm, Path(args.data_root), args.ct_root,
                                    args.mri_root)
                pred, gt, *_ = predict_case(teacher, slicer, args, np.random.default_rng(args.seed))
                base.save_preview(slicer, pred, gt, f"{mod} {r['case_id']} ({r['plane']}) case Dice {r['dice']:.3f}",
                                  out / "previews" / f"{mod}_{r['case_id']}.png")

    lines = base.summarize(rows, args, teacher, norm, out)
    # test_sam2.summarize describes box prompts; fix the prompt description in its outputs
    md = (out / "SUMMARY.md").read_text().replace("prompts: GT box per kidney", f"prompts: {prompt}")
    (out / "SUMMARY.md").write_text(md.replace("# SAM2 test results", "# SAM2 test results (point prompts)"))
    js = json.loads((out / "summary.json").read_text())
    js["meta"]["prompt"] = prompt
    js["meta"]["multimask"] = args.multimask
    (out / "summary.json").write_text(json.dumps(js, indent=1))
    print("\n" + "\n".join(lines[:16]).replace("GT box per kidney", prompt))
    print(f"\nwrote {out / 'per_case.csv'}, {out / 'summary.json'}, {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
