#!/usr/bin/env python3
"""Test the fine-tuned SAM2 kidney model on the held-out cases in ../data/.

Protocol (same as the teacher was validated with)
-------------------------------------------------
* Cases come from the multimodal cache index (default split: test), so the test set is
  exactly the one the distilled students are benchmarked on. Images and GT are re-read
  from the raw NIfTI files under ../data/ (CT: AbdomenCT-1K, MRI: TotalSegmentator-MRI).
* Each volume is reoriented to RAS, sliced along its acquisition axis, centre-padded to a
  square and resized to SAM2's 1024 x 1024 input (phase3_distillation/distillation/teacher.py geometry).
* SAM2 is promptable, so it needs prompts: one box per kidney component, taken from the
  ground truth of that slice ("oracle box" prompting). Slices without kidney get no prompt
  and are predicted as background. Per-kidney logits are merged with a pixel-wise max.
* The 256 x 256 low-res logits are mapped back to the native slice grid and the volume is
  scored against the native-resolution GT: Dice, IoU, precision, recall, HD95, ASSD (mm),
  plus the mean 2D Dice over prompted slices.

Outputs (in --out)
------------------
    per_case.csv     one row per case
    summary.json     mean / median / std per modality (and per slice plane for MRI)
    SUMMARY.md       readable table + worst cases
    previews/*.png   image | GT | prediction | error overlay for a few cases
    preds/*.nii.gz   predicted masks in the input's original orientation (--save-nifti)

Examples (run from inside phase2_finetune/)
--------
    # full test split, both modalities
    python test_sam2.py --checkpoint checkpoints/sam2_ct_mri/best

    # quick check: 5 cases per modality
    python test_sam2.py --max-cases 5 --out results/sam2_test_quick

    # zero-shot baseline on the same cases, for comparison
    python test_sam2.py --checkpoint facebook/sam2.1-hiera-large --out results/sam2_zeroshot_test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# the SAM2 teacher wrapper and the CT/MRI data code live in phase3_distillation/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3_distillation"))

from distillation.teacher import (CaseSlicer, SAM2Teacher, TeacherNorm, add_data_args, find_raw_case,
                                  kidney_boxes, norm_from_args, resolve_device)
from multimodal_seg.data import from_slices, load_index, unsquare_resize
from multimodal_seg.metrics import all_metrics, keep_largest_components

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


# ---------------------------------------------------------------------------
# Inference on one case
# ---------------------------------------------------------------------------


def dice2d(pred: np.ndarray, gt: np.ndarray) -> float:
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(pred, gt).sum() / s)


@torch.no_grad()
def predict_case(teacher: SAM2Teacher, slicer: CaseSlicer, args):
    """Returns (pred (D,h,w) bool, gt (D,h,w) bool, list of prompted z, per-slice Dice, n_prompts)."""
    gt = np.zeros(slicer.img.shape, dtype=bool)
    for m in slicer.inst:
        gt |= np.asarray(m) > 0
    d, h, w = gt.shape
    pred = np.zeros((d, h, w), dtype=bool)

    zs_fg = np.where(gt.reshape(d, -1).any(1))[0].tolist()
    zs, boxes, n_prompts = [], [], 0
    # prompts are computed per slice at the model's input resolution
    for s in range(0, len(zs_fg), args.batch_size):
        chunk = zs_fg[s:s + args.batch_size]
        inst = slicer.instances(chunk, teacher.size)
        for i, z in enumerate(chunk):
            b = kidney_boxes([m[i] for m in inst], args.min_area, args.max_prompts, args.box_pad)
            if b:
                zs.append(z)
                boxes.append(b)
                n_prompts += len(b)

    slice_dice = []
    for s in range(0, len(zs), args.batch_size):
        chunk, bx = zs[s:s + args.batch_size], boxes[s:s + args.batch_size]
        emb = teacher.encode(teacher.pixel_values(slicer.images(chunk, teacher.size)))
        low = teacher.decode(emb, bx).cpu().numpy()                     # (B, 256, 256) logits
        native = unsquare_resize(low, h, w) > 0                          # back to the native slice grid
        for i, z in enumerate(chunk):
            pred[z] = native[i]
            slice_dice.append(dice2d(native[i], gt[z]))
    return pred, gt, zs, slice_dice, n_prompts


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def save_preview(slicer: CaseSlicer, pred: np.ndarray, gt: np.ndarray, title: str, path: Path):
    from PIL import Image, ImageDraw

    areas = gt.reshape(gt.shape[0], -1).sum(1)
    z = int(areas.argmax())
    img = np.asarray(slicer.img[z], np.float32)
    img = img * slicer.scale if slicer.scale != 1.0 else img
    base = np.repeat((np.clip(img, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1)

    def over(b, m, color, a=0.45):
        o = b.astype(np.float32).copy()
        o[m] = (1 - a) * o[m] + a * np.asarray(color, np.float32)
        return o.astype(np.uint8)

    g, p = gt[z], pred[z]
    err = over(over(over(base, g & p, (240, 220, 0)), g & ~p, (0, 220, 0)), p & ~g, (230, 30, 30))
    panels = [base, over(base, g, (0, 220, 0)), over(base, p, (60, 140, 255)), err]
    titles = ["image", "GT", "SAM2 prediction", "TP yellow / FN green / FP red"]
    h, w = base.shape[:2]
    scale = 384 / max(h, w)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new("RGB", (4 * sw + 30, sh + 40), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"{title} | slice {z} | slice Dice {dice2d(p, g):.3f}", fill=(255, 255, 255))
    for k, (pan, t) in enumerate(zip(panels, titles)):
        canvas.paste(Image.fromarray(pan).resize((sw, sh), Image.NEAREST), (k * (sw + 10), 40))
        draw.text((k * (sw + 10) + 2, 22), t, fill=(220, 220, 220))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def save_nifti(pred_slices: np.ndarray, axis: int, image_path: str, out_path: Path):
    """Write the prediction in the original image's voxel order / affine."""
    import nibabel as nib

    orig = nib.load(image_path)
    canon = nib.as_closest_canonical(orig)
    mask = from_slices(pred_slices.astype(np.uint8), axis)
    tr = nib.orientations.ornt_transform(nib.io_orientation(canon.affine), nib.io_orientation(orig.affine))
    mask = nib.orientations.apply_orientation(mask, tr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = orig.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(mask, orig.affine, hdr), str(out_path))


def stats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], np.float64)
    if v.size == 0:
        return None
    return dict(mean=round(float(v.mean()), 4), median=round(float(np.median(v)), 4),
                std=round(float(v.std()), 4), min=round(float(v.min()), 4), n=int(v.size))


def summarize(rows, args, teacher, norm, out: Path):
    metrics = ["dice", "iou", "precision", "recall", "hd95", "assd", "slice_dice_mean"]
    groups = {}
    for r in rows:
        groups.setdefault(f"{r['modality']} (all)", []).append(r)
        if r["modality"] == "MRI":
            groups.setdefault(f"MRI ({r['plane']})", []).append(r)
    groups["ALL"] = rows
    summary = {g: {m: stats([r[m] for r in rs]) for m in metrics} for g, rs in groups.items()}
    meta = dict(checkpoint=args.checkpoint, split=args.split, prompt="GT box per kidney component",
                normalisation=norm.describe(), postprocess=args.postprocess, input_size=teacher.size,
                params_M=teacher.info.params_M, n_cases=len(rows), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, groups=summary), indent=1))

    def f(s, k="mean"):
        return "-" if s is None else f"{s[k]:.4f}"

    lines = ["# SAM2 test results", "",
             f"Checkpoint: `{args.checkpoint}` ({teacher.info.params_M}M params)  ",
             f"Split: `{args.split}` | prompts: GT box per kidney | normalisation: {norm.describe()}  ",
             f"Post-processing (keep 2 largest components): {args.postprocess}", "",
             "| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = sorted(groups, key=lambda g: (g == "ALL", g))
    for g in order:
        s = summary[g]
        lines.append(f"| {g} | {len(groups[g])} | {f(s['dice'])} | {f(s['dice'], 'median')} | {f(s['iou'])} "
                     f"| {f(s['precision'])} | {f(s['recall'])} | {f(s['hd95'])} | {f(s['assd'])} "
                     f"| {f(s['slice_dice_mean'])} |")
    worst = sorted(rows, key=lambda r: r["dice"])[:10]
    lines += ["", "## Lowest Dice", "", "| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |",
              "|---|---|---|---:|---:|---:|"]
    lines += [f"| {r['modality']} | {r['case_id']} | {r['plane']} | {r['dice']:.4f} | {r['hd95']:.2f} "
              f"| {r['prompted_slices']} |" for r in worst]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="checkpoints/sam2_ct_mri/best",
                    help="fine-tuned folder (save_pretrained) or a HF id for a zero-shot baseline")
    ap.add_argument("--cache-dir", default="../data/multimodal_cache_256",
                    help="cache whose index.json defines the splits")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    ap.add_argument("--max-cases", type=int, default=None, help="per modality (for a quick run)")
    ap.add_argument("--cases", nargs="+", default=None, help="only these case ids")
    ap.add_argument("--out", default="results/sam2_test")
    ap.add_argument("--batch-size", type=int, default=8, help="slices per forward pass")
    ap.add_argument("--min-area", type=int, default=32, help="min kidney component area (px @1024) to prompt")
    ap.add_argument("--max-prompts", type=int, default=4, help="max boxes per slice")
    ap.add_argument("--box-pad", type=int, default=2)
    ap.add_argument("--postprocess", action="store_true", help="keep the two largest 3D components")
    ap.add_argument("--n-preview", type=int, default=3, help="preview PNGs per modality (worst / median / best)")
    ap.add_argument("--save-nifti", action="store_true", help="write predicted masks to <out>/preds")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    add_data_args(ap)
    g = ap.add_argument_group("input normalisation")
    g.add_argument("--norm-config", default="../data/teacher_norm.json",
                   help="JSON from `check_teacher_outputs.py probe` (ignored if missing)")
    g.add_argument("--ct-window", nargs=2, type=float, default=[-150.0, 250.0])
    g.add_argument("--mri-norm", choices=["percentile", "window", "minmax"], default="percentile")
    g.add_argument("--mri-window", nargs=2, type=float, default=[-150.0, 250.0])
    g.add_argument("--mri-pct", nargs=2, type=float, default=[0.5, 99.5])
    args = ap.parse_args()

    if args.norm_config and not Path(args.norm_config).exists():
        print(f"note: {args.norm_config} not found, using the --ct-window / --mri-* flags")
        args.norm_config = None
    norm: TeacherNorm = norm_from_args(args)

    cases = [c for c in load_index(Path(args.cache_dir))
             if c.split == args.split and c.modality in args.modalities and c.fg_voxels > 0]
    if args.cases:
        cases = [c for c in cases if c.case_id in set(args.cases)]
    if args.max_cases:
        cases = [c for m in args.modalities for c in [x for x in cases if x.modality == m][:args.max_cases]]
    if not cases:
        raise SystemExit("no cases selected")

    device = resolve_device(args.device)
    teacher = SAM2Teacher(args.checkpoint, device, args.amp)
    print(f"SAM2 {args.checkpoint} ({teacher.info.params_M}M) on {device} | amp {teacher.amp}")
    print(f"{len(cases)} {args.split} cases | {norm.describe()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fields = ["modality", "case_id", "plane", "dice", "iou", "precision", "recall", "hd95", "assd",
              "slice_dice_mean", "prompted_slices", "gt_slices", "n_prompts", "gt_voxels", "pred_voxels",
              "seconds"]
    csv_fh = (out / "per_case.csv").open("w", newline="")
    writer = csv.DictWriter(csv_fh, fieldnames=fields)
    writer.writeheader()

    pbar = tqdm(cases, desc="cases")
    for cc in pbar:
        t0 = time.time()
        try:
            slicer = CaseSlicer(cc, "raw", norm, Path(args.data_root), args.ct_root, args.mri_root)
        except (FileNotFoundError, ValueError) as exc:
            tqdm.write(f"skip {cc.modality} {cc.case_id}: {exc}")
            continue
        pred, gt, zs, sd, n_prompts = predict_case(teacher, slicer, args)
        if args.postprocess:
            pred = keep_largest_components(pred)
        if device.type == "cuda":
            torch.cuda.synchronize()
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
        csv_fh.flush()
        if args.save_nifti:
            raw = find_raw_case(cc, Path(args.data_root), args.ct_root, args.mri_root)
            save_nifti(pred, cc.axis, raw["image"], out / "preds" / f"{cc.modality}_{cc.case_id}.nii.gz")
        pbar.set_postfix(dice=f"{row['dice']:.3f}", mean=f"{np.mean([r['dice'] for r in rows]):.3f}")
        del slicer, pred, gt
    csv_fh.close()

    if not rows:
        raise SystemExit("no case could be evaluated - check --data-root")

    # previews: worst / median / best per modality (re-run those few cases)
    if args.n_preview > 0:
        by_id = {(c.modality, c.case_id): c for c in cases}
        for mod in args.modalities:
            rs = sorted([r for r in rows if r["modality"] == mod], key=lambda r: r["dice"])
            if not rs:
                continue
            idx = np.unique(np.linspace(0, len(rs) - 1, min(args.n_preview, len(rs))).round().astype(int))
            for i in idx:
                r = rs[i]
                cc = by_id[(mod, r["case_id"])]
                slicer = CaseSlicer(cc, "raw", norm, Path(args.data_root), args.ct_root, args.mri_root)
                pred, gt, *_ = predict_case(teacher, slicer, args)
                if args.postprocess:
                    pred = keep_largest_components(pred)
                save_preview(slicer, pred, gt, f"{mod} {r['case_id']} ({r['plane']}) case Dice {r['dice']:.3f}",
                             out / "previews" / f"{mod}_{r['case_id']}.png")

    lines = summarize(rows, args, teacher, norm, out)
    print("\n" + "\n".join(lines[:16]))
    print(f"\nwrote {out / 'per_case.csv'}, {out / 'summary.json'}, {out / 'SUMMARY.md'}"
          + (f", previews in {out / 'previews'}" if args.n_preview else ""))


if __name__ == "__main__":
    main()
