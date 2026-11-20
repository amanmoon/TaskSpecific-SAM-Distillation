#!/usr/bin/env python3
"""Build the shared CT + MRI slice cache used by train_multimodal.py / benchmark_multimodal.py.

Reads the raw NIfTI files under ../data/ (AbdomenCT-1K + TotalSegmentator-MRI), keeps
only the kidney label(s), normalises intensities per modality, slices along the
acquisition axis, resizes slices to S x S and writes:

    <out>/index.json                      case list, splits, geometry
    <out>/<MOD>/<case>_img.npy            (D, S, S) uint8 image
    <out>/<MOD>/<case>_msk.npy            (D, S, S) uint8 kidney mask
    <out>/<MOD>/<case>_gt.npz             native-resolution GT (bit-packed)

Splits are patient-level and stratified by modality.

Examples
--------
    # full dataset, 256 px (GPU)
    python prepare_multimodal_data.py --size 256 --out ../data/multimodal_cache_256

    # small pilot (what was run on CPU): 50 CT + the 35 MRI subjects with kidneys among s0001-s0050
    python prepare_multimodal_data.py --size 128 --out ../data/multimodal_cache_128 \
        --ct-ids train_0001-train_0050 --mri-ids s0001-s0050 --test-per-modality 10 --val-per-modality 5

    # CT at native resolution (512 px) with exactly the train / val / test split of the 256 px cache
    python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
        --split-from ../data/multimodal_cache_256/index.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from multimodal_seg.data import (choose_slice_axis, discover_ct, discover_mri, load_case_arrays, normalize,
                                 square_resize, to_slices)


def parse_ids(spec):
    """'train_0001-train_0050,train_0100' -> set of ids. Range endpoints share a prefix."""
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part and part.rsplit("-", 1)[0][-1].isdigit():
            a, b = part.split("-") if part.count("-") == 1 else part.rsplit("-", 1)
            pre = a.rstrip("0123456789")
            na, nb = int(a[len(pre):]), int(b[len(pre):])
            width = len(a) - len(pre)
            out |= {f"{pre}{i:0{width}d}" for i in range(na, nb + 1)}
        elif part:
            out.add(part)
    return out


def process(job):
    case, out_dir, size, ct_window = job
    t0 = time.time()
    mod, cid = case["modality"], case["case_id"]
    try:
        data, mask, spacing = load_case_arrays(case)
    except Exception as exc:  # noqa: BLE001
        return dict(case_id=cid, modality=mod, error=str(exc))
    fg = int(mask.sum())
    axis = choose_slice_axis(spacing)
    img = normalize(data, mod, ct_window=ct_window)
    img_s = to_slices(img, axis)
    msk_s = to_slices(mask, axis)
    img_r = np.round(square_resize(img_s, size, False) * 255).astype(np.uint8)
    msk_r = square_resize(msk_s, size, True).astype(np.uint8)
    d = out_dir / mod
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{cid}_img.npy", img_r)
    np.save(d / f"{cid}_msk.npy", msk_r)
    np.savez_compressed(d / f"{cid}_gt.npz", bits=np.packbits(mask.astype(bool).ravel()), shape=np.array(mask.shape))
    fg_z = np.where(msk_s.reshape(msk_s.shape[0], -1).any(1))[0]
    return dict(
        modality=mod, case_id=cid,
        img_path=f"{mod}/{cid}_img.npy", msk_path=f"{mod}/{cid}_msk.npy", gt_path=f"{mod}/{cid}_gt.npz",
        axis=int(axis), canon_shape=[int(s) for s in mask.shape], spacing=[float(s) for s in spacing],
        fg_voxels=fg, n_slices=int(img_r.shape[0]),
        fg_slices=[int(fg_z.min()), int(fg_z.max())] if fg_z.size else [0, -1],
        source=case["image"], seconds=round(time.time() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="../data")
    ap.add_argument("--ct-root", default=None, help="default: <data-root>/CT/AbdomenCT-1K")
    ap.add_argument("--mri-root", default=None,
                    help="default: <data-root>/MRI/TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300")
    ap.add_argument("--out", default="../data/multimodal_cache_256")
    ap.add_argument("--size", type=int, default=256, help="slice size S (multiple of 16)")
    ap.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    ap.add_argument("--ct-subtasks", nargs="+", default=["Subtask1"],
                    help="AbdomenCT-1K subtasks to include (Subtask2 masks may label kidneys differently; check first)")
    ap.add_argument("--ct-window", nargs=2, type=float, default=[-200.0, 300.0])
    ap.add_argument("--ct-ids", default=None, help="restrict CT cases, e.g. train_0001-train_0050")
    ap.add_argument("--mri-ids", default=None, help="restrict MRI subjects, e.g. s0001-s0300")
    ap.add_argument("--max-per-modality", type=int, default=None)
    ap.add_argument("--keep-empty", action="store_true", help="keep volumes without kidney voxels (as train negatives)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-per-modality", type=int, default=None, help="overrides --test-frac")
    ap.add_argument("--val-per-modality", type=int, default=None, help="overrides --val-frac")
    ap.add_argument("--ct-test-pool", default=None,
                    help="draw CT test cases only from these ids (e.g. the SAM2-benchmarked train_0001-train_0050)")
    ap.add_argument("--mri-test-pool", default=None, help="draw MRI test cases only from these ids")
    ap.add_argument("--split-from", default=None, metavar="INDEX_JSON",
                    help="index.json of an existing cache: process only its cases and copy its train / val / test "
                         "split (overrides the split options), e.g. a 512 px cache that matches the 256 px one")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    assert args.size % 16 == 0, "--size must be a multiple of 16"

    root = Path(args.data_root)
    ct_root = Path(args.ct_root) if args.ct_root else root / "CT" / "AbdomenCT-1K"
    mri_root = Path(args.mri_root) if args.mri_root else root / "MRI" / "TotalsegmentatorMRI_dataset_v300" / "Totalsegmentator_dataset_v300"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    if "CT" in args.modalities:
        ct = discover_ct(ct_root, args.ct_subtasks)
        keep = parse_ids(args.ct_ids)
        cases += [c for c in ct if keep is None or c["case_id"] in keep][: args.max_per_modality]
    if "MRI" in args.modalities:
        mri = discover_mri(mri_root)
        keep = parse_ids(args.mri_ids)
        cases += [c for c in mri if keep is None or c["case_id"] in keep][: args.max_per_modality]
    ref_split = None
    if args.split_from:
        ref = json.loads(Path(args.split_from).read_text())
        ref_split = {(c["modality"], c["case_id"]): c["split"] for c in ref["cases"]}
        cases = [c for c in cases if (c["modality"], c["case_id"]) in ref_split]
        if args.ct_window != ref.get("ct_window", args.ct_window):
            print(f"warning: --ct-window {args.ct_window} differs from {args.split_from} ({ref['ct_window']})")
        print(f"--split-from {args.split_from}: keeping its {len(cases)} cases and their splits")
    print(f"Discovered {sum(c['modality'] == 'CT' for c in cases)} CT and {sum(c['modality'] == 'MRI' for c in cases)} MRI cases")

    jobs = [(c, out, args.size, tuple(args.ct_window)) for c in cases]
    results = []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs), 1):
            results.append(r)
            msg = r.get("error") or f"fg={r['fg_voxels']} slices={r['n_slices']} axis={r['axis']} ({r['seconds']}s)"
            print(f"[{i}/{len(jobs)}] {r['modality']} {r['case_id']}: {msg}", flush=True)
    print(f"Preprocessing took {(time.time() - t0) / 60:.1f} min")

    errors = [r for r in results if "error" in r]
    results = [r for r in results if "error" not in r]
    empty = [r for r in results if r["fg_voxels"] == 0]
    if not args.keep_empty:
        results = [r for r in results if r["fg_voxels"] > 0]

    rng = random.Random(args.seed)
    final = []
    if ref_split is not None:
        for r in results:
            r["split"] = ref_split[(r["modality"], r["case_id"])]
        final = sorted(results, key=lambda r: (r["modality"], r["split"], r["case_id"]))
    for mod in (args.modalities if ref_split is None else []):
        rs = sorted([r for r in results if r["modality"] == mod], key=lambda r: r["case_id"])
        pos = [r for r in rs if r["fg_voxels"] > 0]
        neg = [r for r in rs if r["fg_voxels"] == 0]
        rng.shuffle(pos)
        n_test = args.test_per_modality if args.test_per_modality is not None else round(len(pos) * args.test_frac)
        n_val = args.val_per_modality if args.val_per_modality is not None else max(1, round(len(pos) * args.val_frac))
        pool = parse_ids(args.ct_test_pool if mod == "CT" else args.mri_test_pool)
        if pool is not None:  # test cases come from the pool first (e.g. cases with SAM2 reference results)
            pos = [r for r in pos if r["case_id"] in pool][:n_test] + \
                  [r for r in pos if r["case_id"] not in pool] + [r for r in pos if r["case_id"] in pool][n_test:]
        for i, r in enumerate(pos):
            r["split"] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for r in neg:
            r["split"] = "train"
        final += sorted(pos + neg, key=lambda r: (r["split"], r["case_id"]))

    for r in final:
        r.pop("seconds", None)
        r.pop("source", None)
    index = dict(size=args.size, ct_window=args.ct_window, mri_percentiles=[0.5, 99.5], seed=args.seed,
                 created=time.strftime("%Y-%m-%d %H:%M:%S"), cases=final)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    for mod in args.modalities:
        for sp in ("train", "val", "test"):
            n = sum(r["modality"] == mod and r["split"] == sp for r in final)
            print(f"  {mod:3s} {sp:5s}: {n}")
    if empty:
        print(f"{len(empty)} volumes had no kidney voxels" + ("" if args.keep_empty else " and were dropped"))
    if errors:
        print(f"{len(errors)} cases failed:")
        for e in errors:
            print("  ", e["modality"], e["case_id"], e["error"])
    print(f"Wrote {out / 'index.json'}")


if __name__ == "__main__":
    main()
