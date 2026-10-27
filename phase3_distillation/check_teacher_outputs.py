#!/usr/bin/env python3
"""Distillation QA: pick the teacher's input normalisation, and sanity-check the saved teacher outputs.

probe   Run the teacher on a sample of kidney slices with several intensity normalisations
        and report teacher Dice vs GT for each. The fine-tuned teacher should see the
        preprocessing it was trained with; the winner is written to a JSON file that
        export_teacher_masks.py / export_teacher_features.py accept via --norm-config.

report  Check a teacher-mask store (and optionally a feature store) against the cache:
        shapes, slice ranges, teacher Dice vs GT per modality / split / slice plane, the worst
        cases, and PNG previews (image | GT | teacher probability | overlay).

Examples
--------
    python check_teacher_outputs.py probe --cache-dir ../data/multimodal_cache_256 \
        --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best --out ../data/teacher_norm.json

    python check_teacher_outputs.py report --cache-dir ../data/multimodal_cache_256 \
        --teacher-masks ../data/teacher_masks_256 --teacher-features ../data/teacher_features_256
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from distillation.targets import TeacherStore
from multimodal_seg.data import load_cache_meta, load_index, square_resize, to_slices

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

CT_CANDIDATES = [(-150.0, 250.0), (-200.0, 300.0), (-160.0, 240.0), (-125.0, 225.0)]
MRI_CANDIDATES = [
    ("percentile", (0.5, 99.5)),
    ("percentile", (1.0, 99.0)),
    ("window", (-150.0, 250.0)),
    ("minmax", None),
]


def probe(args):
    from distillation.teacher import (
        SAM2Teacher,
        TeacherNorm,
        dice_np,
        find_raw_case,
        kidney_boxes,
        load_raw_instances,
        resolve_device,
        to_cache_res,
    )

    device = resolve_device(args.device)
    size = int(load_cache_meta(Path(args.cache_dir))["size"])
    all_cases = load_index(Path(args.cache_dir))
    teacher = SAM2Teacher(args.teacher, device, args.amp)
    print(f"Teacher {args.teacher} ({teacher.info.params_M}M) on {device}")
    rng = np.random.default_rng(args.seed)
    results = {}
    best = {}
    for mod in args.modalities:
        pool = [
            c
            for c in all_cases
            if c.modality == mod and c.split in args.splits and c.fg_voxels > 0
        ]
        if not pool:
            print(f"{mod}: no cases in splits {args.splits}")
            continue
        pool = [pool[i] for i in rng.permutation(len(pool))[: args.cases_per_modality]]
        if mod == "CT":
            cands = [
                (f"window {list(w)}", TeacherNorm(ct_window=w)) for w in CT_CANDIDATES
            ]
        else:
            cands = []
            for kind, par in MRI_CANDIDATES:
                if kind == "percentile":
                    cands.append(
                        (
                            f"percentile {list(par)}",
                            TeacherNorm(mri="percentile", mri_pct=par),
                        )
                    )
                elif kind == "window":
                    cands.append(
                        (
                            f"window {list(par)}",
                            TeacherNorm(mri="window", mri_window=par),
                        )
                    )
                else:
                    cands.append(("min-max", TeacherNorm(mri="minmax")))
        scores = {name: [] for name, _ in cands}
        t0 = time.time()
        for cc in pool:
            try:
                data, inst, _ = load_raw_instances(
                    find_raw_case(cc, Path(args.data_root), args.ct_root, args.mri_root)
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"  skip {cc.case_id}: {exc}")
                continue
            msk = np.load(cc.msk_path, mmap_mode="r")
            areas = np.asarray(msk.reshape(msk.shape[0], -1).sum(1))
            fg = np.where(areas > 0)[0]
            if fg.size == 0:
                continue
            zs = sorted(
                set(
                    fg[
                        np.linspace(0, fg.size - 1, min(args.slices_per_case, fg.size))
                        .round()
                        .astype(int)
                    ].tolist()
                )
            )
            inst_s = [
                square_resize(
                    to_slices(m, cc.axis)[zs].astype(np.float32), teacher.size, True
                ).astype(np.uint8)
                for m in inst
            ]
            boxes = [
                kidney_boxes(
                    [m[i] for m in inst_s],
                    args.min_area,
                    args.max_prompts,
                    args.box_pad,
                )
                for i in range(len(zs))
            ]
            keep = [i for i, b in enumerate(boxes) if b]
            if not keep:
                continue
            gt = np.asarray(msk[[zs[i] for i in keep]]) > 0
            for name, norm in cands:
                img = to_slices(norm.apply(data, mod), cc.axis)[[zs[i] for i in keep]]
                img = np.clip(
                    square_resize(img.astype(np.float32), teacher.size, False), 0, 1
                )
                d = []
                for s in range(0, len(keep), args.batch_size):
                    sl = list(range(s, min(s + args.batch_size, len(keep))))
                    emb = teacher.encode(teacher.pixel_values(img[sl]))
                    low = teacher.decode(emb, [boxes[keep[i]] for i in sl])
                    pred = to_cache_res(low, size).cpu().numpy() > 0
                    d += [dice_np(pred[j], gt[i]) for j, i in enumerate(sl)]
                scores[name] += d
            del data, inst
        res = {
            name: dict(
                mean_dice=round(float(np.mean(v)), 4) if v else None, n_slices=len(v)
            )
            for name, v in scores.items()
        }
        results[mod] = res
        print(
            f"\n{mod} ({len(pool)} cases, {(time.time() - t0):.0f}s): teacher slice Dice vs GT"
        )
        for name, r in sorted(res.items(), key=lambda kv: -(kv[1]["mean_dice"] or -1)):
            print(f"  {name:28s} {r['mean_dice']}  (n={r['n_slices']})")
        scored = [
            (r["mean_dice"], name)
            for name, r in res.items()
            if r["mean_dice"] is not None
        ]
        if scored:
            best[mod] = dict(cands)[max(scored)[1]]
            print(f"  -> best: {max(scored)[1]}")

    norm = TeacherNorm()
    if "CT" in best:
        norm.ct_window = best["CT"].ct_window
    if "MRI" in best:
        norm.mri, norm.mri_window, norm.mri_pct = (
            best["MRI"].mri,
            best["MRI"].mri_window,
            best["MRI"].mri_pct,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            dict(
                norm=norm.to_dict(),
                describe=norm.describe(),
                teacher=str(args.teacher),
                probe=results,
                created=time.strftime("%Y-%m-%d %H:%M:%S"),
            ),
            indent=1,
        )
    )
    print(
        f"\nChosen teacher normalisation: {norm.describe()}\nwrote {out}  (pass it as --norm-config)"
    )


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _rgb(gray: np.ndarray) -> np.ndarray:
    g = np.clip(gray, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], -1)


def _overlay(base: np.ndarray, mask: np.ndarray, color, alpha=0.45) -> np.ndarray:
    out = base.astype(np.float32).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.asarray(color, np.float32)
    return out.astype(np.uint8)


def preview(cc, logits, z0, out_path, scale=None):
    from PIL import Image, ImageDraw

    img = np.load(cc.img_path, mmap_mode="r")
    msk = np.load(cc.msk_path, mmap_mode="r")
    n = logits.shape[0]
    areas = np.asarray(msk[z0 : z0 + n].reshape(n, -1).sum(1))
    i = int(areas.argmax())
    z = z0 + i
    im = np.asarray(img[z], np.float32)
    gt = np.asarray(msk[z]) > 0
    prob = 1 / (1 + np.exp(-np.asarray(logits[i], np.float32)))
    tm = prob > 0.5
    base = _rgb(im)
    heat = np.stack([prob * 255, prob * 80, (1 - prob) * 60], -1).astype(np.uint8)
    over = _overlay(_overlay(base, gt & ~tm, (0, 220, 0)), tm & ~gt, (230, 30, 30))
    over = _overlay(over, gt & tm, (240, 220, 0))
    panels = [base, _overlay(base, gt, (0, 220, 0)), heat, over]
    scale = scale or max(1, 384 // im.shape[0])
    s = im.shape[0] * scale
    canvas = Image.new("RGB", (4 * s + 30, s + 22), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    titles = [
        "image",
        "GT (green)",
        "teacher probability",
        "TP yellow / FN green / FP red",
    ]
    for k, (p, t) in enumerate(zip(panels, titles)):
        canvas.paste(
            Image.fromarray(p).resize((s, s), Image.NEAREST), (k * (s + 10), 22)
        )
        draw.text((k * (s + 10) + 2, 4), t, fill=(230, 230, 230))
    canvas.save(out_path)
    return z


def report(args):
    cache_dir = Path(args.cache_dir)
    size = int(load_cache_meta(cache_dir)["size"])
    cases = {(c.modality, c.case_id): c for c in load_index(cache_dir)}
    store = TeacherStore(args.teacher_masks)
    meta = store.meta()
    if meta.get("kind") != "masks":
        raise SystemExit(
            f"{args.teacher_masks} is not a teacher-mask store (meta.json kind={meta.get('kind')})"
        )
    if int(meta.get("size", -1)) != size:
        raise SystemExit(f"store size {meta.get('size')} != cache size {size}")
    idx = store.index()
    out = Path(args.out or Path(args.teacher_masks) / "report")
    out.mkdir(parents=True, exist_ok=True)
    problems, rows = [], []
    for (mod, cid), info in sorted(idx.items()):
        cc = cases.get((mod, cid))
        if cc is None:
            problems.append(f"{mod} {cid}: not in cache index")
            continue
        arr = store.open(info)
        if arr.shape[1:] != (size, size) or arr.shape[0] != info["n"]:
            problems.append(
                f"{mod} {cid}: array shape {arr.shape} vs n={info['n']}, S={size}"
            )
        if info["z0"] != cc.fg_slices[0] or info["z0"] + info["n"] > cc.n_slices:
            problems.append(
                f"{mod} {cid}: slice range {info['z0']}+{info['n']} vs cache fg {cc.fg_slices} / {cc.n_slices}"
            )
        a = np.asarray(arr, np.float32)
        if not np.isfinite(a).all():
            problems.append(f"{mod} {cid}: non-finite logits")
        sd = np.asarray(info.get("slice_dice", []), np.float32)
        sd = sd[sd >= 0]
        rows.append(
            dict(
                modality=mod,
                case_id=cid,
                split=cc.split,
                plane=PLANE.get(cc.axis, cc.axis),
                slices=info["n"],
                prompted=info["n_prompted"],
                gt_slices=info.get("n_gt_slices"),
                case_dice=info.get("case_dice"),
                slice_dice_median=round(float(np.median(sd)), 4) if sd.size else None,
                slices_below_0_5=int((sd < 0.5).sum()),
            )
        )
    missing = [
        k
        for k, c in cases.items()
        if c.split in ("train",) and k not in idx and c.modality in {m for m, _ in idx}
    ]

    with (out / "per_case.csv").open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=list(rows[0].keys()) if rows else ["modality"]
        )
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Teacher output report",
        "",
        f"Store: `{args.teacher_masks}`  ",
        f"Teacher: `{meta.get('teacher')}`  ",
        f"Input: {meta.get('source')} | normalisation: {meta.get('norm')}  ",
        f"Cache: `{cache_dir}` (S = {size})",
        "",
    ]
    lines += [
        "| Modality | Split | Plane | Cases | Mean case Dice | Median | Min | Slices prompted |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for r in rows:
        groups.setdefault((r["modality"], r["split"], "all"), []).append(r)
        if r["modality"] == "MRI":
            groups.setdefault((r["modality"], r["split"], r["plane"]), []).append(r)
    for (mod, split, plane), rs in sorted(groups.items()):
        d = [r["case_dice"] for r in rs if r["case_dice"] is not None]
        if not d:
            continue
        lines.append(
            f"| {mod} | {split} | {plane} | {len(rs)} | {np.mean(d):.4f} | {np.median(d):.4f} | {np.min(d):.4f} "
            f"| {sum(r['prompted'] for r in rs)} |"
        )
    worst = sorted(
        [r for r in rows if r["case_dice"] is not None], key=lambda r: r["case_dice"]
    )[:10]
    lines += [
        "",
        "## Lowest teacher Dice",
        "",
        "| Modality | Case | Plane | Case Dice | Slices < 0.5 |",
        "|---|---|---|---:|---:|",
    ]
    lines += [
        f"| {r['modality']} | {r['case_id']} | {r['plane']} | {r['case_dice']:.4f} | {r['slices_below_0_5']} |"
        for r in worst
    ]
    lines += [
        "",
        "Training ignores the KD term on slices whose teacher Dice is below "
        "`--min-teacher-dice` (default 0.5) and falls back to the GT term there.",
        "",
    ]

    if args.teacher_features:
        fstore = TeacherStore(args.teacher_features)
        fmeta = fstore.meta()
        fidx = fstore.index()
        g = int(fmeta.get("grid", -1))
        lines += [
            "## Teacher features",
            "",
            f"Store: `{args.teacher_features}` - grid {g} x {g}, "
            f"{fmeta.get('channels')} channels, {len(fidx)} cases",
            "",
        ]
        for (mod, cid), info in sorted(fidx.items()):
            cc = cases.get((mod, cid))
            arr = fstore.open(info)
            if arr.shape[1:] != (fmeta.get("channels"), g, g):
                problems.append(f"features {mod} {cid}: shape {arr.shape}")
            if cc is not None and info["z0"] + info["n"] > cc.n_slices:
                problems.append(
                    f"features {mod} {cid}: range {info['z0']}+{info['n']} > {cc.n_slices}"
                )
        if g * 16 != size:
            lines.append(
                f"Note: grid {g} != S/16 = {size // 16}; the trainer will resize student features."
            )
        for mod in sorted({m for m, _ in fidx}):
            norms = [
                v.get("mean_norm")
                for (m, _), v in fidx.items()
                if m == mod and v.get("mean_norm")
            ]
            lines.append(
                f"- {mod}: {sum(1 for m, _ in fidx if m == mod)} cases, mean feature L2 norm "
                f"{np.mean(norms):.3f}"
                if norms
                else f"- {mod}: no cases"
            )
        lines.append("")

    lines += ["## Checks", ""]
    lines += [f"- PROBLEM: {p}" for p in problems] or [
        "- all arrays have the expected shapes and slice ranges"
    ]
    if missing:
        lines.append(
            f"- {len(missing)} training cases have no teacher masks yet (e.g. {missing[:3]}) - they will be "
            "trained with GT only"
        )

    prev_dir = out / "previews"
    prev_dir.mkdir(exist_ok=True)
    picks = []
    for mod in sorted({r["modality"] for r in rows}):
        rs = sorted(
            [r for r in rows if r["modality"] == mod and r["case_dice"] is not None],
            key=lambda r: r["case_dice"],
        )
        if rs:
            sel = {rs[0]["case_id"], rs[len(rs) // 2]["case_id"], rs[-1]["case_id"]}
            sel |= {
                r["case_id"]
                for r in rs[:: max(len(rs) // max(args.n_preview, 1), 1)][
                    : args.n_preview
                ]
            }
            picks += [(mod, c) for c in sorted(sel)]
    lines += ["", "## Previews", ""]
    for mod, cid in picks:
        info = idx[(mod, cid)]
        if info["n"] == 0:
            continue
        p = prev_dir / f"{mod}_{cid}.png"
        z = preview(cases[(mod, cid)], store.open(info), info["z0"], p)
        lines.append(
            f"![{mod} {cid}](previews/{p.name})  \n`{mod} {cid}` slice {z}, case Dice {info.get('case_dice')}"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"\nwrote {out / 'report.md'}, per_case.csv, {len(picks)} previews")
    if problems:
        raise SystemExit(f"{len(problems)} problems found - see report.md")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="choose the teacher input normalisation")
    p.add_argument("--cache-dir", required=True)
    p.add_argument(
        "--teacher", default="../phase2_finetune/checkpoints/sam2_ct_mri/best"
    )
    p.add_argument("--out", default="../data/teacher_norm.json")
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument(
        "--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"]
    )
    p.add_argument("--cases-per-modality", type=int, default=6)
    p.add_argument("--slices-per-case", type=int, default=8)
    p.add_argument("--min-area", type=int, default=32)
    p.add_argument("--max-prompts", type=int, default=4)
    p.add_argument("--box-pad", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--data-root", default="../data")
    p.add_argument("--ct-root", default=None)
    p.add_argument("--mri-root", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=probe)

    r = sub.add_parser("report", help="check exported teacher outputs")
    r.add_argument("--cache-dir", required=True)
    r.add_argument("--teacher-masks", required=True)
    r.add_argument("--teacher-features", default=None)
    r.add_argument("--out", default=None, help="default: <teacher-masks>/report")
    r.add_argument(
        "--n-preview", type=int, default=4, help="preview images per modality"
    )
    r.set_defaults(func=report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
