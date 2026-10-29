#!/usr/bin/env python3
"""Benchmark trained multi-modal kidney segmentation models on the CT and MRI test sets.

For every run directory (created by train_multimodal.py) the best checkpoint is
evaluated on every test volume of both modalities. Predictions are mapped back to
the native voxel grid and compared with the original NIfTI ground truth:

  Dice, IoU, precision, recall, HD95 (mm), ASSD (mm)    - raw prediction
  Dice / HD95 after keeping the two largest 3D components ("+PP")
  inference time per volume, parameters, GFLOPs per slice

Outputs (in --out-dir): per_case.csv, summary.csv, BENCHMARK.md, qualitative_<MOD>.png

Example
-------
    python benchmark_multimodal.py --cache-dir ../data/multimodal_cache_256 --runs-root runs/multimodal_256 \
        --out-dir results/multimodal_256 \
        --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
        --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from multimodal_seg.data import load_index, load_native_gt, select
from multimodal_seg.inference import load_run, predict_case, to_native
from multimodal_seg.metrics import (
    all_metrics,
    keep_largest_components,
    overlap_metrics,
    surface_distances,
)
from multimodal_seg.models import DISPLAY_NAMES, FAMILY, count_params


def gflops(model, cfg, device):
    from torch.utils.flop_counter import FlopCounterMode

    s = cfg["img_size"]
    x = torch.zeros(
        (1, 1, cfg["patch_depth"], s, s)
        if cfg["arch"] == "unet3d"
        else (1, cfg["in_ch"], s, s),
        device=device,
    )
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    f = fc.get_total_flops() / 2e9  # MACs-based GFLOPs convention (1 MAC = 1 FLOP pair)
    return f / cfg["patch_depth"] if cfg["arch"] == "unet3d" else f


def bootstrap_ci(values, n=2000, seed=0):
    """95% percentile bootstrap CI of the mean (cases resampled with replacement)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_label(run_dir: Path, cfg: dict) -> str:
    name = cfg.get("display_name") or DISPLAY_NAMES.get(cfg["arch"], cfg["arch"])
    mods = cfg.get("modalities", ["CT", "MRI"])
    if sorted(mods) != ["CT", "MRI"]:
        name += f" ({'+'.join(mods)} only)"
    return name


def load_sam2(csv_path, modality, case_ids):
    if not csv_path or not Path(csv_path).exists():
        return []
    df = pd.read_csv(csv_path)
    df = df[df["case"].isin(case_ids)].copy()
    rows = []
    for _, r in df.iterrows():
        rows.append(
            dict(
                run="sam2_zero_shot",
                model="SAM2.1-L zero-shot (GT box / kidney)",
                family="Foundation model, prompted",
                train_modalities="none",
                modality=modality,
                case_id=r["case"],
                dice=float(r["dice"]),
                iou=float(r["iou"]),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="run directories")
    ap.add_argument(
        "--runs-root",
        default=None,
        help="evaluate every sub-directory containing best.pt",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument(
        "--tta",
        action="store_true",
        help="horizontal-flip test-time augmentation (2D models)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--sam2-ct-csv", default=None)
    ap.add_argument("--sam2-mri-csv", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument(
        "--recompute",
        action="store_true",
        help="ignore cached per-run results in <out-dir>/per_run",
    )
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    amp = args.amp
    if amp == "auto":
        amp = (
            ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
            if device.type == "cuda"
            else "none"
        )

    runs = [Path(r) for r in args.runs]
    if args.runs_root:
        runs += sorted(p.parent for p in Path(args.runs_root).glob("*/best.pt"))
    if not runs:
        raise SystemExit("No runs given (use --runs or --runs-root)")

    cases = select(load_index(Path(args.cache_dir)), args.split, None)
    print(
        f"{len(cases)} {args.split} cases: "
        + ", ".join(f"{m}={sum(c.modality == m for c in cases)}" for m in ("CT", "MRI"))
    )
    gts = {c.case_id: load_native_gt(c) for c in cases}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, run_info = [], {}
    keep_probs = {}  # (run, case) -> cache-space prob, for figures
    fig_cases = {}
    for mod in ("CT", "MRI"):
        mc = [c for c in cases if c.modality == mod]
        if mc:
            fig_cases[mod] = sorted(mc, key=lambda c: c.fg_voxels)[len(mc) // 2]

    for run in runs:
        model, cfg, state = load_run(run, device)
        label = run_label(run, cfg)
        summ = (
            json.loads((run / "train_summary.json").read_text())
            if (run / "train_summary.json").exists()
            else {}
        )
        info = dict(
            run=run.name,
            model=label,
            family=cfg.get("family") or FAMILY.get(cfg["arch"], ""),
            arch=cfg["arch"],
            params_M=round(count_params(model) / 1e6, 2),
            gflops_per_slice=round(gflops(model, cfg, device), 2),
            train_modalities="+".join(cfg.get("modalities", ["CT", "MRI"])),
            best_step=state.get("step"),
            train_minutes=summ.get("train_minutes"),
            sec_per_iter=summ.get("sec_per_iter"),
        )
        run_info[run.name] = info
        print(
            f"\n== {label} [{run.name}] {info['params_M']}M params, {info['gflops_per_slice']} GFLOPs/slice"
        )
        cache_csv = out / "per_run" / f"{run.name}.csv"
        if (
            cache_csv.exists()
            and cache_csv.stat().st_mtime > (run / "best.pt").stat().st_mtime
            and not args.recompute
        ):
            # results for this checkpoint already computed (restart-safe); only redo the figure cases
            rows += pd.read_csv(cache_csv).to_dict("records")
            for c in fig_cases.values():
                keep_probs[(run.name, c.case_id)] = predict_case(
                    model, cfg, np.load(c.img_path), device, amp=amp, tta=args.tta
                )
            print(f"  reused {cache_csv}")
            del model
            continue
        run_rows = []
        for c in cases:
            vol = np.load(c.img_path)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            prob = predict_case(model, cfg, vol, device, amp=amp, tta=args.tta)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            if c.case_id == fig_cases[c.modality].case_id:
                keep_probs[(run.name, c.case_id)] = prob
            pred = to_native(prob, c, args.threshold)
            gt = gts[c.case_id]
            m = all_metrics(pred, gt, c.spacing)
            pp = keep_largest_components(pred)
            mpp = overlap_metrics(pp, gt)
            mpp.update(surface_distances(pp, gt, c.spacing))
            row = dict(
                run=run.name,
                model=label,
                family=info["family"],
                train_modalities=info["train_modalities"],
                modality=c.modality,
                case_id=c.case_id,
                **m,
                dice_pp=mpp["dice"],
                iou_pp=mpp["iou"],
                hd95_pp=mpp["hd95"],
                assd_pp=mpp["assd"],
                infer_sec=dt,
                n_slices=c.n_slices,
                slice_axis=c.axis,
            )
            run_rows.append(row)
            print(
                f"  {c.modality:3s} {c.case_id:11s} Dice {m['dice']:.4f} (PP {mpp['dice']:.4f}) "
                f"HD95 {m['hd95']:.1f}mm  {dt:.1f}s",
                flush=True,
            )
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(run_rows).to_csv(cache_csv, index=False)
        rows += run_rows
        del model

    # SAM2 zero-shot reference on the same cases (if the user's earlier CSVs are available)
    ids_ct = [c.case_id for c in cases if c.modality == "CT"]
    ids_mri = [c.case_id for c in cases if c.modality == "MRI"]
    sam_rows = load_sam2(args.sam2_ct_csv, "CT", ids_ct) + load_sam2(
        args.sam2_mri_csv, "MRI", ids_mri
    )

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case.csv", index=False)
    if sam_rows:
        pd.DataFrame(sam_rows).to_csv(out / "sam2_reference_per_case.csv", index=False)

    # ----- summary -----
    agg = []
    for (run, mod), g in df.groupby(["run", "modality"]):
        info = run_info[run]
        agg.append(
            dict(
                **{
                    k: info[k]
                    for k in (
                        "model",
                        "family",
                        "train_modalities",
                        "params_M",
                        "gflops_per_slice",
                    )
                },
                run=run,
                modality=mod,
                n=len(g),
                dice_mean=g.dice.mean(),
                dice_std=g.dice.std(),
                dice_median=g.dice.median(),
                dice_ci_low=bootstrap_ci(g.dice)[0],
                dice_ci_high=bootstrap_ci(g.dice)[1],
                iou_mean=g.iou.mean(),
                precision=g.precision.mean(),
                recall=g.recall.mean(),
                hd95_mean=np.nanmean(g.hd95),
                assd_mean=np.nanmean(g.assd),
                dice_pp_mean=g.dice_pp.mean(),
                hd95_pp_mean=np.nanmean(g.hd95_pp),
                sec_per_volume=g.infer_sec.mean(),
                train_minutes=info["train_minutes"],
            )
        )
    for (mod), g in pd.DataFrame(sam_rows).groupby("modality") if sam_rows else []:
        agg.append(
            dict(
                model=g.model.iloc[0],
                family=g.family.iloc[0],
                train_modalities="none",
                params_M=224.4,
                gflops_per_slice=np.nan,
                run="sam2_zero_shot",
                modality=mod,
                n=len(g),
                dice_mean=g.dice.mean(),
                dice_std=g.dice.std(),
                dice_median=g.dice.median(),
                dice_ci_low=bootstrap_ci(g.dice)[0],
                dice_ci_high=bootstrap_ci(g.dice)[1],
                iou_mean=g.iou.mean(),
            )
        )
    summary = pd.DataFrame(agg)
    summary.to_csv(out / "summary.csv", index=False)

    # ----- markdown -----
    def fmt(v, nd=3):
        return (
            "—"
            if v is None or (isinstance(v, float) and np.isnan(v))
            else f"{v:.{nd}f}"
        )

    lines = [
        f"# Multi-modal kidney segmentation benchmark ({args.split} split)",
        "",
        f"Cache: `{args.cache_dir}` · device: {device} · threshold {args.threshold}"
        + (" · flip-TTA" if args.tta else ""),
        "",
        "Each model is a **single network trained on CT and MRI together** and segments both kidneys at once "
        "(no prompts). Metrics are computed per 3D volume at native resolution, then averaged.",
        "",
    ]
    pivot = []
    for run, g in summary.groupby("run"):
        r = {
            "run": run,
            "model": g.model.iloc[0],
            "family": g.family.iloc[0],
            "params": g.params_M.iloc[0],
            "gflops": g.gflops_per_slice.iloc[0],
        }
        for mod in ("CT", "MRI"):
            s = g[g.modality == mod]
            if len(s):
                s = s.iloc[0]
                r[f"{mod}_dice"] = s.dice_mean
                r[f"{mod}_std"] = s.dice_std
                r[f"{mod}_iou"] = s.iou_mean
                r[f"{mod}_hd95"] = s.get("hd95_mean", np.nan)
                r[f"{mod}_pp"] = s.get("dice_pp_mean", np.nan)
                r[f"{mod}_sec"] = s.get("sec_per_volume", np.nan)
        r["mean_dice"] = np.nanmean(
            [r.get("CT_dice", np.nan), r.get("MRI_dice", np.nan)]
        )
        pivot.append(r)
    pivot = pd.DataFrame(pivot).sort_values("mean_dice", ascending=False)
    pivot.to_csv(out / "leaderboard.csv", index=False)
    ref = pivot[pivot.run == "sam2_zero_shot"]
    pivot = pivot[pivot.run != "sam2_zero_shot"]

    lines += [
        "## Leaderboard (mean of CT and MRI Dice)",
        "",
        "| # | Model | Family | Params (M) | GFLOPs/slice | CT Dice | MRI Dice | Mean Dice | CT HD95 (mm) | MRI HD95 (mm) | CT Dice +PP | MRI Dice +PP |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(pivot.itertuples(), 1):
        g = r._asdict()
        lines.append(
            f"| {i} | {g['model']} | {g['family']} | {fmt(g['params'], 2)} | {fmt(g['gflops'], 2)} | "
            f"{fmt(g.get('CT_dice'))} ± {fmt(g.get('CT_std'), 3)} | {fmt(g.get('MRI_dice'))} ± {fmt(g.get('MRI_std'), 3)} | "
            f"**{fmt(g['mean_dice'])}** | {fmt(g.get('CT_hd95'), 1)} | {fmt(g.get('MRI_hd95'), 1)} | "
            f"{fmt(g.get('CT_pp'))} | {fmt(g.get('MRI_pp'))} |"
        )
    for r in ref.itertuples():
        g = r._asdict()
        lines.append(
            f"| ref | *{g['model']}* | {g['family']} | 224.4 | — | {fmt(g.get('CT_dice'))} ± {fmt(g.get('CT_std'))} | "
            f"{fmt(g.get('MRI_dice'))} ± {fmt(g.get('MRI_std'))} | *{fmt(g['mean_dice'])}* | — | — | — | — |"
        )
    lines += [
        "",
        "*+PP: keep the two largest 3D connected components. HD95 is averaged over cases with a non-empty prediction. "
        "`ref` = SAM2 oracle-prompted reference (not ranked).*",
        "",
    ]
    for mod in ("CT", "MRI"):
        s = summary[summary.modality == mod].sort_values("dice_mean", ascending=False)
        if not len(s):
            continue
        lines += [
            f"## {mod} test set (n = {int(s.n.max())})",
            "",
            "| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |",
            "|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in s.itertuples():
            lines.append(
                f"| {r.model} | {fmt(r.dice_mean)} | {fmt(r.dice_ci_low, 2)}–{fmt(r.dice_ci_high, 2)} | "
                f"{fmt(r.dice_median)} | {fmt(r.iou_mean)} | "
                f"{fmt(getattr(r, 'precision', np.nan))} | {fmt(getattr(r, 'recall', np.nan))} | "
                f"{fmt(getattr(r, 'hd95_mean', np.nan), 1)} | {fmt(getattr(r, 'assd_mean', np.nan), 2)} | "
                f"{fmt(getattr(r, 'sec_per_volume', np.nan), 2)} |"
            )
        lines.append("")
    lines += [
        "*95% CI: percentile bootstrap over test cases. Overlapping intervals mean the ranking between those "
        "models is not resolved by this test set.*",
        "",
    ]
    if sam_rows:
        lines += [
            "> SAM2.1-L zero-shot numbers are taken from your earlier benchmark CSVs for the same test cases. They use "
            "**ground-truth box prompts per kidney on GT slices only**, so they are an oracle-prompted upper reference, "
            "not a like-for-like comparison with the prompt-free models above.",
            "",
        ]
    (out / "BENCHMARK.md").write_text("\n".join(lines))
    print("\n".join(lines))

    if not args.no_figures and keep_probs:
        make_figures(out, fig_cases, keep_probs, run_info, args.threshold)


def make_figures(out, fig_cases, keep_probs, run_info, thr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in run_info]
    for mod, c in fig_cases.items():
        vol = np.load(c.img_path)
        msk = np.load(c.msk_path)
        z = int(np.argmax(msk.reshape(msk.shape[0], -1).sum(1)))
        n = len(runs) + 2
        cols = min(n, 5)
        rws = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(3.0 * cols, 3.1 * rws))
        axes = np.atleast_1d(axes).ravel()
        img = vol[z]
        panels = [("Image", None), ("Ground truth", msk[z] > 0)] + [
            (run_info[r]["model"], keep_probs[(r, c.case_id)][z] >= thr)
            for r in runs
            if (r, c.case_id) in keep_probs
        ]
        for ax, (title, m) in zip(axes, panels):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            if m is not None:
                gt = msk[z] > 0
                ov = np.zeros(img.shape + (4,))
                ov[m] = (0.15, 0.75, 0.35, 0.45)
                ax.imshow(ov)
                if title != "Ground truth":
                    ax.contour(gt, levels=[0.5], colors=["#ff5a5a"], linewidths=0.8)
                    d = overlap_metrics(m, gt)["dice"]
                    title = f"{title}\nslice Dice {d:.3f}"
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        for ax in axes[len(panels) :]:
            ax.axis("off")
        fig.suptitle(
            f"{mod} test case {c.case_id} (slice {z}) — green: prediction, red contour: GT",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(out / f"qualitative_{mod}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
