#!/usr/bin/env python3
"""Combine every test result into one report: prompt-free students, click-prompted students and SAM2.

Reads
  --prompt-free DIR   benchmark_multimodal.py output (per_case.csv, summary.csv)
  --click DIR         benchmark_click_models.py output (per_case.csv, summary.csv)
  --sam2 NAME=DIR     test_sam2.py / test_sam2_points.py outputs (per_case.csv, summary.json), repeatable
and writes to --out:
  TEST_ALL.md               the tables below
  per_case_all.csv          every model x test volume, one schema
  all_models_axial.csv      table 2 as CSV
  compare_all.csv           the paired comparisons

Tables
  1. Prompt-free students on the full test split (all planes), with the MRI per-plane breakdown.
  2. Every model on the same axial test volumes (the click models are axial-only), so prompt-free,
     click-prompted and SAM2 rows are directly comparable. Columns say what each model needs at
     inference: the image only, one click per kidney, or a ground-truth box per kidney.
  3. Paired comparisons (--compare A:B): per modality, mean per-volume Dice difference B - A with a
     95% paired bootstrap CI, Wilcoxon signed-rank p and volumes better / worse (|diff| > 0.005),
     on the volumes both models were tested on.

    python report_test_all.py --out results/test_all_256 --prompt-free results/test_all_256/prompt_free \
        --click results/test_all_256/click --sam2 sam2_teacher_box=results/test_all_256/sam2_teacher_box \
        --compare unet_base_kd:resenc_unet__logit_kd unet_2click_gt:unet_2click_kd
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_runs import paired

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}
AXIS = {v: k for k, v in PLANE.items()}
SAM2_LABELS = {
    "sam2_teacher_box": "SAM2.1-L fine-tuned teacher, box per kidney",
    "sam2_teacher_1point": "SAM2.1-L fine-tuned teacher, 1 point per kidney",
    "sam2_zeroshot_box": "SAM2.1-L zero-shot, box per kidney",
    "sam2_zeroshot_1point": "SAM2.1-L zero-shot, 1 point per kidney",
}


def boot(v, n=2000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan"), float("nan")
    m = v[np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_sources(args):
    frames, params = [], {}
    keep = ["run", "model", "prompt", "family", "modality", "case_id", "slice_axis", "dice", "iou", "precision",
            "recall", "hd95", "gt_voxels"]
    if args.prompt_free and (Path(args.prompt_free) / "per_case.csv").exists():
        d = pd.read_csv(Path(args.prompt_free) / "per_case.csv")
        d = d[d.run != "sam2_zero_shot"].assign(prompt="image only", family="prompt-free student")
        frames.append(d[keep])
        s = Path(args.prompt_free) / "summary.csv"
        if s.exists():
            params.update(pd.read_csv(s).groupby("run").params_M.first().to_dict())
    if args.click and (Path(args.click) / "per_case.csv").exists():
        d = pd.read_csv(Path(args.click) / "per_case.csv").assign(prompt="1 click per kidney",
                                                                  family="click-prompted student")
        frames.append(d[keep])
        s = Path(args.click) / "summary.csv"
        if s.exists():
            params.update(pd.read_csv(s).groupby("run").params_M.first().to_dict())
    for spec in args.sam2:
        name, path = spec.split("=", 1)
        pc = Path(path) / "per_case.csv"
        if not pc.exists():
            print(f"note: {pc} not found - skipping {name}")
            continue
        d = pd.read_csv(pc)
        meta = {}
        if (Path(path) / "summary.json").exists():
            meta = json.loads((Path(path) / "summary.json").read_text()).get("meta", {})
        prompt = meta.get("prompt", "GT box per kidney")
        d = d.assign(run=name, model=SAM2_LABELS.get(name, name), prompt=prompt, family="SAM2 (oracle prompts)",
                     slice_axis=d.plane.map(AXIS))
        frames.append(d[keep])
        params[name] = meta.get("params_M", 216.92)
    if not frames:
        raise SystemExit("no results found")
    df = pd.concat(frames, ignore_index=True)
    df["plane"] = df.slice_axis.map(PLANE)
    return df, params


def fmt(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def dice_ci(g):
    if len(g) == 0:
        return "—"
    lo, hi = boot(g.dice)
    return f"{g.dice.mean():.3f} ({fmt(lo)}–{fmt(hi)})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-free", default=None)
    ap.add_argument("--click", default=None)
    ap.add_argument("--sam2", nargs="*", default=[], metavar="NAME=DIR")
    ap.add_argument("--new", nargs="*", default=[], help="run names to mark as newly tested")
    ap.add_argument("--compare", nargs="*", default=[], metavar="A:B")
    ap.add_argument("--note", action="append", default=[], help="extra line for the Notes section (repeatable)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df, params = load_sources(args)
    df.to_csv(out / "per_case_all.csv", index=False)
    new = set(args.new)

    def label(run):
        m = df[df.run == run].model.iloc[0]
        return f"{m} **(new)**" if run in new else m

    lines = ["# Test results: all models", "",
             "Per test volume at native resolution (Dice, IoU, precision, recall); mean with 95% bootstrap CI over "
             "volumes. Prompt-free students segment whole volumes from the image alone. Click-prompted students and "
             "SAM2 get oracle prompts (from the ground truth) on every kidney slice and predict nothing elsewhere.", ""]

    # ---- 1. prompt-free students, full split ------------------------------------------------
    pf = df[df.family == "prompt-free student"]
    if len(pf):
        lines += ["## 1. Prompt-free students, full test split", "",
                  "| Model | Run | Params (M) | CT Dice (95% CI) | MRI Dice (95% CI) | MRI axial | MRI coronal "
                  "| MRI sagittal | MRI recall | MRI precision | MRI Dice < 0.5 |",
                  "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
        order = (pf.groupby(["run", "modality"]).dice.mean().groupby("run").mean()
                 .sort_values(ascending=False).index)
        for run in order:
            g = pf[pf.run == run]
            ct, mri = g[g.modality == "CT"], g[g.modality == "MRI"]
            pl = {p: mri[mri.plane == p] for p in ("axial", "coronal", "sagittal")}
            lines.append(f"| {label(run)} | `{run}` | {fmt(params.get(run), 2)} | {dice_ci(ct)} ({len(ct)}) "
                         f"| {dice_ci(mri)} ({len(mri)}) | "
                         + " | ".join(f"{pl[p].dice.mean():.3f} ({len(pl[p])})" if len(pl[p]) else "—"
                                      for p in ("axial", "coronal", "sagittal"))
                         + f" | {fmt(mri.recall.mean())} | {fmt(mri.precision.mean())} | {int((mri.dice < 0.5).sum())} |")
        lines.append("")

    # ---- 2. every model on the common axial volumes -------------------------------------------
    ax = df[df.slice_axis == 2]
    runs = list(dict.fromkeys(ax.run))
    sets = [set(map(tuple, ax[ax.run == r][["modality", "case_id"]].values)) for r in runs]
    common = set.intersection(*sets) if sets else set()
    cx = ax[[k in common for k in map(tuple, ax[["modality", "case_id"]].values)]]
    rows = []
    for run in runs:
        g = cx[cx.run == run]
        ct, mri = g[g.modality == "CT"], g[g.modality == "MRI"]
        rows.append(dict(run=run, model=g.model.iloc[0] if len(g) else run, family=g.family.iloc[0] if len(g) else "",
                         prompt=g.prompt.iloc[0] if len(g) else "", params_M=params.get(run),
                         ct_n=len(ct), ct_dice=ct.dice.mean(), mri_n=len(mri), mri_dice=mri.dice.mean(),
                         mri_iou=mri.iou.mean(), mri_precision=mri.precision.mean(), mri_recall=mri.recall.mean(),
                         mri_fails=int((mri.dice < 0.5).sum()), mean_dice=np.nanmean([ct.dice.mean(), mri.dice.mean()])))
    tab = pd.DataFrame(rows)
    if len(tab):
        fam_order = {"prompt-free student": 0, "click-prompted student": 1, "SAM2 (oracle prompts)": 2}
        tab = tab.sort_values(["family", "mean_dice"], key=lambda s: s.map(fam_order) if s.name == "family" else -s)
        tab.to_csv(out / "all_models_axial.csv", index=False)
        n_ct = sum(1 for m, _ in common if m == "CT")
        n_mri = sum(1 for m, _ in common if m == "MRI")
        lines += ["## 2. All models on the same axial test volumes", "",
                  f"{n_ct} CT and {n_mri} MRI axially acquired test volumes that every listed model was tested on.", "",
                  "| Model | Run | Needs at inference | Params (M) | CT Dice (95% CI) | MRI Dice (95% CI) | MRI IoU "
                  "| MRI precision | MRI recall | MRI Dice < 0.5 |",
                  "|---|---|---|---:|---|---|---:|---:|---:|---:|"]
        for r in tab.itertuples():
            g = cx[cx.run == r.run]
            lines.append(f"| {label(r.run)} | `{r.run}` | {r.prompt} | {fmt(r.params_M, 2)} | {dice_ci(g[g.modality == 'CT'])} "
                         f"| {dice_ci(g[g.modality == 'MRI'])} | {fmt(r.mri_iou)} | {fmt(r.mri_precision)} "
                         f"| {fmt(r.mri_recall)} | {r.mri_fails} |")
        lines.append("")

    # ---- 3. paired comparisons -----------------------------------------------------------------
    comp = []
    for spec in args.compare:
        a_name, b_name = spec.split(":")
        if a_name not in set(df.run) or b_name not in set(df.run):
            print(f"skip comparison {spec}: no results for {a_name if a_name not in set(df.run) else b_name}")
            continue
        a = df[df.run == a_name].set_index(["modality", "case_id"])
        b = df[df.run == b_name].set_index(["modality", "case_id"])
        both = a.index.intersection(b.index)
        for mod in ("CT", "MRI"):
            idx = [k for k in both if k[0] == mod]
            if len(idx) < 2:
                continue
            va, vb = a.loc[idx].dice.values, b.loc[idx].dice.values
            d, lo, hi, p = paired(vb - va)
            comp.append(dict(A=a_name, B=b_name, modality=mod, n=len(idx), A_dice=va.mean(), B_dice=vb.mean(),
                             diff=d, ci_low=lo, ci_high=hi, wilcoxon_p=p,
                             better=int((vb - va > 0.005).sum()), worse=int((vb - va < -0.005).sum())))
    if comp:
        cdf = pd.DataFrame(comp)
        cdf.round(5).to_csv(out / "compare_all.csv", index=False)
        lines += ["## 3. Paired comparisons (diff = B − A, on the volumes both were tested on)", "",
                  "| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |",
                  "|---|---|---|---:|---:|---:|---|---:|---:|"]
        for r in cdf.itertuples():
            lines.append(f"| `{r.A}` | `{r.B}` | {r.modality} | {r.n} | {r.A_dice:.4f} | {r.B_dice:.4f} "
                         f"| {r.diff:+.4f} ({r.ci_low:+.4f} to {r.ci_high:+.4f}) | {fmt(r.wilcoxon_p, 4)} "
                         f"| {r.better} / {r.worse} |")
        lines.append("")

    lines += ["## Notes", "",
              "* Prompted rows (click students, SAM2) are scored only where the ground truth has kidney; prompt-free "
              "students must also find the kidney slices, so table 2 favours the prompted rows.",
              "* Click students are trained and tested on axially acquired volumes only.",
              "* Every model is a single training run (seed 42); differences of ~0.002 Dice are within run-to-run noise "
              "(report, Phase 4 repeat run)."] + [f"* {n}" for n in args.note] + [""]
    (out / "TEST_ALL.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out / 'TEST_ALL.md'}, {out / 'per_case_all.csv'}"
          + (f", {out / 'compare_all.csv'}" if comp else ""))


if __name__ == "__main__":
    main()
