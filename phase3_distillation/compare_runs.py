#!/usr/bin/env python3
"""Paired comparison of two benchmarked runs on the same test volumes.

Reads <results>/per_case.csv (written by benchmark_multimodal.py) and, per modality, reports the
mean Dice of each run, the mean per-volume difference (B - A) with a 95% paired bootstrap CI,
a Wilcoxon signed-rank p-value, how many volumes got better / worse, and the same per slice plane.
Use it to measure the distillation gain: A = scratch U-Net, B = distilled U-Net.

    python compare_runs.py --results results/scratch_vs_distill_256 \
        --a unet_scratch --b unet_base_kd
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


def paired(diff, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    except Exception:  # scipy missing or too few cases
        p = float("nan")
    return diff.mean(), lo, hi, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="benchmark out-dir containing per_case.csv")
    ap.add_argument("--a", required=True, help="run name A (baseline), as in the 'run' column")
    ap.add_argument("--b", required=True, help="run name B (compared against A)")
    ap.add_argument("--metric", default="dice")
    ap.add_argument("--tol", type=float, default=0.005, help="|diff| above this counts as better / worse")
    args = ap.parse_args()

    df = pd.read_csv(Path(args.results) / "per_case.csv")
    runs = sorted(df.run.unique())
    for r in (args.a, args.b):
        if r not in runs:
            raise SystemExit(f"run '{r}' not in per_case.csv; available: {runs}")
    df["plane"] = df.slice_axis.map(PLANE).fillna("?")
    a = df[df.run == args.a].set_index(["modality", "case_id"])
    b = df[df.run == args.b].set_index(["modality", "case_id"])
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]

    rows = []
    groups = [(m, None) for m in sorted(a.index.get_level_values(0).unique())]
    groups += [(m, p) for m in sorted(a.index.get_level_values(0).unique())
               for p in ("axial", "coronal", "sagittal")]
    for mod, plane in groups:
        sel = a.index.get_level_values(0) == mod
        if plane is not None:
            sel &= (a.plane == plane).values
        if sel.sum() < 2:
            continue
        va, vb = a[sel][args.metric].values, b[sel][args.metric].values
        d, lo, hi, p = paired(vb - va)
        rows.append(dict(group=mod + ("" if plane is None else f" {plane}"), n=int(sel.sum()),
                         A=round(va.mean(), 4), B=round(vb.mean(), 4), diff=round(d, 4),
                         ci_low=round(lo, 4), ci_high=round(hi, 4), wilcoxon_p=round(p, 4),
                         better=int(((vb - va) > args.tol).sum()), worse=int(((vb - va) < -args.tol).sum())))
    out = pd.DataFrame(rows)
    print(f"{args.metric}: A = {args.a}, B = {args.b} (diff = B - A, 95% paired bootstrap CI)\n")
    print(out.to_string(index=False))
    path = Path(args.results) / f"compare_{args.a}_vs_{args.b}.csv"
    out.to_csv(path, index=False)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
