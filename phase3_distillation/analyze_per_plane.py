#!/usr/bin/env python3
"""Break benchmark results down by modality and slice plane (and kidney size).

The first distilled U-Net scored MRI Dice 0.85 on axial, 0.69 on coronal and 0.28 on sagittal
volumes, so the overall MRI mean hides where students differ. This reads the per_case.csv written
by benchmark_multimodal.py and prints / saves a run x (modality, plane) Dice table.

    python analyze_per_plane.py --results results/distill_256
"""

import argparse
from pathlib import Path

import pandas as pd

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="benchmark out-dir containing per_case.csv")
    ap.add_argument("--small-voxels", type=int, default=20000, help="cases with fewer GT voxels count as 'small'")
    args = ap.parse_args()
    res = Path(args.results)
    df = pd.read_csv(res / "per_case.csv")
    df = df[df.run != "sam2_zero_shot"] if "run" in df else df
    df["plane"] = df.slice_axis.map(PLANE).fillna("?")
    df["group"] = df.modality + " " + df.plane

    tab = df.pivot_table(index="run", columns="group", values="dice", aggfunc="mean")
    counts = df[df.run == df.run.iloc[0]].groupby("group").size()
    tab.columns = [f"{c} (n={counts.get(c, 0)})" for c in tab.columns]
    mean = df.groupby(["run", "modality"]).dice.mean().unstack()
    tab["CT"] = mean.get("CT")
    tab["MRI"] = mean.get("MRI")
    tab["mean"] = tab[["CT", "MRI"]].mean(1)
    mri = df[df.modality == "MRI"]
    tab["MRI recall"] = mri.groupby("run").recall.mean()
    tab["MRI precision"] = mri.groupby("run").precision.mean()
    tab["MRI small"] = mri[mri.gt_voxels < args.small_voxels].groupby("run").dice.mean()
    tab["MRI fails (<0.5)"] = mri.assign(f=mri.dice < 0.5).groupby("run").f.sum()
    tab = tab.sort_values("mean", ascending=False)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())
    out = res / "per_plane.csv"
    tab.round(4).to_csv(out)
    try:
        md = tab.round(3).to_markdown()
    except ImportError:  # tabulate not installed
        md = "```\n" + tab.round(3).to_string() + "\n```"
    (res / "PER_PLANE.md").write_text("# Dice by modality and slice plane\n\n" + md + "\n")
    print(f"\nsaved {out} and {res / 'PER_PLANE.md'}")


if __name__ == "__main__":
    main()
