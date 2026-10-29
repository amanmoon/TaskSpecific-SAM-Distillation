#!/usr/bin/env python3
"""Charts for a multi-modal benchmark: per-modality Dice bars and validation curves.

    python plot_benchmark.py --bench-dir results/multimodal_256 --runs-root runs/multimodal_256

Writes <bench-dir>/dice_by_model.png and <bench-dir>/val_curves.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# validated categorical palette (fixed order) + neutral tokens
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rounded_barh(ax, y, width, height, color):
    """Horizontal bar with a ~4px rounded data end, square at the baseline."""
    ax.barh(y, max(width - 0.006, 0), height=height, color=color, linewidth=0)
    if width > 0.012:
        ax.add_patch(FancyBboxPatch((width - 0.012, y - height / 2), 0.012, height,
                                    boxstyle="round,pad=0,rounding_size=0.006", mutation_aspect=height / 0.012 * 0.5,
                                    color=color, linewidth=0))


def dice_bars(lb: pd.DataFrame, out: Path):
    lb = lb[lb.run != "sam2_zero_shot"].sort_values("mean_dice", ascending=True)
    n = len(lb)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * n + 1.3), facecolor=SURFACE)
    style(ax)
    h = 0.26
    ys = np.arange(n)
    for j, (mod, col) in enumerate((("CT", SERIES[0]), ("MRI", SERIES[1]))):
        vals = lb[f"{mod}_dice"].to_numpy()
        for y, v in zip(ys, vals):
            yy = y + (h / 2 + 0.02) * (1 if j == 0 else -1)
            rounded_barh(ax, yy, v, h, col)
            ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=7.5, color=TEXT2)
    ax.set_yticks(ys)
    ax.set_yticklabels(lb.model, color=TEXT, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Mean 3D Dice on test volumes", color=TEXT2, fontsize=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=SERIES[1])]
    ax.legend(handles, ["CT", "MRI"], loc="lower right", frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_title("Kidney Dice by model — one network per architecture, trained on CT + MRI",
                 loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def val_curves(runs_root: Path, out: Path):
    runs = []
    for d in sorted(runs_root.glob("*/history.csv")):
        cfg = json.loads((d.parent / "config.json").read_text())
        if sorted(cfg.get("modalities", [])) != ["CT", "MRI"]:
            continue  # single-modality baselines are left out of the curves
        runs.append((d.parent.name, pd.read_csv(d)))
    if not runs:
        return
    from multimodal_seg.models import ARCHITECTURES, DISPLAY_NAMES
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), facecolor=SURFACE, sharey=True)
    for ax, (mod, col) in zip(axes, (("CT", "val_ct_dice"), ("MRI", "val_mri_dice"))):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for name, h in runs:
            # colour follows the architecture (fixed order), never the run's rank
            c = SERIES[ARCHITECTURES.index(name) % len(SERIES)] if name in ARCHITECTURES else TEXT2
            ax.plot(h.step, h[col], color=c, linewidth=2, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=DISPLAY_NAMES.get(name, name))
        ax.set_title(f"{mod} validation Dice", loc="left", fontsize=9.5, color=TEXT)
        ax.set_xlabel("training iteration", color=TEXT2, fontsize=8.5)
        ax.set_ylim(0, 1)
    axes[1].legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    a = ap.parse_args()
    bench = Path(a.bench_dir)
    dice_bars(pd.read_csv(bench / "leaderboard.csv"), bench / "dice_by_model.png")
    val_curves(Path(a.runs_root), bench / "val_curves.png")
    print("wrote", bench / "dice_by_model.png", bench / "val_curves.png")


if __name__ == "__main__":
    main()
