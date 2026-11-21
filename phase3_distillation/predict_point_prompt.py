#!/usr/bin/env python3
"""Segment the kidneys on ONE axial slice of a CT or MRI NIfTI from ONE CLICK PER KIDNEY, with a
student trained by distill_point_prompt.py.

    # both kidneys: one --voxel per kidney (both on the same axial slice)
    python predict_point_prompt.py --run runs_point/unet_2click_kd --modality CT \
        --input ../data/CT/AbdomenCT-1K/Subtask1/TrainImage/train_0001_0000.nii.gz \
        --voxel 180 250 45 --voxel 330 250 45 --output preds/train_0001_z45.nii.gz --png preds/train_0001_z45.png

    # a slice that shows only one kidney: one click
    python predict_point_prompt.py ... --voxel 330 250 12 --output preds/train_0001_z12.nii.gz

    # runs trained with --prompt corrective (train_point_prompt_v3.py): add correction clicks on the
    # same slice, positive (--voxel, more kidney here) and negative (--neg-voxel, not kidney here)
    python predict_point_prompt.py --run runs_point/v3_corr --modality MRI --input scan.nii.gz \
        --voxel 120 150 40 --voxel 200 150 40 --voxel 215 170 40 --neg-voxel 128 160 40 --output kidneys.nii.gz

Where the clicks go (give 1 or 2, one per kidney)
-------------------------------------------------
  --voxel I J K                0-based voxel index in the file's own array order (nibabel / 3D Slicer
                               "IJK"; ITK-SNAP shows 1-based indices, subtract 1). Both clicks must lie
                               on the same axial slice; that slice is segmented.
  --axial-slice K --point R C  slice K of the RAS-reoriented volume (nib.as_closest_canonical, i.e.
                               canon[:, :, K]); R indexes canonical x (right-left), C canonical y
                               (posterior-anterior). Repeat --point for the second kidney.

--modality only selects the intensity normalisation (CT: HU window, MRI: per-volume percentile
clip), read from the run's config.json so it matches the training cache exactly.

Outputs
-------
  --output           NIfTI mask on the input's grid and header; only the clicked slice is non-zero
  --label-per-click  label each predicted kidney with the number of its click (1, 2) instead of 1
  --png              the slice in radiological view (anterior up, patient right on the left) with
                     the clicks and the mask
  --save-prob        also write the probability map next to --output

Runs of train_point_prompt_large.py load the same way; for them flip TTA and keep-clicked-blobs are
on by default (--no-tta / --no-keep-clicked-components to switch off).

From Python
-----------
    from predict_point_prompt import PointPromptSegmenter
    seg = PointPromptSegmenter("runs_point/unet_2click_kd")
    vol01 = seg.normalize_volume(canonical_volume, "MRI")                     # whole volume
    prob = seg.predict_slice(vol01[:, :, k], [(r1, c1), (r2, c2)])            # (H, W) probability
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from distill_point_prompt import AXIAL_AXIS, click_heatmap, main_logit, make_input
from multimodal_seg.data import choose_slice_axis, normalize, square_resize, unsquare_resize
from multimodal_seg.inference import autocast_ctx
from multimodal_seg.models import build_model

Click = Tuple[float, float]


def native_to_grid(row: float, col: float, h: int, w: int, size: int) -> Click:
    """Pixel (row, col) of an h x w slice -> the S x S grid of multimodal_seg.data.square_resize
    (centre-pad to a square, then resize with align_corners=False)."""
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    s = size / p
    return (row + ph + 0.5) * s - 0.5, (col + pw + 0.5) * s - 0.5


def original_to_canonical(ijk: Sequence[int], img: nib.Nifti1Image) -> Tuple[int, int, int]:
    """Voxel index in the file's array order -> index in nib.as_closest_canonical(img)."""
    ornt = nib.io_orientation(img.affine)
    shape = img.shape[:3]
    out = [0, 0, 0]
    for a in range(3):
        ax, flip = int(ornt[a, 0]), ornt[a, 1]
        out[ax] = int(ijk[a]) if flip > 0 else int(shape[a]) - 1 - int(ijk[a])
    return tuple(out)


def _components(mask: np.ndarray):
    return ndimage.label(mask, structure=np.ones((3, 3), bool))


def clicked_components(mask: np.ndarray, clicks: Sequence[Click], max_dist: float = float("inf")) -> np.ndarray:
    """Keep only the connected components under a click, or the nearest one within max_dist px."""
    lab, n = _components(mask)
    if n == 0:
        return mask
    dist, (ri, ci) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    keep = set()
    for r, c in clicks:
        r, c = int(round(r)), int(round(c))
        if dist[r, c] <= max_dist:
            keep.add(int(lab[ri[r, c], ci[r, c]]))
    return np.isin(lab, list(keep))


def label_per_click(mask: np.ndarray, clicks: Sequence[Click]) -> np.ndarray:
    """uint8 map: every predicted component gets the number (1, 2, ...) of its nearest click."""
    out = np.zeros(mask.shape, np.uint8)
    lab, n = _components(mask)
    if n == 0:
        return out
    pts = np.asarray(clicks, np.float64)
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == k)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        d = ((rr[None] - pts[:, :1]) ** 2 + (cc[None] - pts[:, 1:]) ** 2).min(axis=1)
        out[lab == k] = int(np.argmin(d)) + 1
    return out


class PointPromptSegmenter:
    """Loads a distill_point_prompt.py run and segments one slice from one click per kidney."""

    def __init__(self, run_dir, device: str = "auto", which: str = "best", amp: str = "none", tta=None):
        run_dir = Path(run_dir)
        self.cfg = json.loads((run_dir / "config.json").read_text())
        if self.cfg.get("prompt") != "point":
            raise SystemExit(f"{run_dir} is not a click-prompted run (train it with distill_point_prompt.py)")
        self.max_clicks = int(self.cfg.get("max_clicks", 1))
        self.n_prompt = int(self.cfg.get("n_prompt", 1) or 1)   # 2: positive + negative clicks (v3 --prompt corrective)
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else
                                   ("cpu" if device == "auto" else device))
        self.amp = amp
        c = self.cfg
        if c.get("model_module"):  # e.g. train_point_prompt_large.py (pretrained-encoder Click U-Net)
            module = importlib.import_module(c["model_module"])
            self.model = module.build_click_model(c)
        else:
            self.model = build_model(c["arch"], in_ch=c["in_ch"], img_size=c["img_size"], size=c["model_size"],
                                     **c.get("model_kwargs", {}))
        state = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        defaults = c.get("inference") or {}
        self.tta = bool(defaults.get("tta", False)) if tta is None else bool(tta)
        self.keep_clicked_default = bool(defaults.get("keep_clicked", False))
        self.size = int(c["img_size"])
        self.sigma = float(c["click_sigma"])
        self.sizes = c.get("img_size_by_modality") or {}     # v3 runs: every modality on its own grid
        self.sigmas = c.get("click_sigma_by_modality") or {}
        self.context = int(c.get("context", 0) or 0)  # 2.5D runs (train_point_prompt_v2.py): slices k-c..k+c
        pp = c.get("preprocessing") or {}
        self.ct_window = tuple(pp.get("ct_window") or (-200.0, 300.0))
        self.mri_pct = tuple(pp.get("mri_percentiles") or (0.5, 99.5))

    def use_modality(self, modality: str) -> None:
        """Grid size and click sigma of this modality (runs of train_point_prompt_v3.py read CT and MRI
        on different grids); normalize_volume calls it."""
        self.size = int(self.sizes.get(modality, self.cfg["img_size"]))
        self.sigma = float(self.sigmas.get(modality, self.cfg["click_sigma"]))

    def normalize_volume(self, data: np.ndarray, modality: str) -> np.ndarray:
        """Raw intensities -> [0, 1] exactly like the training cache (MRI percentiles are per volume,
        so pass the whole volume, not one slice)."""
        self.use_modality(modality)
        return normalize(data, modality, ct_window=self.ct_window, mri_pct=self.mri_pct)

    def context_stack(self, vol01: np.ndarray, k: int, axis: int = AXIAL_AXIS) -> np.ndarray:
        """Slices k-context..k+context (edge-clamped) of a normalised canonical volume -> (C, H, W)."""
        d = vol01.shape[axis]
        idx = [min(max(k + o, 0), d - 1) for o in range(-self.context, self.context + 1)]
        return np.stack([np.take(vol01, i, axis=axis) for i in idx])

    @torch.no_grad()
    def predict_slice(self, slice01: np.ndarray, clicks: Sequence[Click], return_grid: bool = False,
                      stack01: np.ndarray = None, neg_clicks: Sequence[Click] = ()):
        """slice01: (H, W) in [0, 1] (normalize_volume output); clicks: one (row, col) per kidney in its
        pixels. Returns the (H, W) kidney probability (and the S x S probability + grid clicks).
        2.5D runs also need stack01 = context_stack(vol01, k) (slices k-c..k+c); without it the slice
        is repeated, which works but loses the 3D context. Runs with negative clicks (n_prompt 2)
        also take positive correction clicks (more than one per kidney) and neg_clicks."""
        clicks, neg_clicks = list(clicks), list(neg_clicks)
        if neg_clicks and self.n_prompt < 2:
            raise ValueError("this model has no negative-click input (train with train_point_prompt_v3.py "
                             "--prompt corrective)")
        most = self.max_clicks if self.n_prompt < 2 else 64
        if not 1 <= len(clicks) <= most:
            raise ValueError(f"this model takes 1 to {most} positive clicks, got {len(clicks)}")
        h, w = slice01.shape
        n_img = 2 * self.context + 1
        if stack01 is None:
            stack01 = np.repeat(np.asarray(slice01, np.float32)[None], n_img, axis=0)
        elif len(stack01) != n_img:
            raise ValueError(f"this run takes {n_img} slices (context {self.context}), got {len(stack01)}")
        x = np.round(square_resize(np.asarray(stack01, np.float32), self.size, False) * 255).astype(np.uint8)
        grid_clicks = [native_to_grid(r, c, h, w, self.size) for r, c in clicks]
        n_pts = max(self.max_clicks, len(grid_clicks))
        pts = torch.zeros(1, n_pts, 2, device=self.device)
        valid = torch.zeros(1, n_pts, device=self.device)
        for j, rc in enumerate(grid_clicks):
            pts[0, j] = torch.tensor(rc)
            valid[0, j] = 1.0
        xt = torch.from_numpy(x).to(self.device)[None].float() / 255.0  # (1, C, S, S)
        with autocast_ctx(self.device, self.amp):
            if "max_clicks" in self.cfg:
                inp = make_input(xt, pts, valid, self.sigma)
            else:  # run from the first, one-click version of distill_point_prompt.py (same encoding, 1 click)
                inp = make_input(xt, pts[:, :1], valid[:, :1], self.sigma)
            if self.n_prompt == 2:
                neg = [native_to_grid(r, c, h, w, self.size) for r, c in neg_clicks]
                npt = torch.tensor(neg, dtype=torch.float32, device=self.device).view(1, len(neg), 2)
                nval = torch.ones(1, len(neg), device=self.device)
                inp = torch.cat([inp, click_heatmap(npt, nval, self.size, self.sigma).to(inp.dtype)], 1)
            logit = main_logit(self.model(inp))
            if self.tta:  # flip test-time augmentation (image and clicks flipped together)
                for dims in ([-1], [-2]):
                    logit = logit + torch.flip(main_logit(self.model(torch.flip(inp, dims))), dims)
                logit = logit / 3
        prob_grid = torch.sigmoid(logit)[0, 0].cpu().numpy()
        prob = unsquare_resize(prob_grid[None], h, w)[0]
        return (prob, prob_grid, grid_clicks) if return_grid else prob


def save_png(path: Path, slice01, labels, clicks: Sequence[Click], spacing_xy, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # canonical (x, y) slice -> radiological view: anterior up, patient right on the viewer's left
    disp = lambda a: np.asarray(a)[::-1, ::-1].T  # noqa: E731
    h, w = slice01.shape
    aspect = spacing_xy[1] / spacing_xy[0]
    colours = ["cyan", "lime"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, overlay in zip(axes, (False, True)):
        ax.imshow(disp(slice01), cmap="gray", vmin=0, vmax=1, aspect=aspect, interpolation="nearest")
        if overlay and labels.any():
            ax.imshow(np.ma.masked_where(disp(labels) == 0, disp(labels)), cmap="autumn", alpha=0.45,
                      aspect=aspect, interpolation="nearest", vmin=0, vmax=max(int(labels.max()), 1))
            ax.contour(disp(labels > 0), levels=[0.5], colors="yellow", linewidths=0.8)
        for j, (r, c) in enumerate(clicks):
            ax.plot((h - 1) - r, (w - 1) - c, marker="+", color=colours[j % 2], markersize=14, markeredgewidth=2)
        ax.set_axis_off()
    axes[0].set_title("slice + clicks")
    axes[1].set_title("predicted kidneys")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory of distill_point_prompt.py (best.pt + config.json)")
    ap.add_argument("--input", required=True, help=".nii / .nii.gz CT or MRI volume")
    ap.add_argument("--modality", required=True, choices=["CT", "MRI"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--voxel", nargs=3, type=int, action="append", metavar=("I", "J", "K"),
                   help="0-based voxel index (file order) of a click; give it once per kidney")
    g.add_argument("--axial-slice", type=int, metavar="K", help="axial slice of the RAS-reoriented volume")
    ap.add_argument("--point", nargs=2, type=float, action="append", metavar=("ROW", "COL"),
                    help="click on --axial-slice; give it once per kidney")
    ap.add_argument("--neg-voxel", nargs=3, type=int, action="append", metavar=("I", "J", "K"), default=[],
                    help="negative click (not kidney here) on the same slice; runs trained with --prompt corrective")
    ap.add_argument("--neg-point", nargs=2, type=float, action="append", metavar=("ROW", "COL"), default=[],
                    help="negative click on --axial-slice")
    ap.add_argument("--output", default=None, help="NIfTI mask to write")
    ap.add_argument("--label-per-click", action="store_true",
                    help="write label 1 / 2 for the kidney of the 1st / 2nd click instead of 1 for both")
    ap.add_argument("--png", default=None, help="PNG preview to write")
    ap.add_argument("--save-prob", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--keep-clicked-components", action=argparse.BooleanOptionalAction, default=None,
                    help="drop every predicted blob that is not under (or within ~10 grid px of) a click; "
                         "default: the run's config (on for train_point_prompt_large.py runs)")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                    help="flip test-time augmentation; default: the run's config")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.axial_slice is not None and not args.point:
        ap.error("--axial-slice needs --point ROW COL (once per kidney)")
    if args.voxel and args.point:
        ap.error("use --point only together with --axial-slice")

    seg = PointPromptSegmenter(args.run, args.device, args.checkpoint, tta=args.tta)
    keep_clicked = seg.keep_clicked_default if args.keep_clicked_components is None else args.keep_clicked_components
    orig = nib.load(args.input)
    canon = nib.as_closest_canonical(orig)
    data = np.asarray(canon.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    spacing = np.asarray(canon.header.get_zooms()[:3], dtype=np.float64)
    X, Y, Z = data.shape

    clicks: List[Click] = []
    neg_clicks: List[Click] = []
    for v in args.neg_voxel:
        if any(not 0 <= a < s for a, s in zip(v, orig.shape[:3])):
            raise SystemExit(f"--neg-voxel {v} is outside the volume {orig.shape[:3]}")
        x, y, z = original_to_canonical(v, orig)
        neg_clicks.append((float(x), float(y)))
        args.neg_slices = getattr(args, "neg_slices", set()) | {z}
    neg_clicks += [(float(r), float(c)) for r, c in args.neg_point]
    if args.voxel:
        ks = set()
        for v in args.voxel:
            if any(not 0 <= a < s for a, s in zip(v, orig.shape[:3])):
                raise SystemExit(f"--voxel {v} is outside the volume {orig.shape[:3]}")
            x, y, z = original_to_canonical(v, orig)
            clicks.append((float(x), float(y)))
            ks.add(z)
        if len(ks) > 1:
            raise SystemExit(f"the clicks lie on different axial slices {sorted(ks)} (canonical); the model "
                             f"segments one axial slice, so click both kidneys on the same slice")
        k = ks.pop()
        if getattr(args, "neg_slices", set()) - {k}:
            raise SystemExit(f"--neg-voxel clicks must lie on the same axial slice ({k}) as the positive clicks")
    else:
        k = args.axial_slice
        clicks = [(float(r), float(c)) for r, c in args.point]
    if len(clicks) > seg.max_clicks and seg.n_prompt < 2:
        raise SystemExit(f"{len(clicks)} clicks given, this model takes at most {seg.max_clicks} (one per kidney)")
    if neg_clicks and seg.n_prompt < 2:
        raise SystemExit("this run has no negative-click input; train with train_point_prompt_v3.py --prompt corrective")
    if not 0 <= k < Z or any(not (0 <= r <= X - 1 and 0 <= c <= Y - 1) for r, c in clicks):
        raise SystemExit(f"clicks {clicks} on slice {k} are outside the canonical volume {data.shape}")
    if choose_slice_axis(spacing) != AXIAL_AXIS:
        print(f"warning: voxel spacing {spacing.round(2).tolist()} - this scan was not acquired axially; the "
              f"student was trained on axial-acquired slices only, so the axial reslice may be less reliable")

    t0 = time.time()
    vol01 = seg.normalize_volume(data, args.modality)
    slice01 = np.ascontiguousarray(vol01[:, :, k])  # == multimodal_seg.data.to_slices(vol01, 2)[k]
    prob = seg.predict_slice(slice01, clicks, stack01=seg.context_stack(vol01, k) if seg.context else None,
                             neg_clicks=neg_clicks)
    mask2d = prob >= args.threshold
    if keep_clicked and mask2d.any():
        mask2d = clicked_components(mask2d, clicks, max_dist=10 * max(slice01.shape) / seg.size)
    labels = label_per_click(mask2d, clicks)
    secs = time.time() - t0
    print(f"{args.modality} axial slice {k} (canonical), {len(clicks)} click(s)"
          + (f" + {len(neg_clicks)} negative" if neg_clicks else "") + f" | {seg.size} px grid | TTA {seg.tta} | "
          f"keep clicked blobs {keep_clicked} | {secs:.2f}s")
    for j, (r, c) in enumerate(clicks, 1):
        px = int((labels == j).sum())
        on = bool(mask2d[int(round(r)), int(round(c))])
        print(f"  click {j} (row {r:.0f}, col {c:.0f}): kidney {px} px = {px * spacing[0] * spacing[1] / 100:.2f} cm^2"
              f" | click on mask: {on}")
    if not mask2d.any():
        print("  empty mask - the clicks are probably not on a kidney")

    out_slice = labels if args.label_per_click else mask2d.astype(np.uint8)
    if args.output:
        mask = np.zeros(data.shape, np.uint8)
        mask[:, :, k] = out_slice
        tr = nib.orientations.ornt_transform(nib.io_orientation(canon.affine), nib.io_orientation(orig.affine))
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        hdr = orig.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(nib.orientations.apply_orientation(mask, tr), orig.affine, hdr), str(out))
        print(f"wrote {out}")
        if args.save_prob:
            pv = np.zeros(data.shape, np.float32)
            pv[:, :, k] = prob
            pp = Path(str(out).replace(".nii", "_prob.nii"))
            nib.save(nib.Nifti1Image(nib.orientations.apply_orientation(pv, tr), orig.affine), str(pp))
            print(f"wrote {pp}")
    if args.png:
        save_png(Path(args.png), slice01, labels, clicks, spacing[:2],
                 f"{Path(args.input).name} | {args.modality} | axial slice {k} | {Path(args.run).name}")
        print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
