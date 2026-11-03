#!/usr/bin/env python3
"""Segment both kidneys in a CT or MRI NIfTI volume with a trained multi-modal model.

The same checkpoint works for both modalities; --modality only selects the
intensity normalisation (CT: HU window, MRI: percentile clip), exactly as in
prepare_multimodal_data.py.

Example
-------
    python predict_nifti.py --run runs/multimodal_256/unet --modality MRI \
        --input ../data/MRI/.../s0001/mri.nii --output preds/s0001_kidneys.nii.gz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from multimodal_seg.data import choose_slice_axis, from_slices, normalize, square_resize, to_slices, unsquare_resize
from multimodal_seg.inference import load_run, predict_case
from multimodal_seg.metrics import keep_largest_components


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory containing best.pt + config.json")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--modality", required=True, choices=["CT", "MRI"])
    ap.add_argument("--ct-window", nargs=2, type=float, default=[-200.0, 300.0])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-postprocess", action="store_true", help="skip keep-two-largest-components")
    ap.add_argument("--save-prob", action="store_true", help="also write the probability map")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    model, cfg, _ = load_run(Path(args.run), device)
    size = cfg["img_size"]

    orig = nib.load(args.input)
    canon = nib.as_closest_canonical(orig)
    data = np.asarray(canon.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    spacing = np.asarray(canon.header.get_zooms()[:3])
    axis = choose_slice_axis(spacing)
    img = normalize(data, args.modality, ct_window=tuple(args.ct_window))
    stack = to_slices(img, axis)
    h, w = stack.shape[1:]
    vol = np.round(square_resize(stack, size, False) * 255).astype(np.uint8)

    t0 = time.time()
    prob = predict_case(model, cfg, vol, device)
    prob_native = from_slices(unsquare_resize(prob, h, w), axis)
    mask = prob_native >= args.threshold
    if not args.no_postprocess:
        mask = keep_largest_components(mask)
    print(f"{cfg['arch']}: {mask.sum()} kidney voxels "
          f"({mask.sum() * float(np.prod(spacing)) / 1000:.1f} mL) in {time.time() - t0:.1f}s")

    # back to the input's original voxel orientation
    tr = nib.orientations.ornt_transform(nib.io_orientation(canon.affine), nib.io_orientation(orig.affine))
    out_mask = nib.orientations.apply_orientation(mask.astype(np.uint8), tr)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(out_mask, orig.affine, orig.header), str(out))
    if args.save_prob:
        p = nib.orientations.apply_orientation(prob_native.astype(np.float32), tr)
        nib.save(nib.Nifti1Image(p, orig.affine), str(out).replace(".nii", "_prob.nii"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
