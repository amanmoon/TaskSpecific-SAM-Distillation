"""Volumetric segmentation metrics (Dice, IoU, precision, recall, HD95, ASSD) and post-processing."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def overlap_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum(dtype=np.int64)
    ps, gs = pred.sum(dtype=np.int64), gt.sum(dtype=np.int64)
    fp, fn = ps - tp, gs - tp
    dice = 1.0 if ps + gs == 0 else 2 * tp / (ps + gs)
    iou = 1.0 if ps + gs == 0 else tp / (tp + fp + fn)
    prec = float(tp / ps) if ps else (1.0 if gs == 0 else 0.0)
    rec = float(tp / gs) if gs else 1.0
    return dict(dice=float(dice), iou=float(iou), precision=prec, recall=rec,
                gt_voxels=int(gs), pred_voxels=int(ps))


def _surface(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(m.ndim, 1), border_value=0)


def surface_distances(pred: np.ndarray, gt: np.ndarray, spacing) -> dict:
    """HD95 and ASSD in mm (NaN if either mask is empty). Computed on the joint bounding box."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return dict(hd95=float("nan"), assd=float("nan"))
    both = pred | gt
    idx = np.where(both)
    sl = tuple(slice(max(int(i.min()) - 2, 0), int(i.max()) + 3) for i in idx)
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d_pg = dt_g[sp]
    d_gp = dt_p[sg]
    allv = np.concatenate([d_pg, d_gp])
    return dict(hd95=float(np.percentile(allv, 95)), assd=float(allv.mean()))


def keep_largest_components(mask: np.ndarray, max_components: int = 2, min_rel_size: float = 0.1) -> np.ndarray:
    """Keep up to `max_components` largest 3D connected components (two kidneys) that are at
    least `min_rel_size` of the largest one."""
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 3))
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1][:max_components]
    keep = [i + 1 for i in order if sizes[i] >= min_rel_size * sizes[order[0]]]
    return np.isin(lab, keep)


def all_metrics(pred: np.ndarray, gt: np.ndarray, spacing) -> dict:
    out = overlap_metrics(pred, gt)
    out.update(surface_distances(pred, gt, spacing))
    return out
