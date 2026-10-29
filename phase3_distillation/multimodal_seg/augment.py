"""Batched, device-side augmentation (works on CPU and GPU).

Spatial: random flips, rotation, isotropic scaling and translation via a single
affine grid_sample (image bilinear, mask bilinear + threshold).
Intensity: gamma, contrast / brightness, Gaussian noise, all clamped to [0, 1].
These modality-agnostic intensity transforms are what lets one network cope with
both CT windows and the very different MRI contrasts.

Inputs: x [B, C, H, W] (2D, C = context slices) or [B, 1, D, H, W] (3D: the same
in-plane transform is applied to every slice of a patch).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _affine(b, device, rot_deg, scale, shift, flip_p):
    ang = (torch.rand(b, device=device) * 2 - 1) * math.radians(rot_deg)
    s = torch.exp((torch.rand(b, device=device) * 2 - 1) * math.log(scale))
    fx = torch.where(torch.rand(b, device=device) < flip_p, -1.0, 1.0)
    fy = torch.where(torch.rand(b, device=device) < flip_p, -1.0, 1.0)
    tx = (torch.rand(b, device=device) * 2 - 1) * shift
    ty = (torch.rand(b, device=device) * 2 - 1) * shift
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = cos * fx
    theta[:, 0, 1] = -sin * fy
    theta[:, 1, 0] = sin * fx
    theta[:, 1, 1] = cos * fy
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    return theta


@torch.no_grad()
def augment_batch(x, y, p_spatial=0.8, rot_deg=15.0, scale=1.2, shift=0.08, flip_p=0.5,
                  p_gamma=0.5, p_contrast=0.5, p_noise=0.3, p_invert=0.0):
    """p_invert > 0 randomly inverts intensities (x -> 1 - x), which can help a single model
    generalise across MRI contrasts where kidneys appear bright (T2) or dark (T1 / opposed phase)."""
    is3d = x.dim() == 5
    if is3d:
        b, c, d, h, w = x.shape
        x2, y2 = x.reshape(b, c * d, h, w), y.reshape(b, c * d, h, w)
    else:
        b = x.shape[0]
        x2, y2 = x, y
    dev = x.device

    # spatial
    theta = _affine(b, dev, rot_deg, scale, shift, flip_p)
    keep = torch.rand(b, device=dev) >= p_spatial
    theta[keep] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev)
    grid = F.affine_grid(theta, x2.shape, align_corners=False)
    x2 = F.grid_sample(x2, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y2 = (F.grid_sample(y2, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()

    # intensity (per sample)
    shape = (b,) + (1,) * (x2.dim() - 1)
    g = torch.exp((torch.rand(shape, device=dev) * 2 - 1) * math.log(1.5))
    use = (torch.rand(shape, device=dev) < p_gamma).float()
    x2 = x2.clamp(0, 1) ** (use * g + (1 - use))
    use = (torch.rand(shape, device=dev) < p_contrast).float()
    mult = 1 + (torch.rand(shape, device=dev) * 2 - 1) * 0.25 * use
    add = (torch.rand(shape, device=dev) * 2 - 1) * 0.1 * use
    mean = x2.mean(dim=tuple(range(1, x2.dim())), keepdim=True)
    x2 = (x2 - mean) * mult + mean + add
    use = (torch.rand(shape, device=dev) < p_noise).float()
    x2 = x2 + torch.randn_like(x2) * torch.rand(shape, device=dev) * 0.05 * use
    x2 = x2.clamp(0, 1)
    if p_invert > 0:
        inv = (torch.rand(shape, device=dev) < p_invert).float()
        x2 = inv * (1 - x2) + (1 - inv) * x2

    if is3d:
        return x2.reshape(b, c, d, h, w), y2.reshape(b, c, d, h, w)
    return x2, y2
