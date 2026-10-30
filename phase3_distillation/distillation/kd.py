"""Student side of the distillation: dataset with teacher targets, joint augmentation, losses, hooks."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from multimodal_seg.augment import _affine
from multimodal_seg.data import MODALITY_ID, SliceDataset, stack_context

from .targets import TeacherStore
from .teacher import FILL_LOGIT


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class KDSliceDataset(SliceDataset):
    """multimodal_seg.data.SliceDataset + teacher soft masks (+ optional teacher features).

    Item: x (2k+1, S, S), y (1, S, S), t (1, S, S) teacher logits, w_kd scalar,
          f (C, G, G) teacher features (or (0,)), w_feat scalar, modality id

    w_kd = 0 where the teacher is unreliable or absent on a kidney slice, so only the GT term
    trains there:  teacher Dice vs GT < min_teacher_dice, or a GT slice the teacher was not
    prompted on (tiny fragments), or a case without exported targets.
    Slices outside the exported kidney range get t = FILL (background), which equals GT there.
    """

    def __init__(self, cases, context: int, mask_store: TeacherStore, feat_store: Optional[TeacherStore] = None,
                 min_teacher_dice: float = 0.5):
        super().__init__(cases, context)
        self.size = self.imgs[0].shape[-1] if self.imgs else 0
        midx = mask_store.index()
        self.t_info = [midx.get((c.modality, c.case_id)) for c in self.cases]
        self.t_ok = []
        for info in self.t_info:
            if info is None:
                self.t_ok.append(None)
                continue
            sd = np.asarray(info.get("slice_dice", [-1] * info["n"]), np.float32)
            pr = np.asarray(info.get("prompted", [1] * info["n"]), bool)
            self.t_ok.append(pr & (sd >= min_teacher_dice))
        self.n_missing_teacher = sum(i is None for i in self.t_info)
        self.f_info = None
        self.feat_shape = None
        if feat_store is not None:
            fidx = feat_store.index()
            self.f_info = [fidx.get((c.modality, c.case_id)) for c in self.cases]
            meta = feat_store.meta()
            self.feat_shape = (int(meta["channels"]), int(meta["grid"]), int(meta["grid"]))
        self._open_teacher()

    # memmaps are re-opened in each DataLoader worker instead of being pickled (see
    # multimodal_seg.data._MemmapPicklingMixin) - otherwise every worker copies all teacher arrays
    _mmap_attrs = ("imgs", "msks", "t_arr", "f_arr")

    def _open(self):
        super()._open()
        self._open_teacher()

    def _open_teacher(self):
        t_info = getattr(self, "t_info", None)
        if t_info is None:  # called from SliceDataset.__init__, before the teacher index exists
            return
        self.t_arr = [np.load(i["path"], mmap_mode="r") if i else None for i in t_info]
        f_info = getattr(self, "f_info", None)
        self.f_arr = [np.load(i["path"], mmap_mode="r") if i else None for i in f_info] if f_info is not None else None

    def kd_coverage(self):
        """(kidney slices with a usable teacher target, kidney slices) over the dataset."""
        good = tot = 0
        for ci, (c, m) in enumerate(zip(self.cases, self.msks)):
            pos = np.asarray(m.reshape(m.shape[0], -1).max(axis=1)) > 0
            tot += int(pos.sum())
            info, ok = self.t_info[ci], self.t_ok[ci]
            if info is None:
                continue
            z = np.arange(m.shape[0])
            inside = (z >= info["z0"]) & (z < info["z0"] + info["n"])
            okz = np.zeros(m.shape[0], bool)
            okz[inside] = ok[z[inside] - info["z0"]]
            good += int((pos & okz).sum())
        return good, tot

    def __getitem__(self, i):
        ci, z = self.items[i]
        img = stack_context(self.imgs[ci], z, self.context).astype(np.float32) / 255.0
        msk = self.msks[ci][z][None].astype(np.float32)
        info = self.t_info[ci]
        has_gt = bool(msk.any())
        if info is not None and info["z0"] <= z < info["z0"] + info["n"]:
            k = z - info["z0"]
            t = np.asarray(self.t_arr[ci][k], np.float32)[None]
            w = 1.0 if (self.t_ok[ci][k] or not has_gt) else 0.0
        else:
            t = np.full((1, self.size, self.size), FILL_LOGIT, np.float32)
            w = 0.0 if (has_gt or info is None) else 1.0
        if self.f_arr is not None:
            fi = self.f_info[ci]
            if fi is not None and fi["z0"] <= z < fi["z0"] + fi["n"]:
                f = np.asarray(self.f_arr[ci][z - fi["z0"]], np.float32)
                wf = 1.0
            else:
                f = np.zeros(self.feat_shape, np.float32)
                wf = 0.0
        else:
            f, wf = np.zeros((0,), np.float32), 0.0
        return (torch.from_numpy(img), torch.from_numpy(msk), torch.from_numpy(t), torch.tensor(w),
                torch.from_numpy(f), torch.tensor(wf), MODALITY_ID[self.cases[ci].modality])


# ---------------------------------------------------------------------------
# Augmentation applied identically to image, GT, teacher logits and teacher features
# ---------------------------------------------------------------------------


@torch.no_grad()
def augment_kd(x, y, t, f=None, p_spatial=0.8, rot_deg=15.0, scale=1.2, shift=0.08, flip_p=0.5,
               p_gamma=0.5, p_contrast=0.5, p_noise=0.3, p_invert=0.0):
    """Same transforms and parameters as multimodal_seg.augment.augment_batch (2D), with the
    spatial warp also applied to the teacher targets. Teacher logits are resampled around the
    background value so padded borders stay 'background' (not logit 0 = p 0.5)."""
    b = x.shape[0]
    dev = x.device
    theta = _affine(b, dev, rot_deg, scale, shift, flip_p)
    keep = torch.rand(b, device=dev) >= p_spatial
    theta[keep] = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device=dev)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()
    t = F.grid_sample(t - FILL_LOGIT, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + FILL_LOGIT
    if f is not None and f.numel():
        gf = F.affine_grid(theta, (b, f.shape[1]) + tuple(f.shape[-2:]), align_corners=False)
        f = F.grid_sample(f, gf, mode="bilinear", padding_mode="zeros", align_corners=False)

    shape = (b, 1, 1, 1)
    g = torch.exp((torch.rand(shape, device=dev) * 2 - 1) * math.log(1.5))
    use = (torch.rand(shape, device=dev) < p_gamma).float()
    x = x.clamp(0, 1) ** (use * g + (1 - use))
    use = (torch.rand(shape, device=dev) < p_contrast).float()
    mult = 1 + (torch.rand(shape, device=dev) * 2 - 1) * 0.25 * use
    add = (torch.rand(shape, device=dev) * 2 - 1) * 0.1 * use
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * mult + mean + add
    use = (torch.rand(shape, device=dev) < p_noise).float()
    x = x + torch.randn_like(x) * torch.rand(shape, device=dev) * 0.05 * use
    x = x.clamp(0, 1)
    if p_invert > 0:
        inv = (torch.rand(shape, device=dev) < p_invert).float()
        x = inv * (1 - x) + (1 - inv) * x
    return x, y, t, f


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def _bin_entropy(q: torch.Tensor) -> torch.Tensor:
    q = q.clamp(1e-6, 1 - 1e-6)
    return -(q * q.log() + (1 - q) * (1 - q).log())


def kd_loss(s_logit: torch.Tensor, t_logit: torch.Tensor, w: torch.Tensor, temperature: float = 2.0,
            dice_weight: float = 1.0, smooth: float = 1.0):
    """Pixel-wise soft-target distillation for a binary (sigmoid) segmenter.

    kl   : T^2 * KL( Bern(sigmoid(t/T)) || Bern(sigmoid(s/T)) ), mean over pixels of weighted samples
    dice : batch soft Dice between sigmoid(s) and the teacher probability sigmoid(t)
    Returns (total, kl, dice). Samples with w = 0 do not contribute.
    """
    s_logit, t_logit = s_logit.float(), t_logit.float()
    w = w.float().view(-1)
    wsum = w.sum()
    if wsum <= 0:
        z = s_logit.sum() * 0.0
        return z, z.detach(), z.detach()
    T = temperature
    q_T = torch.sigmoid(t_logit / T)
    bce = F.binary_cross_entropy_with_logits(s_logit / T, q_T, reduction="none")
    kl = ((bce - _bin_entropy(q_T)).mean(dim=(1, 2, 3)) * w).sum() / wsum * (T * T)
    p, q = torch.sigmoid(s_logit), torch.sigmoid(t_logit)
    wv = w.view(-1, 1, 1, 1)
    inter = (wv * p * q).sum()
    dice = 1 - (2 * inter + smooth) / ((wv * (p + q)).sum() + smooth)
    return kl + dice_weight * dice, kl.detach(), dice.detach()


def feature_loss(s_feat: torch.Tensor, t_feat: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity per spatial location, averaged over valid samples."""
    if s_feat.shape[-2:] != t_feat.shape[-2:]:
        s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode="bilinear", align_corners=False)
    w = w.float().view(-1)
    if w.sum() <= 0:
        return s_feat.sum() * 0.0
    cos = F.cosine_similarity(s_feat.float(), t_feat.float(), dim=1, eps=1e-6)  # (B, G, G)
    return ((1 - cos).mean(dim=(1, 2)) * w).sum() / w.sum()


# ---------------------------------------------------------------------------
# Student feature hook + adapter
# ---------------------------------------------------------------------------

# stride-16 bottleneck of each 2D architecture in multimodal_seg.models
FEATURE_LAYERS = {
    "unet": "enc.4",
    "attention_unet": "enc.4",
    "resunet": "enc.3",
    "unetpp": "nodes.4_0",
}


class FeatureTap:
    """Forward hook that keeps the output of one student module (the bottleneck)."""

    def __init__(self, model: nn.Module, layer: str):
        self.layer = layer
        self.out = None
        self.handle = model.get_submodule(layer).register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self.out = out

    def remove(self):
        self.handle.remove()


class FeatureAdapter(nn.Module):
    """1x1 projection from student bottleneck channels to teacher channels (training only)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cin, 1, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
                                  nn.Conv2d(cin, cout, 1))

    def forward(self, x):
        return self.proj(x)
