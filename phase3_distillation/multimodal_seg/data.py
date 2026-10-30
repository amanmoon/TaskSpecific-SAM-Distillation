"""Data discovery, NIfTI preprocessing, slice cache and PyTorch datasets.

Both modalities are converted to the same representation so ONE network can be
trained on CT and MRI together:

  1. load image + kidney mask(s), reorient to canonical RAS
  2. CT: kidney label (AbdomenCT-1K label 2);  MRI: kidney_left | kidney_right
  3. intensity -> [0, 1]  (CT: fixed HU window, MRI: per-volume percentile clip)
  4. slice along the acquisition axis (the axis with the thickest spacing; axial
     when the voxel grid is ~isotropic). This keeps every 2D slice at native
     in-plane resolution for axial, coronal and sagittal MRI alike.
  5. pad each slice to a square and resize to S x S, store as uint8 .npy

The native-resolution ground truth is stored (bit-packed) for every val/test
case so the benchmark can compute metrics in the original voxel space.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    import nibabel as nib
except ImportError:  # pragma: no cover
    nib = None

MODALITIES = ("CT", "MRI")
MODALITY_ID = {"CT": 0, "MRI": 1}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _strip_nii(name: str) -> str:
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


def discover_ct(ct_root: Path, subtasks: Sequence[str] = ("Subtask1",)) -> List[dict]:
    """AbdomenCT-1K: <Subtask>/TrainImage/train_XXXX_0000.nii.gz <-> <Subtask>/TrainMask/train_XXXX.nii.gz"""
    cases = []
    for sub in subtasks:
        img_dir = ct_root / sub / "TrainImage"
        msk_dir = ct_root / sub / "TrainMask"
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.glob("*.nii*")):
            stem = _strip_nii(img.name)
            if stem.endswith("_0000"):
                stem = stem[:-5]
            for ext in (".nii.gz", ".nii"):
                msk = msk_dir / f"{stem}{ext}"
                if msk.exists():
                    cid = stem if sub == "Subtask1" else f"{sub.lower()}_{stem}"
                    cases.append(dict(modality="CT", case_id=cid, image=str(img), masks=[str(msk)]))
                    break
    return cases


def discover_mri(mri_root: Path) -> List[dict]:
    """TotalSegmentator-MRI: sXXXX/mri.nii(.gz) + sXXXX/segmentations/kidney_{left,right}.nii(.gz)"""
    cases = []
    for seg_dir in sorted(mri_root.rglob("segmentations")):
        subj = seg_dir.parent
        img = next((subj / n for n in ("mri.nii.gz", "mri.nii") if (subj / n).exists()), None)
        if img is None:
            continue
        masks = []
        for side in ("left", "right"):
            m = next((seg_dir / f"kidney_{side}{e}" for e in (".nii.gz", ".nii") if (seg_dir / f"kidney_{side}{e}").exists()), None)
            if m is not None:
                masks.append(str(m))
        if masks:
            cases.append(dict(modality="MRI", case_id=subj.name, image=str(img), masks=masks))
    return cases


# ---------------------------------------------------------------------------
# Loading / normalisation
# ---------------------------------------------------------------------------


def load_canonical(path: str):
    img = nib.as_closest_canonical(nib.load(path))
    return img


def load_case_arrays(case: dict, ct_label: int = 2):
    """Return (image float32, kidney mask uint8, spacing (3,)) in canonical RAS voxel order."""
    im = load_canonical(case["image"])
    data = np.asarray(im.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    mask = np.zeros(data.shape, dtype=np.uint8)
    for mp in case["masks"]:
        m = np.asarray(load_canonical(mp).dataobj)
        if m.ndim == 4:
            m = m[..., 0]
        if m.shape != data.shape:
            raise ValueError(f"{case['case_id']}: mask {m.shape} != image {data.shape}")
        mask |= ((m == ct_label) if case["modality"] == "CT" else (m > 0)).astype(np.uint8)
    spacing = np.asarray(im.header.get_zooms()[:3], dtype=np.float32)
    return data, mask, spacing


def normalize(data: np.ndarray, modality: str, ct_window=(-200.0, 300.0), mri_pct=(0.5, 99.5)) -> np.ndarray:
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if modality == "CT":
        lo, hi = ct_window
    else:
        fg = data[data > data.min()]
        if fg.size < 100:
            fg = data.ravel()
        lo, hi = np.percentile(fg, mri_pct)
        if hi <= lo:
            hi = lo + 1.0
    return np.clip((data - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def choose_slice_axis(spacing: np.ndarray, aniso_ratio: float = 1.2) -> int:
    sp = np.asarray(spacing, dtype=np.float64)
    if sp.max() / max(sp.min(), 1e-6) < aniso_ratio:
        return 2  # ~isotropic: default to axial
    # thickest axis = acquisition (through-plane) axis; prefer axial (2) on ties
    cands = [a for a in range(3) if abs(sp[a] - sp.max()) < 1e-3]
    return 2 if 2 in cands else cands[0]


def to_slices(vol: np.ndarray, axis: int) -> np.ndarray:
    """(X, Y, Z) canonical -> (D, H, W) with D along `axis`."""
    return np.ascontiguousarray(np.moveaxis(vol, axis, 0))


def from_slices(vol: np.ndarray, axis: int) -> np.ndarray:
    return np.moveaxis(vol, 0, axis)


def square_resize(stack: np.ndarray, size: int, is_mask: bool, chunk: int = 64) -> np.ndarray:
    """(D, H, W) -> (D, size, size): centre-pad to square, then resize."""
    d, h, w = stack.shape
    p = max(h, w)
    out = np.empty((d, size, size), dtype=np.float32)
    ph, pw = (p - h) // 2, (p - w) // 2
    for s in range(0, d, chunk):
        t = torch.from_numpy(np.ascontiguousarray(stack[s:s + chunk], dtype=np.float32))[:, None]
        t = F.pad(t, (pw, p - w - pw, ph, p - h - ph))
        if is_mask:
            t = F.interpolate(t, size=(size, size), mode="area") if p > size else F.interpolate(t, size=(size, size), mode="nearest")
            t = (t >= 0.5).float()
        else:
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=p > size)
        out[s:s + chunk] = t[:, 0].numpy()
    return out


def unsquare_resize(prob: np.ndarray, h: int, w: int, chunk: int = 32) -> np.ndarray:
    """Inverse of square_resize for predictions: (D, S, S) float -> (D, h, w) float32."""
    d = prob.shape[0]
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    out = np.empty((d, h, w), dtype=np.float32)
    for s in range(0, d, chunk):
        t = torch.from_numpy(np.ascontiguousarray(prob[s:s + chunk], dtype=np.float32))[:, None]
        t = F.interpolate(t, size=(p, p), mode="bilinear", align_corners=False)
        out[s:s + chunk] = t[:, 0, ph:ph + h, pw:pw + w].numpy()
    return out


# ---------------------------------------------------------------------------
# Cache index
# ---------------------------------------------------------------------------


@dataclass
class CachedCase:
    modality: str
    case_id: str
    split: str
    img_path: str
    msk_path: str
    gt_path: Optional[str]
    axis: int
    canon_shape: List[int]
    spacing: List[float]
    fg_voxels: int
    n_slices: int
    fg_slices: List[int]  # [first, last] slice index containing kidney (cache axis)

    @property
    def slice_hw(self):
        sh = [s for i, s in enumerate(self.canon_shape) if i != self.axis]
        return sh[0], sh[1]

    def spacing_slices(self):
        """Spacing in (D, H, W) order."""
        sp = list(self.spacing)
        return [sp[self.axis]] + [s for i, s in enumerate(sp) if i != self.axis]


def load_index(cache_dir: Path) -> List[CachedCase]:
    meta = json.loads((Path(cache_dir) / "index.json").read_text())
    cases = []
    for c in meta["cases"]:
        c = dict(c)
        for k in ("img_path", "msk_path", "gt_path"):
            if c.get(k):
                c[k] = str(Path(cache_dir) / c[k])
        cases.append(CachedCase(**c))
    return cases


def load_cache_meta(cache_dir: Path) -> dict:
    meta = json.loads((Path(cache_dir) / "index.json").read_text())
    meta.pop("cases")
    return meta


def load_native_gt(case: CachedCase) -> np.ndarray:
    z = np.load(case.gt_path)
    flat = np.unpackbits(z["bits"])[: int(np.prod(z["shape"]))]
    return flat.reshape(tuple(z["shape"])).astype(bool)


def select(cases: Sequence[CachedCase], split=None, modalities=None) -> List[CachedCase]:
    out = []
    for c in cases:
        if split is not None and c.split != split:
            continue
        if modalities is not None and c.modality not in modalities:
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def stack_context(vol: np.ndarray, z: int, context: int) -> np.ndarray:
    """2.5D input: slices z-context..z+context (edge-clamped) -> (2*context+1, S, S)."""
    d = vol.shape[0]
    idx = [min(max(z + o, 0), d - 1) for o in range(-context, context + 1)]
    return vol[idx]


class _MemmapPicklingMixin:
    """Keep memory-mapped arrays out of pickles.

    DataLoader workers receive the dataset by pickling whenever the multiprocessing start method
    is not 'fork' (Python >= 3.14 on Linux defaults to 'forkserver'; macOS / Windows use 'spawn').
    Pickling a np.memmap copies the WHOLE array, so every worker would get a private in-RAM copy
    of the entire cache. Instead, only paths are sent and each worker re-opens its memmaps."""

    _mmap_attrs = ("imgs", "msks")

    def _open(self):
        self.imgs = [np.load(c.img_path, mmap_mode="r") for c in self.cases]
        self.msks = [np.load(c.msk_path, mmap_mode="r") for c in self.cases]

    def __getstate__(self):
        state = self.__dict__.copy()
        for k in self._mmap_attrs:
            state[k] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()


class SliceDataset(_MemmapPicklingMixin, Dataset):
    """2.5D slice dataset over cached volumes (memory-mapped)."""

    def __init__(self, cases: Sequence[CachedCase], context: int = 1, neg_margin: int = 0):
        self.cases = list(cases)
        self.context = context
        self._open()
        self.items = []      # (case_idx, z)
        self.is_pos = []
        self.modality = []
        for ci, (c, m) in enumerate(zip(self.cases, self.msks)):
            fg = np.asarray(m.reshape(m.shape[0], -1).max(axis=1)) > 0
            for z in range(m.shape[0]):
                self.items.append((ci, z))
                self.is_pos.append(bool(fg[z]))
                self.modality.append(c.modality)

    def __len__(self):
        return len(self.items)

    def sampling_weights(self, pos_frac: float = 0.67, modality_balance: bool = True) -> torch.Tensor:
        """Per-item weights: each modality gets equal total mass (if balanced) and, within a
        modality, kidney slices get `pos_frac` of the mass."""
        is_pos = np.asarray(self.is_pos)
        mods = np.asarray(self.modality)
        w = np.zeros(len(self.items), dtype=np.float64)
        present = [m for m in MODALITIES if (mods == m).any()]
        for m in present:
            sel = mods == m
            mass = 1.0 / len(present) if modality_balance else sel.mean()
            pos, neg = sel & is_pos, sel & ~is_pos
            pf = pos_frac if neg.any() else 1.0
            if pos.any():
                w[pos] = mass * pf / pos.sum()
            if neg.any():
                w[neg] = mass * (1 - pf) / neg.sum() if pos.any() else mass / neg.sum()
        return torch.from_numpy(w)

    def __getitem__(self, i):
        ci, z = self.items[i]
        img = stack_context(self.imgs[ci], z, self.context).astype(np.float32) / 255.0
        msk = self.msks[ci][z][None].astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(msk), MODALITY_ID[self.cases[ci].modality]


class PatchDataset3D(_MemmapPicklingMixin, Dataset):
    """Random depth patches (full in-plane S x S) for the 3D U-Net."""

    def __init__(self, cases: Sequence[CachedCase], patch_depth: int = 32, samples_per_epoch: int = 1000,
                 pos_frac: float = 0.67, seed: int = 0):
        self.cases = list(cases)
        self.pd = patch_depth
        self.n = samples_per_epoch
        self.pos_frac = pos_frac
        self._open()
        mods = [c.modality for c in self.cases]
        present = sorted(set(mods))
        self.case_w = np.array([1.0 / (len(present) * mods.count(m)) for m in mods])
        self.case_w /= self.case_w.sum()
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((self.rng.integers(1 << 31), i))
        ci = rng.choice(len(self.cases), p=self.case_w)
        c, img, msk = self.cases[ci], self.imgs[ci], self.msks[ci]
        d = img.shape[0]
        if rng.random() < self.pos_frac and c.fg_slices[1] >= c.fg_slices[0]:
            zc = rng.integers(c.fg_slices[0], c.fg_slices[1] + 1)
        else:
            zc = rng.integers(0, d)
        z0 = int(np.clip(zc - self.pd // 2, 0, max(d - self.pd, 0)))
        x = np.zeros((self.pd,) + img.shape[1:], dtype=np.float32)
        y = np.zeros((self.pd,) + img.shape[1:], dtype=np.float32)
        n = min(self.pd, d - z0)
        x[:n] = img[z0:z0 + n] / 255.0
        y[:n] = msk[z0:z0 + n]
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None], MODALITY_ID[c.modality]


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
