"""Fine-tuned SAM2 teacher: loading, cache-aligned preprocessing, prompts and batched inference.

Geometry
--------
The multimodal cache stores every case as a (D, S, S) stack: canonical RAS volume -> slices
along the acquisition axis -> centre-pad to a square -> resize to S x S.  The teacher needs
1024 x 1024 inputs, so we repeat exactly the same steps with 1024 instead of S (from the raw
NIfTI by default, so the teacher sees native detail rather than an upsampled 256 px slice).
SAM2's 256 x 256 low-res mask covers the same padded square, so resizing it to S x S lands
pixel-aligned on the cached slice. For S = 256 no resize is needed at all.

Prompts
-------
One box per kidney component (connected component of each GT instance mask, largest first),
the same "separate box per kidney" prompting that won the Phase-1 benchmark and that
finetune_sam.py validated with. Per-kidney logits are merged with a pixel-wise max.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from multimodal_seg.data import CachedCase, load_canonical, normalize, square_resize, to_slices

LOGIT_CLIP = 20.0         # teacher logits are clipped to +/- this before saving (fp16-safe)
FILL_LOGIT = -LOGIT_CLIP  # "certainly background": slices with no kidney / no teacher prompt

DEFAULT_CT_ROOT = Path("CT") / "AbdomenCT-1K"
DEFAULT_MRI_ROOT = Path("MRI") / "TotalsegmentatorMRI_dataset_v300" / "Totalsegmentator_dataset_v300"


# ---------------------------------------------------------------------------
# Device / precision
# ---------------------------------------------------------------------------


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def resolve_amp(amp: str, device: torch.device) -> str:
    if amp != "auto":
        return amp
    if device.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "none"


def autocast(device: torch.device, amp: str):
    if device.type == "cuda" and amp in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Intensity normalisation used for the TEACHER input
# ---------------------------------------------------------------------------


def _window(data: np.ndarray, lo: float, hi: float) -> np.ndarray:
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip((data - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


@dataclass
class TeacherNorm:
    """How raw intensities are mapped to [0, 1] before they go to SAM2.

    The teacher should see what it saw during fine-tuning. finetune_sam.py read slices that
    prepare_data.py had already normalised; the Phase-1 benchmark scripts used a fixed
    centre-50 / width-400 window ([-150, 250]) for BOTH modalities. Because that preprocessing
    is not in this folder, run `check_teacher_outputs.py probe` once: it measures teacher Dice
    for several candidates and writes the best one to a JSON file you pass via --norm-config.
    """

    ct_window: Tuple[float, float] = (-150.0, 250.0)
    mri: str = "percentile"                       # percentile | window | minmax
    mri_window: Tuple[float, float] = (-150.0, 250.0)
    mri_pct: Tuple[float, float] = (0.5, 99.5)

    def apply(self, data: np.ndarray, modality: str) -> np.ndarray:
        if modality == "CT":
            return _window(data, *self.ct_window)
        if self.mri == "window":
            return _window(data, *self.mri_window)
        if self.mri == "minmax":
            d = np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            lo, hi = float(d.min()), float(d.max())
            return _window(d, lo, hi if hi > lo else lo + 1.0)
        if self.mri == "percentile":
            return normalize(data, "MRI", mri_pct=tuple(self.mri_pct))
        raise ValueError(f"unknown MRI normalisation '{self.mri}'")

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "TeacherNorm":
        d = dict(d)
        for k in ("ct_window", "mri_window", "mri_pct"):
            if k in d:
                d[k] = tuple(float(x) for x in d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        mri = {"window": f"window {list(self.mri_window)}", "minmax": "min-max",
               "percentile": f"percentile {list(self.mri_pct)}"}[self.mri]
        return f"CT window {list(self.ct_window)} | MRI {mri}"


def add_norm_args(ap) -> None:
    g = ap.add_argument_group("teacher input normalisation")
    g.add_argument("--norm-config", default=None,
                   help="JSON written by `check_teacher_outputs.py probe` (overrides the flags below)")
    g.add_argument("--ct-window", nargs=2, type=float, default=[-150.0, 250.0],
                   help="CT HU window for the teacher (benchmark_CT.py default: centre 50, width 400)")
    g.add_argument("--mri-norm", choices=["percentile", "window", "minmax"], default="percentile")
    g.add_argument("--mri-window", nargs=2, type=float, default=[-150.0, 250.0])
    g.add_argument("--mri-pct", nargs=2, type=float, default=[0.5, 99.5])


def norm_from_args(args) -> TeacherNorm:
    if getattr(args, "norm_config", None):
        d = json.loads(Path(args.norm_config).read_text())
        return TeacherNorm.from_dict(d.get("norm", d))
    return TeacherNorm(ct_window=tuple(args.ct_window), mri=args.mri_norm,
                       mri_window=tuple(args.mri_window), mri_pct=tuple(args.mri_pct))


# ---------------------------------------------------------------------------
# Raw-data lookup (the cache index does not keep source paths)
# ---------------------------------------------------------------------------


def _first_existing(paths: Sequence[Path]) -> Optional[Path]:
    return next((p for p in paths if p.exists()), None)


def find_raw_case(cc: CachedCase, data_root: Path, ct_root: Optional[Path] = None,
                  mri_root: Optional[Path] = None) -> dict:
    """Locate the NIfTI image + kidney mask files of a cached case (same naming rules as
    multimodal_seg.data.discover_ct / discover_mri)."""
    data_root = Path(data_root)
    if cc.modality == "CT":
        root = Path(ct_root) if ct_root else data_root / DEFAULT_CT_ROOT
        sub, stem = "Subtask1", cc.case_id
        if cc.case_id.startswith("subtask"):
            pre, stem = cc.case_id.split("_", 1)
            sub = "Subtask" + pre[len("subtask"):]
        img = _first_existing([root / sub / "TrainImage" / f"{stem}{s}" for s in
                               ("_0000.nii.gz", "_0000.nii", ".nii.gz", ".nii")])
        msk = _first_existing([root / sub / "TrainMask" / f"{stem}{e}" for e in (".nii.gz", ".nii")])
        if img is None or msk is None:
            raise FileNotFoundError(f"CT {cc.case_id}: image/mask not found under {root / sub}")
        return dict(modality="CT", case_id=cc.case_id, image=str(img), masks=[str(msk)])
    root = Path(mri_root) if mri_root else data_root / DEFAULT_MRI_ROOT
    subj = root / cc.case_id
    img = _first_existing([subj / "mri.nii.gz", subj / "mri.nii"])
    masks = [m for side in ("left", "right") for m in
             [_first_existing([subj / "segmentations" / f"kidney_{side}{e}" for e in (".nii.gz", ".nii")])] if m]
    if img is None or not masks:
        raise FileNotFoundError(f"MRI {cc.case_id}: mri.nii(.gz) / kidney masks not found under {subj}")
    return dict(modality="MRI", case_id=cc.case_id, image=str(img), masks=[str(m) for m in masks])


def load_raw_instances(raw: dict, ct_label: int = 2):
    """Like multimodal_seg.data.load_case_arrays, but keeps every kidney mask file separate
    (MRI: left / right) so each kidney gets its own prompt."""
    im = load_canonical(raw["image"])
    data = np.asarray(im.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    inst = []
    for mp in raw["masks"]:
        m = np.asarray(load_canonical(mp).dataobj)
        if m.ndim == 4:
            m = m[..., 0]
        if m.shape != data.shape:
            raise ValueError(f"{raw['case_id']}: mask {m.shape} != image {data.shape}")
        inst.append(((m == ct_label) if raw["modality"] == "CT" else (m > 0)).astype(np.uint8))
    spacing = np.asarray(im.header.get_zooms()[:3], dtype=np.float32)
    return data, inst, spacing


# ---------------------------------------------------------------------------
# Cache-aligned teacher-resolution slices
# ---------------------------------------------------------------------------


class CaseSlicer:
    """Gives teacher-resolution image slices + per-instance kidney masks for any cache slice
    index z, with exactly the geometry of the cached (D, S, S) stack.

    source="raw"   : re-read the NIfTI (native in-plane detail, teacher-specific normalisation)
    source="cache" : upsample the cached uint8 slices (no raw data needed, lower quality,
                     uses the cache's own normalisation)
    """

    def __init__(self, cc: CachedCase, source: str, norm: TeacherNorm, data_root: Path,
                 ct_root=None, mri_root=None):
        self.cc = cc
        self.source = source
        if source == "raw":
            raw = find_raw_case(cc, data_root, ct_root, mri_root)
            data, inst, _ = load_raw_instances(raw)
            if list(data.shape) != list(cc.canon_shape):
                raise ValueError(f"{cc.modality} {cc.case_id}: raw shape {list(data.shape)} != cached "
                                 f"{cc.canon_shape} - was the cache built from different data?")
            self.img = to_slices(norm.apply(data, cc.modality), cc.axis)
            del data
            self.inst = [to_slices(m, cc.axis) for m in inst]
            self.scale = 1.0
        elif source == "cache":
            self.img = np.load(cc.img_path, mmap_mode="r")
            self.inst = [np.load(cc.msk_path, mmap_mode="r")]
            self.scale = 1.0 / 255.0
        else:
            raise ValueError(source)
        self.depth = self.img.shape[0]

    def images(self, zs: Sequence[int], size: int) -> np.ndarray:
        """(len(zs), size, size) float32 in [0, 1]."""
        stack = np.asarray(self.img[list(zs)], dtype=np.float32) * self.scale
        return np.clip(square_resize(stack, size, is_mask=False), 0.0, 1.0)

    def instances(self, zs: Sequence[int], size: int) -> List[np.ndarray]:
        """One (len(zs), size, size) uint8 mask per kidney instance."""
        return [square_resize(np.asarray(m[list(zs)], dtype=np.float32), size, is_mask=True).astype(np.uint8)
                for m in self.inst]


def kidney_boxes(instance_masks: Sequence[np.ndarray], min_area: int = 32, max_prompts: int = 4,
                 pad: int = 2) -> List[List[float]]:
    """Boxes [x0, y0, x1, y1] (pixel coords of the given masks) for every connected component of
    every instance mask with >= min_area pixels, largest first, at most max_prompts."""
    from scipy import ndimage

    comps = []
    for m in instance_masks:
        if not m.any():
            continue
        lab, n = ndimage.label(m)
        if n == 0:
            continue
        areas = np.bincount(lab.ravel())[1:]
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None or areas[i] < min_area:
                continue
            ys, xs = sl
            comps.append((int(areas[i]), xs.start, ys.start, xs.stop - 1, ys.stop - 1))
    comps.sort(key=lambda c: -c[0])
    h, w = instance_masks[0].shape[-2:]
    boxes = []
    for _, x0, y0, x1, y1 in comps[:max_prompts]:
        boxes.append([float(max(x0 - pad, 0)), float(max(y0 - pad, 0)),
                      float(min(x1 + pad, w - 1)), float(min(y1 + pad, h - 1))])
    return boxes


# ---------------------------------------------------------------------------
# Teacher model
# ---------------------------------------------------------------------------


@dataclass
class TeacherInfo:
    checkpoint: str
    input_size: int
    low_res: int
    image_mean: List[float] = field(default_factory=list)
    image_std: List[float] = field(default_factory=list)
    rescale: float = 1 / 255.0
    params_M: float = 0.0


class SAM2Teacher:
    """Frozen Hugging Face Sam2Model. The image encoder runs once per slice; the mask decoder
    then handles all kidney boxes of that slice in one call (boxes are padded per batch by
    repeating a slice's first box, which leaves the pixel-wise max unchanged)."""

    def __init__(self, checkpoint: str, device: torch.device, amp: str = "auto"):
        from transformers import Sam2Model

        self.device = device
        self.amp = resolve_amp(amp, device)
        ck = Path(checkpoint).expanduser()
        self.model = Sam2Model.from_pretrained(str(ck) if ck.exists() else checkpoint)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        pcfg = {}
        pc = ck / "processor_config.json"
        if pc.exists():
            pcfg = json.loads(pc.read_text()).get("image_processor", {})
        size = pcfg.get("size", {}).get("height", getattr(self.model.config, "image_size", 1024))
        low = pcfg.get("mask_size", {}).get("height", 256)
        mean = pcfg.get("image_mean", [0.485, 0.456, 0.406])
        std = pcfg.get("image_std", [0.229, 0.224, 0.225])
        self.info = TeacherInfo(checkpoint=str(checkpoint), input_size=int(size), low_res=int(low),
                                image_mean=list(mean), image_std=list(std),
                                rescale=float(pcfg.get("rescale_factor", 1 / 255.0)),
                                params_M=round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2))
        self._mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @property
    def size(self) -> int:
        return self.info.input_size

    def pixel_values(self, img01: np.ndarray) -> torch.Tensor:
        """(B, H, W) float in [0, 1] -> normalised (B, 3, H, W). Images are quantised to uint8 first,
        exactly like finetune_sam.py (uint8 slice -> PIL RGB -> processor)."""
        x = torch.from_numpy(np.ascontiguousarray(img01)).to(self.device, torch.float32)
        x = torch.round(x.clamp(0, 1) * 255.0) * self.info.rescale
        x = x[:, None].expand(-1, 3, -1, -1)
        return (x - self._mean) / self._std

    @torch.no_grad()
    def encode(self, pix: torch.Tensor) -> List[torch.Tensor]:
        with autocast(self.device, self.amp):
            emb = self.model.get_image_embeddings(pix)
        return list(emb)

    @torch.no_grad()
    def decode(self, emb: List[torch.Tensor], boxes: List[List[List[float]]]) -> torch.Tensor:
        """boxes[i] = list of [x0, y0, x1, y1] (input-size pixel coords) for image i, may be empty.
        Returns merged low-res logits (B, low_res, low_res) float32; FILL_LOGIT where no box."""
        b = emb[-1].shape[0]
        low = self.info.low_res
        out = torch.full((b, low, low), FILL_LOGIT, device=self.device, dtype=torch.float32)
        idx = [i for i, bx in enumerate(boxes) if bx]
        if not idx:
            return out
        k = max(len(boxes[i]) for i in idx)
        bx = torch.tensor([boxes[i] + [boxes[i][0]] * (k - len(boxes[i])) for i in idx],
                          dtype=torch.float32, device=self.device)
        sel = torch.tensor(idx, device=self.device)
        with autocast(self.device, self.amp):
            res = self.model(image_embeddings=[e.index_select(0, sel) for e in emb], input_boxes=bx,
                             multimask_output=False)
        logits = res.pred_masks[:, :, 0].float().amax(dim=1)  # (n, low, low)
        if logits.shape[-1] != low:
            logits = F.interpolate(logits[:, None], size=(low, low), mode="bilinear", align_corners=False)[:, 0]
        out[sel] = logits
        return out

    def embedding_features(self, emb: List[torch.Tensor], grid: int) -> torch.Tensor:
        """Image embedding (stride-16 FPN level, 256 ch) without SAM2's constant no-memory token,
        average-pooled to grid x grid. Returns float32 (B, 256, grid, grid)."""
        feat = emb[-1].float() - self.model.no_memory_embedding.float().view(1, -1, 1, 1)
        if feat.shape[-1] != grid:
            feat = F.adaptive_avg_pool2d(feat, grid)
        return feat


def to_cache_res(logits_low: torch.Tensor, size: int) -> torch.Tensor:
    """(B, L, L) teacher low-res logits -> (B, S, S), clipped to +/- LOGIT_CLIP."""
    if logits_low.shape[-1] != size:
        logits_low = F.interpolate(logits_low[:, None], size=(size, size), mode="bilinear",
                                   align_corners=False)[:, 0]
    return logits_low.clamp(-LOGIT_CLIP, LOGIT_CLIP)


def dice_np(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(pred, gt).sum() / s)


def add_data_args(ap) -> None:
    g = ap.add_argument_group("raw data (only for --source raw)")
    g.add_argument("--data-root", default="../data")
    g.add_argument("--ct-root", default=None, help="default: <data-root>/CT/AbdomenCT-1K")
    g.add_argument("--mri-root", default=None,
                   help="default: <data-root>/MRI/TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300")


def shard_cases(cases: Sequence[CachedCase], shard: int, num_shards: int) -> List[CachedCase]:
    if num_shards <= 1:
        return list(cases)
    if not 0 <= shard < num_shards:
        raise ValueError("--shard must be in [0, --num-shards)")
    return [c for i, c in enumerate(cases) if i % num_shards == shard]
