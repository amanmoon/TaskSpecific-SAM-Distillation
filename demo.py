#!/usr/bin/env python3
"""Live kidney-segmentation demo: load a CT / MRI NIfTI, pick models, scroll through the slices with
every model's prediction scrolling in sync.

Run from the project root:

    python demo.py                         # http://127.0.0.1:7860
    python demo.py --host 0.0.0.0          # reachable from other machines on your network
    python demo.py --device cpu --port 8000
    python demo.py --no-sam2               # students only (no transformers / SAM2 weights needed)

Every model in the project is listed, teachers first:

  Teachers: SAM2.1 Hiera-L (216.9 M params), each with a box prompt and a one-point prompt per kidney
    fine-tuned  phase2_finetune/checkpoints/sam2_ct_mri/best            v1, the teacher the students learned from
                sam2_v2_point1_share/phase2_finetune/checkpoints/sam2_v2_point1/best    v2 point-only (leak-free)
                sam2_v2_point1_share/phase2_finetune/checkpoints/sam2_v2_baseline/best  v2 baseline
    base        facebook/sam2.1-hiera-large, zero-shot (from the Hugging Face cache)
  Students
    point       phase3_distillation/runs_point/<run>/ (config.json + best.pt): one click per kidney
    no prompt   phase3_distillation/runs/<group>/<run>/ (config.json + best.pt): the whole scan
                (distilled students, the no-teacher baseline, the 128 px CPU pilot)

Only models whose weights are found are listed (a student needs a non-empty best.pt, a fine-tuned SAM2
its model.safetensors, the zero-shot SAM2 a copy in the Hugging Face cache or --sam2-base PATH); the
console names the ones left out. The browser groups the list by role and prompt (teachers: fine-tuned /
base SAM2; students: point / no prompt) or by training type (fine-tuned, zero-shot, distilled, ground
truth only), with prompt and training filters and a search box. Each model shows its input, output,
training data and its test Dice (validation Dice for the pilot), read from the project's result files.
The ground truth, when the scan has one, is listed above the models and can be shown as its own panel.

Scans: held-out test cases listed in the slice-cache index (data/multimodal_cache_*/index.json) are
offered as one-click examples with their ground truth, so Dice can be shown live. An uploaded scan that
is one of the dataset's images (same file, or a dataset file name such as train_0040_0000.nii.gz or
s0040) gets its ground-truth mask attached automatically (--no-auto-gt switches this off); the ground
truth is then shown as its own panel and every model is scored against it.

Prompts: point models (the click students, and SAM2 with one point per kidney) take one click per
kidney on an axial slice; box models (SAM2 with a box per kidney) take a box dragged around each kidney.
Every ticked model segments the prompted slice. With a ground truth loaded, "Prompt every kidney slice
from the ground truth" runs each model's test protocol: one centre click per kidney on every axial
kidney slice for the click students (benchmark_click_models.py); a box per kidney component, or one
centre point per kidney, on every kidney slice of the acquisition plane for SAM2 (test_sam2.py /
test_sam2_points.py; zero-shot with points keeps the best of SAM2's 3 masks). Click students use their
run's own inference settings (flip TTA and keep-clicked components; --click-raw switches them off).
SAM2 runs as in its tests: data/teacher_norm.json normalisation, 1024 px, bf16 on CUDA, no
post-processing.

Only the standard library is used for the web server; the model code is the project's own
(multimodal_seg, distillation/teacher.py), with the preprocessing of predict_nifti.py /
benchmark_multimodal.py, predict_point_prompt.py / benchmark_click_models.py and test_sam2*.py.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent                # project root (demo.py lives here)
PHASE3 = ROOT / "phase3_distillation"                  # multimodal_seg/, distillation/, runs/, results/
STATIC = ROOT / "demo_static"
if str(PHASE3) not in sys.path:
    sys.path.insert(0, str(PHASE3))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from multimodal_seg.data import (choose_slice_axis, normalize, square_resize, to_slices,  # noqa: E402
                                 unsquare_resize)
from multimodal_seg.inference import autocast_ctx, load_run, predict_volume_3d  # noqa: E402
from multimodal_seg.metrics import keep_largest_components, overlap_metrics, surface_distances  # noqa: E402
from multimodal_seg.models import DISPLAY_NAMES, FAMILY, build_model, count_params  # noqa: E402

AXIS_NAMES = {0: "sagittal", 1: "coronal", 2: "axial"}
AXIAL = 2                      # canonical RAS axis of axial slices (the click models' plane)
DEFAULT_CT_WINDOW = (-200.0, 300.0)
DEFAULT_MRI_PCT = (0.5, 99.5)
CLICK_MIN_AREA = 4             # px on the model grid; as benchmark_click_models.py --min-click-area
CLICK_KEEP_DIST = 10.0         # px on the model grid; as KeepClickedComponents / predict_point_prompt.py
MAX_CORRECTION_CLICKS = 8      # positive clicks per slice for models trained with correction clicks

SAM2_BASE_ID = "facebook/sam2.1-hiera-large"
SAM2_MAX_BOXES = 2             # boxes a user draws per slice: one per kidney
SAM2_TEACHER_NORM = dict(ct_window=(-125.0, 225.0), mri="percentile", mri_pct=(0.5, 99.5))  # data/teacher_norm.json
# oracle prompts as in test_sam2.py / test_sam2_points.py (defaults): boxes in px of the 1024 grid,
# the point rule in px of the 256 grid (scaled to 1024, like the click students' rule)
SAM2_BOX_MIN_AREA, SAM2_BOX_MAX, SAM2_BOX_PAD = 32, 4, 2
SAM2_PT_SIDE_GAP, SAM2_PT_MIN_AREA = 8, 4

_CLICK = None
_SAM = None


def click_lib() -> SimpleNamespace:
    """Click-model helpers of distill_point_prompt.py / predict_point_prompt.py, imported on first use
    so the demo still starts when only prompt-free runs exist."""
    global _CLICK
    if _CLICK is None:
        import distill_point_prompt as dpp
        import predict_point_prompt as ppp
        _CLICK = SimpleNamespace(make_input=dpp.make_input, main_logit=dpp.main_logit, click_heatmap=dpp.click_heatmap,
                                 kidney_instances=dpp.kidney_instances, centre_click=dpp.centre_click,
                                 native_to_grid=ppp.native_to_grid, clicked_components=ppp.clicked_components)
    return _CLICK


def sam_lib() -> SimpleNamespace:
    """SAM2 helpers of distillation/teacher.py, imported on first use (transformers only loads then)."""
    global _SAM
    if _SAM is None:
        from distillation import teacher as T
        _SAM = SimpleNamespace(Teacher=T.SAM2Teacher, Norm=T.TeacherNorm, kidney_boxes=T.kidney_boxes,
                               fill=T.FILL_LOGIT, autocast=T.autocast)
    return _SAM


@torch.no_grad()
def sam_decode_points(teacher, emb: List[torch.Tensor], points, multimask: bool) -> torch.Tensor:
    """points[i]: one [[x, y]] per kidney (SAM input pixels) for image i, may be empty. Returns the
    per-kidney logits max-merged, (B, L, L), the fill logit where there is no prompt. Same as
    test_sam2_points.decode_points; multimask keeps the one of SAM2's 3 masks with the best predicted IoU."""
    L = sam_lib()
    b, low = emb[-1].shape[0], teacher.info.low_res
    out = torch.full((b, low, low), L.fill, device=teacher.device, dtype=torch.float32)
    idx = [i for i, p in enumerate(points) if p]
    if not idx:
        return out
    k = max(len(points[i]) for i in idx)
    pts = torch.tensor([points[i] + [points[i][0]] * (k - len(points[i])) for i in idx],
                       dtype=torch.float32, device=teacher.device)          # (n, kidneys, 1, 2)
    labels = torch.ones(pts.shape[:3], dtype=torch.long, device=teacher.device)
    sel = torch.tensor(idx, device=teacher.device)
    with L.autocast(teacher.device, teacher.amp):
        res = teacher.model(image_embeddings=[e.index_select(0, sel) for e in emb], input_points=pts,
                            input_labels=labels, multimask_output=multimask)
    masks = res.pred_masks.float()                                          # (n, kidneys, masks, L', L')
    if multimask and masks.shape[2] > 1:
        best = res.iou_scores.float().argmax(-1)
        masks = masks.gather(2, best[:, :, None, None, None].expand(-1, -1, 1, *masks.shape[-2:]))
    logits = masks[:, :, 0].amax(dim=1)
    if logits.shape[-1] != low:
        logits = F.interpolate(logits[:, None], size=(low, low), mode="bilinear", align_corners=False)[:, 0]
    out[sel] = logits
    return out


def grid_to_native(row: float, col: float, h: int, w: int, size: int) -> Tuple[float, float]:
    """Inverse of predict_point_prompt.native_to_grid: S x S model grid -> pixel of the h x w slice."""
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    s = size / p
    return (row + 0.5) / s - 0.5 - ph, (col + 0.5) / s - 0.5 - pw


# ---------------------------------------------------------------------------
# Model catalogue: how every model is grouped, named and described in the browser
# ---------------------------------------------------------------------------

TRAINING_TYPES = [   # (key, label, hint): the browser's training filter and its "training type" grouping
    ("finetune", "Fine-tuned", "SAM2.1-L teachers: prompt encoder and mask decoder trained on CT + MRI kidneys"),
    ("zeroshot", "Zero-shot", "SAM2.1-L as released by Meta, not trained on this data"),
    ("kd", "Distilled", "Students trained on the ground truth plus the v1 SAM2 teacher's masks"),
    ("gt", "Ground truth", "Students trained on the ground truth only, without a teacher"),
]
PROMPT_TYPES = [("box", "Box"), ("point", "Point"), ("none", "No prompt")]
GROUPS = [           # the browser's default grouping: role, then prompt
    dict(key="teacher_ft", role="teacher", title="Fine-tuned SAM2",
         hint="A box or one point per kidney on each slice; 4.2 M of the 216.9 M params trained"),
    dict(key="teacher_base", role="teacher", title="Base SAM2, zero-shot",
         hint="facebook/sam2.1-hiera-large as released"),
    dict(key="student_point", role="student", title="Point prompt (click)",
         hint="One click per kidney on an axial slice"),
    dict(key="student_none", role="student", title="No prompt",
         hint="The whole scan, 3 neighbouring slices at a time, 256 px"),
    dict(key="student_pilot", role="student", title="No prompt, CPU pilot",
         hint="128 px, 1,500 iterations on CPU, ground truth only; validation Dice"),
]
KD_METHODS = {"logit_kd": "logit KD", "hard_kd": "hard-mining KD", "boundary_kd": "boundary KD",
              "cwd": "channel-wise KD", "ds_kd": "multi-scale KD"}
# `run_point_v3_experiments.sh` writes one trained experiment to runs_point/v3_<experiment>.
# Keep these experiments together with the distilled models in the browser, except the baseline
# v3_base, which is shown with Ground truth.  The per-model description still says that the other
# v3 runs used ground-truth-only soft targets; this is catalogue placement, not a claim that SAM2
# generated their targets.  v3_ensemble is assembled from completed runs rather than trained, so it
# deliberately stays out of this group.
V3_DISTILLED_PREFIX = "v3_"
V3_ENSEMBLE_RUN = "v3_ensemble"
V3_GROUND_TRUTH_RUNS = {"v3_base"}


def _in_distilled_v3_section(folder: str) -> bool:
    return (folder.startswith(V3_DISTILLED_PREFIX)
            and folder not in (V3_GROUND_TRUTH_RUNS | {V3_ENSEMBLE_RUN}))


RUN_LABELS = {       # run folder -> name in the model list (other runs use their config's display_name)
    # no-prompt students, 256 px (runs/distill_256, runs/scratch_256)
    "unet_base_kd": "U-Net · logit KD", "unet__hard_kd": "U-Net · hard-mining KD",
    "unet__boundary_kd": "U-Net · boundary KD", "unet__cwd": "U-Net · channel-wise KD",
    "unet__ds_kd": "U-Net · multi-scale KD", "resenc_unet__logit_kd": "ResEnc U-Net · logit KD",
    "convnext_unet__logit_kd": "ConvNeXt U-Net · logit KD", "unet_mhsa__logit_kd": "U-Net + transformer · logit KD",
    "mobile_unet__logit_kd": "Mobile U-Net · logit KD", "unet_scratch": "U-Net · no teacher",
    # CPU pilot, 128 px (runs/multimodal_pilot_128)
    "unet": "U-Net", "attention_unet": "Attention U-Net", "resunet": "Residual U-Net", "unetpp": "UNet++",
    "deeplabv3plus": "DeepLabV3+", "transunet": "TransUNet", "segformer": "SegFormer",
    "unet_ct_only": "U-Net, CT only", "unet_mri_only": "U-Net, MRI only",
    # click students (runs_point)
    "unet_2click_kd": "U-Net · SAM2 KD", "unet_2click_gt": "U-Net", "convnext_t_2click_gt": "ConvNeXt-T U-Net",
    "convnext_t_v2": "ConvNeXt-T v2", "convnext_t_v2_ct512": "ConvNeXt-T v2, CT 512 px",
    "v3_base": "ConvNeXt-T v3", "v3_boundary": "ConvNeXt-T v3, boundary loss", "v3_ctx2": "ConvNeXt-T v3, 5 slices",
    "v3_allplanes": "ConvNeXt-T v3, all MRI planes", "v3_swin": "Swin-T v3",
    "v3_corr": "ConvNeXt-T v3",
}
RUN_NOTES = {
    "unet_scratch": "The no-teacher baseline: the same setup as U-Net · logit KD without the teacher.",
    "unet_2click_kd": "The only click student with a teacher (the v1 SAM2 teacher's masks).",
    "v3_corr": "Also takes correction clicks: click a missed part, Shift + click a false positive.",
    "v3_allplanes": "Its MRI training also used coronal and sagittal scans; tested on axial volumes like the others.",
}
SAM2_MODELS = [      # (prompt, test-result folder, multimask) per prompt, in list order
    dict(key="v1", group="teacher_ft", training="finetune", name="SAM2 v1 teacher",
         folder="phase2_finetune/checkpoints/sam2_ct_mri/best",
         trained="A box or 3 points per kidney (mixed prompts), 4 epochs, Phase 2 split",
         notes=["The Phase 2 split put 129 of the 214 test volumes (22 CT, 107 MRI) into its training or "
                "validation data, so its test Dice is optimistic.",
                "The teacher every distilled student learned from."],
         prompts=[("box", "phase3_distillation/results/test_all_256/sam2_teacher_box", False),
                  ("point", "phase3_distillation/results/test_all_256/sam2_teacher_1point", False)]),
    dict(key="v2_point", group="teacher_ft", training="finetune", name="SAM2 v2 point-only teacher",
         folder="sam2_v2_point1_share/phase2_finetune/checkpoints/sam2_v2_point1/best",
         trained="One centre point per kidney only, 4 epochs, leak-free split",
         notes=["The best SAM2 with one point per kidney; it was never trained with boxes."],
         prompts=[("point", "sam2_v2_point1_share/phase2_finetune/results/sam2_v2_point1/test_point", False),
                  ("box", "sam2_v2_point1_share/phase2_finetune/results/sam2_v2_point1/test_box", False)]),
    dict(key="v2_base", group="teacher_ft", training="finetune", name="SAM2 v2 baseline",
         folder="sam2_v2_point1_share/phase2_finetune/checkpoints/sam2_v2_baseline/best",
         trained="The v1 recipe (a box or 3 points per kidney) retrained on the leak-free split",
         notes=[],
         prompts=[("box", "sam2_v2_point1_share/phase2_finetune/results/sam2_v2_baseline/test_box", False),
                  ("point", "sam2_v2_point1_share/phase2_finetune/results/sam2_v2_baseline/test_point", False)]),
    dict(key="base", group="teacher_base", training="zeroshot", name="SAM2.1-L base", folder=None,
         trained="Not trained on this data: Meta's released SAM2.1 Hiera-L weights",
         notes=[],
         prompts=[("box", "phase3_distillation/results/test_all_256/sam2_zeroshot_box", False),
                  ("point", "phase3_distillation/results/test_all_256/sam2_zeroshot_1point", True)]),
]


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _slices_text(context) -> str:
    n = 2 * int(context or 0) + 1
    return "1 slice" if n == 1 else f"{n} neighbouring slices"


def _grid_text(cfg: dict) -> str:
    by = cfg.get("img_size_by_modality") or {}
    if by and len(set(by.values())) > 1:
        return ", ".join(f"{m} {s} px" for m, s in by.items())
    return f"{int(cfg['img_size'])} px"


def _cases_text(n) -> str:
    if isinstance(n, dict) and n:
        return " + ".join(f"{v} {k}" for k, v in n.items()) + " training volumes"
    return f"{n} training volumes" if n else ""


def _has_weights(run_dir: Path) -> bool:
    """A run is listed only when its best.pt exists and is not empty."""
    try:
        return (run_dir / "best.pt").stat().st_size > 0
    except OSError:
        return False


def _unfinished(run_dir: Path, cfg: dict) -> Optional[str]:
    """A note for runs whose training stopped early (no train_summary.json)."""
    if (run_dir / "train_summary.json").exists():
        return None
    last = None
    try:
        with (run_dir / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
        last = int(float(rows[-1]["step"])) if rows else None
    except Exception:
        pass
    iters = cfg.get("iters")
    if last and iters and last < int(iters):
        return f"Training stopped at step {last:,} of {int(iters):,}; this checkpoint is from that point."
    return "Training did not finish (there is no train_summary.json)."


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass
class RunInfo:
    id: str
    path: Path
    cfg: dict
    group: str
    name: str
    family: str
    arch: str
    img_size: int
    ct_window: Tuple[float, float]
    mri_pct: Tuple[float, float]
    params_m: Optional[float] = None
    metrics: Optional[dict] = None
    kind: str = "volume"        # "volume": whole scan | "click": point prompts | "box": box prompts (SAM2)
    max_clicks: int = 0         # click models: positive clicks per slice (one per kidney, more with corrections)
    negative_clicks: bool = False   # click models trained with negative (correction) clicks (v3 --prompt corrective)
    sizes: dict = field(default_factory=dict)   # click models: grid size per modality (v3 runs)
    # catalogue (how the browser groups and describes the model)
    role: str = "student"       # "teacher" | "student"
    prompt: str = "none"        # "box" | "point" | "none"
    training: str = "gt"        # a key of TRAINING_TYPES
    method: Optional[str] = None    # KD method, "soft targets", "best of 3 masks", ...
    group_key: str = "student_none"
    label: str = ""             # name in the list (the panel title is `name`)
    input_desc: str = ""
    output_desc: str = ""
    trained_desc: str = ""
    notes: List[str] = field(default_factory=list)
    folder: str = ""
    available: bool = True
    unavailable: Optional[str] = None
    sam: Optional[dict] = None  # SAM2 entries: key (shared by its box and point entries), checkpoint, multimask
    order: int = 0

    def grid(self, modality: str) -> int:
        """The model grid for this modality (v3 runs read CT and MRI on different grids)."""
        return int(self.sizes.get(modality, self.img_size))

    def click_setting(self, key: str, modality: str):
        return (self.cfg.get(f"{key}_by_modality") or {}).get(modality, self.cfg.get(key))

    @property
    def norm_key(self):
        return (tuple(self.ct_window), tuple(self.mri_pct))

    @property
    def grid_label(self) -> str:
        if self.sizes and len(set(self.sizes.values())) > 1:
            return " / ".join(f"{m} {s}" for m, s in self.sizes.items()) + " px"
        return f"{self.img_size} px"

    def public(self) -> dict:
        return dict(id=self.id, group=self.group_key, folder_group=self.group, name=self.name,
                    label=self.label or self.name, family=self.family, arch=self.arch, img_size=self.img_size,
                    grid=self.grid_label, params_m=self.params_m, metrics=self.metrics,
                    trained_on=self.cfg.get("modalities", ["CT", "MRI"]), distilled=self.training == "kd",
                    method=self.method, kind=self.kind, prompt=self.prompt, training=self.training, role=self.role,
                    max_clicks=self.max_clicks, negative_clicks=self.negative_clicks,
                    inference=self.cfg.get("inference") if self.kind == "click" and not self.sam else None,
                    input=self.input_desc, output=self.output_desc, trained=self.trained_desc, notes=self.notes,
                    folder=self.folder, available=self.available, unavailable=self.unavailable,
                    sam=bool(self.sam), order=self.order)


def _read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _cache_path(cache_dir: str) -> Path:
    """Resolve a run's cache_dir, which is relative to the folder the run was trained from."""
    for base in (ROOT, PHASE3):
        p = (base / cache_dir).resolve()
        if p.exists():
            return p
    return ROOT / cache_dir


def _cache_meta(cache_dir: Optional[str]) -> dict:
    if not cache_dir:
        return {}
    meta = _read_json(_cache_path(cache_dir) / "index.json") or {}
    meta.pop("cases", None)
    return meta


def _num(x) -> Optional[float]:
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _finish_metrics(m: dict) -> dict:
    if m.get("ct_dice") is not None and m.get("mri_dice") is not None:
        m["mean_dice"] = (m["ct_dice"] + m["mri_dice"]) / 2
    else:
        m["mean_dice"] = None
    return m


def load_test_metrics(results_root: Path) -> Dict[str, dict]:
    """run folder name -> test Dice of the project's benchmarks under results/: every summary.csv of
    benchmark_multimodal.py / benchmark_click_models.py (the unified test_all_* run wins, otherwise the
    newest file) and click_v3/results.csv (train_point_prompt_v3.py runs, with the correction-click Dice)."""
    out: Dict[str, dict] = {}
    if not results_root.exists():
        return out
    files = sorted(results_root.rglob("summary.csv"),
                   key=lambda p: ("test_all" in p.as_posix(), p.stat().st_mtime))
    for f in files:
        try:
            with f.open() as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            continue
        if not rows or not {"run", "modality", "dice_mean"} <= set(rows[0]):
            continue
        src = f"phase3_distillation/results/{f.parent.relative_to(results_root).as_posix()}"
        per: Dict[str, dict] = {}
        for r in rows:
            mod = (r.get("modality") or "").strip().lower()
            if mod not in ("ct", "mri") or not r.get("run"):
                continue
            click = "click" in (r.get("prompt") or "")
            m = per.setdefault(r["run"], dict(
                split="test", source=src,
                protocol=("one centre click per kidney on every kidney slice, axial volumes" if click
                          else "every slice of every test volume")))
            m[f"{mod}_dice"] = _num(r.get("dice_mean"))
            n = _num(r.get("n"))
            m[f"{mod}_n"] = int(n) if n else None
            if _num(r.get("params_M")) is not None:
                m["params_m"] = _num(r.get("params_M"))
        out.update(per)
    v3 = results_root / "click_v3" / "results.csv"
    if v3.exists():
        try:
            with v3.open() as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            rows = []
        for r in rows:
            run = r.get("run")
            if not run:
                continue
            corr = []
            for k in (1, 2, 3):
                ct, mri = _num(r.get(f"CT@{k}")), _num(r.get(f"MRI@{k}"))
                if ct is not None or mri is not None:
                    corr.append(dict(k=k, ct=ct, mri=mri, ct_clicks=_num(r.get(f"CT_clicks@{k}")),
                                     mri_clicks=_num(r.get(f"MRI_clicks@{k}"))))
            extra = dict(corrections=corr, clicks0=dict(ct=_num(r.get("CT_clicks@0")), mri=_num(r.get("MRI_clicks@0")))) \
                if corr else {}
            if run in out:
                out[run].update(extra)
            else:
                out[run] = dict(split="test", source="phase3_distillation/results/click_v3",
                                protocol="one centre click per kidney on every kidney slice, axial volumes",
                                ct_dice=_num(r.get("test_CT")), mri_dice=_num(r.get("test_MRI")), **extra)
                if _num(r.get("params_M")) is not None:
                    out[run]["params_m"] = _num(r.get("params_M"))
    for m in out.values():
        _finish_metrics(m)
    return out


def _per_case_counts(run_dir: Path) -> Dict[str, int]:
    """Test volumes per modality from a click run's test_per_case.csv (rows without corrections)."""
    f = run_dir / "test_per_case.csv"
    n: Dict[str, int] = {}
    if not f.exists():
        return n
    try:
        with f.open() as fh:
            for r in csv.DictReader(fh):
                if (r.get("corrections") or "0") in ("0", "0.0"):
                    mod = (r.get("modality") or "").lower()
                    n[mod] = n.get(mod, 0) + 1
    except Exception:
        return {}
    return n


def _val_metrics(run_dir: Path, cfg: dict, summary: dict) -> Optional[dict]:
    """Validation Dice at the best step (history.csv), for runs without a test benchmark (the pilot)."""
    try:
        with (run_dir / "history.csv").open() as fh:
            rows = list(csv.DictReader(fh))
    except Exception:
        return None
    if not rows or "val_ct_dice" not in rows[0]:
        return None
    best = summary.get("best_step")
    row = next((r for r in rows if best is not None and int(float(r["step"])) == int(best)), rows[-1])
    nval = cfg.get("n_val_cases")
    return _finish_metrics(dict(
        split="val", source=f"{_rel(run_dir)}/history.csv, step {int(float(row['step'])):,}",
        protocol=f"3D Dice on the {cfg.get('img_size')} px cache, kidney slices ± {cfg.get('val_margin', 10)}"
                 + (f", {nval} validation volumes" if nval else ""),
        ct_dice=_num(row.get("val_ct_dice")), mri_dice=_num(row.get("val_mri_dice"))))


def _describe_volume_run(r: RunInfo) -> None:
    cfg, folder = r.cfg, r.path.name
    size = int(cfg["img_size"])
    pilot = r.group == "multimodal_pilot_128" or size < 256
    kd = bool(cfg.get("teacher"))
    method_key = cfg.get("method") or ("logit_kd" if kd else None)
    method = KD_METHODS.get(method_key, method_key) if kd else None
    r.role, r.prompt, r.kind = "student", "none", "volume"
    r.training, r.method = ("kd" if kd else "gt"), method
    r.group_key = "student_pilot" if pilot else "student_none"
    r.label = RUN_LABELS.get(folder) or r.name
    r.name = f"{r.label} (pilot, {size} px)" if pilot else r.label
    r.input_desc = f"{_slices_text(cfg.get('context', 1))} of the scan, {size} × {size} px; no prompt"
    r.output_desc = "Mask of both kidneys on the middle slice; every slice of the scan in turn"
    cases = _cases_text(cfg.get("n_train_cases"))
    if kd:
        r.trained_desc = f"Ground truth + the v1 SAM2 teacher's soft masks ({method}); {cases}"
    elif pilot:
        r.trained_desc = f"Ground truth only, {int(cfg.get('iters', 1500)):,} iterations on CPU; {cases}"
    else:
        r.trained_desc = f"Ground truth only, no teacher; {cases}"
    mods = cfg.get("modalities", ["CT", "MRI"])
    if sorted(mods) != ["CT", "MRI"]:
        r.notes.append(f"Trained on {' + '.join(mods)} only: its score on the other modality is on scans it never trained on.")
    if folder in RUN_NOTES:
        r.notes.append(RUN_NOTES[folder])
    note = _unfinished(r.path, cfg)
    if note:
        r.notes.append(note)
    r.folder = _rel(r.path)


def _describe_click_run(r: RunInfo, summary: dict) -> None:
    cfg, folder = r.cfg, r.path.name
    kd = bool(cfg.get("teacher"))
    soft = summary.get("targets") == "soft" or "soft" in str(cfg.get("training", ""))
    r.role, r.prompt, r.kind = "student", "point", "click"
    # The v3 experiment queue is intentionally displayed in the Distilled section.  Its `trained_desc`
    # remains explicit that the targets are ground-truth-only soft targets, so the catalogue does not
    # misrepresent how these models were trained.
    r.training = "kd" if kd or _in_distilled_v3_section(folder) else "gt"
    r.method = "SAM2 masks" if kd else ("soft targets" if soft else None)
    r.group_key = "student_point"
    r.label = RUN_LABELS.get(folder) or r.name
    r.name = f"{r.label} (click)"
    maps = "positive and negative click maps" if cfg.get("negative_clicks") else "a click map"
    r.input_desc = f"{_slices_text(cfg.get('context', 0))} + {maps} (a Gaussian per click), {_grid_text(cfg)}"
    r.output_desc = "Mask of the clicked kidney(s) on the clicked axial slice"
    cases = _cases_text(cfg.get("n_train_cases"))
    r.trained_desc = (f"Ground truth + the v1 SAM2 teacher's masks; {cases}" if kd
                      else f"Ground truth only{' (soft targets)' if soft else ''}; {cases}")
    mods = cfg.get("modalities", ["CT", "MRI"])
    if sorted(mods) != ["CT", "MRI"]:
        r.notes.append(f"Trained and tested on {' + '.join(mods)} only.")
    if folder in RUN_NOTES:
        r.notes.append(RUN_NOTES[folder])
    if (cfg.get("inference") or {}).get("zsmooth"):
        r.notes.append("Tested with flip TTA and z-smoothing across slices; the demo has no z-smoothing.")
    note = _unfinished(r.path, cfg)
    if note:
        r.notes.append(note)
    r.folder = _rel(r.path)


def discover_runs(runs_root: Path, metrics: Dict[str, dict]) -> Dict[str, RunInfo]:
    """Prompt-free runs: every runs/<group>/<run>/ with config.json + best.pt."""
    runs: Dict[str, RunInfo] = {}
    if not runs_root.exists():
        return runs
    for cfg_path in sorted(runs_root.rglob("config.json")):
        run_dir = cfg_path.parent
        if not _has_weights(run_dir):
            continue
        cfg = _read_json(cfg_path)
        if not cfg or not all(k in cfg for k in ("arch", "in_ch", "img_size", "model_size")):
            continue
        rid = run_dir.relative_to(runs_root).as_posix()
        group = rid.split("/")[0] if "/" in rid else "runs"
        name = cfg.get("display_name") or DISPLAY_NAMES.get(cfg["arch"], cfg["arch"])
        meta = _cache_meta(cfg.get("cache_dir"))
        summary = _read_json(run_dir / "train_summary.json") or {}
        m = dict(metrics[run_dir.name]) if run_dir.name in metrics and group != "multimodal_pilot_128" else None
        if m is None:
            m = _val_metrics(run_dir, cfg, summary)
        params = summary.get("params") or ((m or {}).get("params_m") or 0) * 1e6 or None
        r = RunInfo(
            id=rid, path=run_dir, cfg=cfg, group=group, name=name,
            family=cfg.get("family") or FAMILY.get(cfg["arch"], ""), arch=cfg["arch"], img_size=int(cfg["img_size"]),
            ct_window=tuple(float(v) for v in meta.get("ct_window", DEFAULT_CT_WINDOW)),
            mri_pct=tuple(float(v) for v in meta.get("mri_percentiles", DEFAULT_MRI_PCT)),
            params_m=round(params / 1e6, 2) if params else None, metrics=m)
        _describe_volume_run(r)
        runs[rid] = r
    return runs


def discover_click_runs(root: Path, metrics: Dict[str, dict]) -> Dict[str, RunInfo]:
    """Click-prompted runs (config.json with prompt == "point" + best.pt) under runs_point/."""
    runs: Dict[str, RunInfo] = {}
    if not root.exists():
        return runs
    for cfg_path in sorted(root.rglob("config.json")):
        run_dir = cfg_path.parent
        if not _has_weights(run_dir):
            continue
        cfg = _read_json(cfg_path)
        if not cfg or cfg.get("prompt") != "point" or "img_size" not in cfg or "click_sigma" not in cfg:
            continue
        rid = f"{root.name}/{run_dir.relative_to(root).as_posix()}"
        pp = cfg.get("preprocessing") or {}
        summary = _read_json(run_dir / "train_summary.json") or {}
        params = summary.get("params") or cfg.get("params")
        name = cfg.get("display_name") or DISPLAY_NAMES.get(cfg.get("arch"), cfg.get("arch") or run_dir.name)
        m = dict(metrics[run_dir.name]) if run_dir.name in metrics else None
        if m is not None:
            for mod, n in _per_case_counts(run_dir).items():
                if m.get(f"{mod}_n") is None:
                    m[f"{mod}_n"] = n
        r = RunInfo(
            id=rid, path=run_dir, cfg=cfg, group=root.name, name=name,
            family=cfg.get("family") or "click-prompted", arch=cfg.get("arch", ""), img_size=int(cfg["img_size"]),
            ct_window=tuple(float(v) for v in pp.get("ct_window", DEFAULT_CT_WINDOW)),
            mri_pct=tuple(float(v) for v in pp.get("mri_percentiles", DEFAULT_MRI_PCT)),
            params_m=round(params / 1e6, 2) if params else None, metrics=m,
            kind="click", max_clicks=MAX_CORRECTION_CLICKS if cfg.get("negative_clicks") else max(1, int(cfg.get("max_clicks", 1))),
            negative_clicks=bool(cfg.get("negative_clicks")),
            sizes={m_: int(v) for m_, v in (cfg.get("img_size_by_modality") or {}).items()})
        _describe_click_run(r, summary)
        runs[rid] = r
    return runs


def _hf_cached(repo: str) -> Optional[bool]:
    """Is this Hugging Face model in the local cache? None when that cannot be told."""
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(repo, "config.json")
        return isinstance(hit, str)
    except Exception:
        return None


def _sam2_metrics(folder: Path, prompt: str, multimask: bool) -> Tuple[Optional[dict], Optional[float]]:
    d = _read_json(folder / "summary.json")
    if not d:
        return None, None
    g = d.get("groups") or {}
    ct = (g.get("CT (all)") or {}).get("dice") or {}
    mri = (g.get("MRI (all)") or {}).get("dice") or {}
    if not ct and not mri:
        return None, None
    what = ("a ground-truth box per kidney component" if prompt == "box"
            else "one centre point per kidney" + (" (the best of SAM2's 3 masks)" if multimask else ""))
    m = _finish_metrics(dict(split="test", source=_rel(folder),
                             protocol=f"{what} on every kidney slice of the acquisition plane",
                             ct_dice=ct.get("mean"), mri_dice=mri.get("mean"), ct_n=ct.get("n"), mri_n=mri.get("n")))
    return m, (d.get("meta") or {}).get("params_M")


def discover_sam2(args) -> Tuple[Dict[str, RunInfo], List[str]]:
    """The SAM2.1-L teachers whose weights are found: one entry per (checkpoint, prompt). Returns them
    and, for the console, the checkpoints left out and why."""
    runs: Dict[str, RunInfo] = {}
    hidden: List[str] = []
    have_tf = importlib.util.find_spec("transformers") is not None
    for i, m in enumerate(SAM2_MODELS):
        notes = list(m["notes"])
        weights = ("model.safetensors", "pytorch_model.bin")
        if m["folder"]:
            path = ROOT / m["folder"]
            ok = (path / "config.json").exists() and any((path / f).exists() for f in weights)
            why = None if ok else f"no weights in {m['folder']}"
            ckpt, folder = str(path), m["folder"]
        else:
            ckpt = args.sam2_base
            local = Path(ckpt).expanduser()
            if local.exists():
                ok = (local / "config.json").exists() and any((local / f).exists() for f in weights)
                why, folder = (None if ok else f"no weights in {local}"), _rel(local)
            else:
                ok = _hf_cached(ckpt) is not False   # unknown (no huggingface_hub to ask): try it
                why = None if ok else (f"{ckpt} is not in the Hugging Face cache (download it once with "
                                       f"python -c \"from transformers import Sam2Model; Sam2Model.from_pretrained('{ckpt}')\")")
                folder = f"Hugging Face: {ckpt}"
        if ok and not have_tf:
            ok, why = False, "the transformers package is not installed"
        if not ok:
            hidden.append(f"{m['name']}: {why}")
            continue
        for j, (prompt, res_dir, multimask) in enumerate(m["prompts"]):
            box = prompt == "box"
            met, params = _sam2_metrics(ROOT / res_dir, prompt, multimask)
            rid = f"sam2/{m['key']}/{prompt}"
            r = RunInfo(id=rid, path=Path(ckpt), cfg={}, group="sam2", name=f"{m['name']} · {'box' if box else '1 point'}",
                        family="SAM2.1 Hiera-L (Hugging Face Sam2Model)", arch="sam2.1_hiera_large", img_size=1024,
                        ct_window=SAM2_TEACHER_NORM["ct_window"], mri_pct=SAM2_TEACHER_NORM["mri_pct"],
                        params_m=params or 216.92, metrics=met, kind="box" if box else "click", max_clicks=2)
            r.role, r.prompt, r.training, r.group_key = "teacher", prompt, m["training"], m["group"]
            r.label = m["name"]
            r.method = "best of 3 masks" if multimask else None
            r.input_desc = (f"1 slice padded to a square and resized to 1024 × 1024 (grey to RGB) + "
                            f"{'a box' if box else 'one point'} per kidney")
            r.output_desc = "One mask per prompt (256 × 256 logits), max-merged and resized to the slice"
            r.trained_desc = m["trained"]
            r.notes, r.folder = list(notes), folder
            r.sam = dict(key=m["key"], checkpoint=ckpt, multimask=multimask)
            r.order = i * 10 + j
            runs[rid] = r
    return runs, hidden


# ---------------------------------------------------------------------------
# Example cases (held-out test split of the slice cache, with ground truth)
# ---------------------------------------------------------------------------


def _first_existing(paths):
    return next((p for p in paths if p.exists()), None)


def _raw_case_paths(modality: str, case_id: str, data_root: Path) -> Optional[dict]:
    """Same naming rules as multimodal_seg.data.discover_ct / discover_mri."""
    if modality == "CT":
        root = data_root / "CT" / "AbdomenCT-1K"
        sub, stem = "Subtask1", case_id
        if case_id.startswith("subtask"):
            pre, stem = case_id.split("_", 1)
            sub = "Subtask" + pre[len("subtask"):]
        img = _first_existing([root / sub / "TrainImage" / f"{stem}{s}" for s in
                               ("_0000.nii.gz", "_0000.nii", ".nii.gz", ".nii")])
        msk = _first_existing([root / sub / "TrainMask" / f"{stem}{e}" for e in (".nii.gz", ".nii")])
        if img is None:
            return None
        return dict(image=img, masks=[msk] if msk else [], gt_label=2)
    roots = [data_root / "MRI" / "TotalsegmentatorMRI_dataset_v300" / "Totalsegmentator_dataset_v300",
             data_root / "MRI" / "TotalsegmentatorMRI_dataset_v300"]
    for root in roots:
        subj = root / case_id
        img = _first_existing([subj / "mri.nii.gz", subj / "mri.nii"])
        if img is None:
            continue
        masks = [m for side in ("left", "right") for m in
                 [_first_existing([subj / "segmentations" / f"kidney_{side}{e}" for e in (".nii.gz", ".nii")])] if m]
        return dict(image=img, masks=masks, gt_label=None)
    return None


class GroundTruthFinder:
    """Finds the ground-truth mask of an uploaded scan in data/: first the exact same file (size, then
    SHA-1 of the bytes, so renamed files are found too), then a dataset case id in the file name
    (train_0040_0000.nii.gz, subtask2_..., s0040). The dataset is indexed by file size on first use."""

    def __init__(self, data_root: Path):
        self.data_root = data_root
        self._by_size: Optional[Dict[int, List[Tuple[str, str, Path]]]] = None
        self._lock = threading.Lock()

    def _index(self) -> Dict[int, List[Tuple[str, str, Path]]]:
        with self._lock:
            if self._by_size is None:
                by_size: Dict[int, List[Tuple[str, str, Path]]] = {}
                ct_root = self.data_root / "CT" / "AbdomenCT-1K"
                for img in sorted(ct_root.glob("Subtask*/TrainImage/*.nii*")):
                    stem = re.sub(r"(_0000)?\.nii(\.gz)?$", "", img.name)
                    sub = img.parent.parent.name
                    cid = stem if sub == "Subtask1" else f"{sub.lower()}_{stem}"
                    by_size.setdefault(img.stat().st_size, []).append(("CT", cid, img))
                mri_root = self.data_root / "MRI"
                for img in sorted(mri_root.rglob("mri.nii*")) if mri_root.exists() else []:
                    by_size.setdefault(img.stat().st_size, []).append(("MRI", img.parent.name, img))
                self._by_size = by_size
            return self._by_size

    @staticmethod
    def _sha1(path: Path) -> str:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()

    def find(self, upload: Path, name: str) -> Optional[dict]:
        """-> _raw_case_paths(...) plus modality / case_id / how, or None."""
        cands = self._index().get(upload.stat().st_size, [])
        if cands:
            digest = self._sha1(upload)
            for mod, cid, img in cands:
                if self._sha1(img) == digest:
                    paths = _raw_case_paths(mod, cid, self.data_root)
                    if paths and paths["masks"]:
                        return dict(paths, modality=mod, case_id=cid, how="same file as")
        stem = re.sub(r"\.nii(\.gz)?$", "", name, flags=re.I)
        for mod, pattern in (("CT", r"(subtask\d+_)?[A-Za-z]+_\d{4}"), ("MRI", r"s\d{4}")):
            m = re.search(rf"(?<![A-Za-z0-9])({pattern})(?:_0000)?(?![0-9])", stem)
            if m:
                paths = _raw_case_paths(mod, m.group(1), self.data_root)
                if paths and paths["masks"]:
                    return dict(paths, modality=mod, case_id=m.group(1), how="file name matches")
        return None


def discover_examples(runs: Dict[str, RunInfo], data_root: Path, splits=("test",)) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    caches = sorted({r.cfg.get("cache_dir") for r in runs.values() if r.cfg.get("cache_dir")})
    for cache in caches:
        idx = _read_json(_cache_path(cache) / "index.json")
        if not idx:
            continue
        for c in idx.get("cases", []):
            if c.get("split") not in splits:
                continue
            key = f"{c['modality']}/{c['case_id']}"
            if key in out:
                continue
            paths = _raw_case_paths(c["modality"], c["case_id"], data_root)
            if paths is None:
                continue
            shape = c.get("canon_shape") or []
            axis = c.get("axis", 2)
            out[key] = dict(id=key, modality=c["modality"], case_id=c["case_id"], split=c["split"],
                            plane=AXIS_NAMES.get(axis, "axial"), n_slices=c.get("n_slices"),
                            shape=shape, has_gt=bool(paths["masks"]), cache=cache, _paths=paths)
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["modality"], kv[1]["case_id"])))


# ---------------------------------------------------------------------------
# Volumes and predictions
# ---------------------------------------------------------------------------


def guess_modality(data: np.ndarray) -> Tuple[str, str]:
    sample = data.ravel()[:: max(1, data.size // 2_000_000)]
    lo = float(np.percentile(sample, 1))
    if lo < -500:
        return "CT", f"1st intensity percentile is {lo:.0f} (air in Hounsfield units)"
    return "MRI", f"no Hounsfield-range air found (1st percentile {lo:.0f})"


def display_stride(shape, max_voxels: int) -> int:
    f = 1
    while int(np.prod([math.ceil(s / f) for s in shape])) > max_voxels:
        f += 1
    return f


def to_display(arr: np.ndarray, f: int) -> np.ndarray:
    """canonical (X, Y, Z) -> strided, C-contiguous (Z, Y, X) bytes layout for the browser."""
    return np.ascontiguousarray(arr[::f, ::f, ::f].transpose(2, 1, 0))


def threshold_cut(thr: float) -> int:
    return int(math.floor(float(thr) * 255 + 0.5))


@dataclass
class Result:
    run_id: str
    prob: np.ndarray            # uint8 (X, Y, Z) canonical, native resolution, p * 255
    seconds: float
    slices: int
    mask_cache: dict = field(default_factory=dict)
    kind: str = "volume"        # "click" / "box": only the prompted slices are segmented
    clicks: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)  # axial z -> [(x, y)] canonical
    boxes: Dict[int, List[Tuple[float, float, float, float]]] = field(default_factory=dict)  # axial z -> [(x0, y0, x1, y1)]
    oracle: bool = False        # prompts placed from the ground truth on every kidney slice
    axis: int = AXIAL           # slicing axis of the prompted slices (SAM2's oracle uses the acquisition plane)
    n_prompts: int = 0          # oracle runs: prompts and prompted slices (also when they are not axial)
    n_prompt_slices: int = 0
    version: int = 0            # bumped whenever the prompted slices change


@dataclass
class Volume:
    vid: str
    name: str
    source: dict                # {"image": path, "masks": [paths], "gt_label": int|None, "tmpdir": path|None}
    modality: str
    modality_reason: str
    shape: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    axis: int
    orig_affine: np.ndarray
    orig_header: object
    canon_ornt: np.ndarray
    orig_ornt: np.ndarray
    stacks: Dict[tuple, np.ndarray]   # (img_size, norm_key, slice axis) -> (D, S, S) uint8 model input
    display_image: np.ndarray         # (Zd, Yd, Xd) uint8
    stride: int
    gt: Optional[np.ndarray] = None   # bool (X, Y, Z)
    gt_parts: Optional[List[np.ndarray]] = None   # one bool mask per ground-truth file (MRI: left / right kidney)
    gt_name: Optional[str] = None
    results: Dict[str, Result] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    gt_grid: Dict[int, np.ndarray] = field(default_factory=dict)   # size -> (Z, S, S) bool axial GT (oracle clicks)
    sam_img: Optional[np.ndarray] = None   # float32 (X, Y, Z): the scan normalised for SAM2, made on first use

    def public(self) -> dict:
        dshape = self.display_image.shape[::-1]  # (Xd, Yd, Zd)
        gt_ml = float(self.gt.sum() * np.prod(self.spacing) / 1000) if self.gt is not None else None
        return dict(vid=self.vid, name=self.name, modality=self.modality, modality_reason=self.modality_reason,
                    shape=list(self.shape), spacing=[round(float(s), 4) for s in self.spacing],
                    axis=self.axis, plane=AXIS_NAMES[self.axis],
                    orientation="".join(nib.orientations.ornt2axcodes(self.orig_ornt)),
                    display=dict(shape=list(dshape), stride=self.stride,
                                 spacing=[float(s) * self.stride for s in self.spacing]),
                    has_gt=self.gt is not None, gt_name=self.gt_name, gt_ml=gt_ml,
                    gt_auto=bool(self.gt is not None and self.source.get("gt_found")),
                    results=sorted(self.results))


class Server:
    def __init__(self, args):
        self.args = args
        self.device = self._device(args.device)
        metrics = load_test_metrics(Path(args.results_root))
        self.runs: Dict[str, RunInfo] = {}
        self.hidden: List[str] = []       # SAM2 checkpoints left out because their weights were not found
        if not args.no_sam2:
            sam2, self.hidden = discover_sam2(args)
            self.runs.update(sam2)
        self.runs.update(discover_runs(Path(args.runs_root), metrics))
        self.runs.update(discover_click_runs(Path(args.point_runs_root), metrics))
        self.examples = discover_examples(self.runs, Path(args.data_root))
        self.gt_finder = None if args.no_auto_gt else GroundTruthFinder(Path(args.data_root))
        self.volumes: "OrderedDict[str, Volume]" = OrderedDict()
        self.models: "OrderedDict[str, tuple]" = OrderedDict()
        self.sam_emb: "OrderedDict[tuple, List[torch.Tensor]]" = OrderedDict()  # (vid, sam key, axis, z) -> embeddings
        self.sam_norm = None
        self.jobs: Dict[str, dict] = {}
        self.gpu_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.tmp_root = Path(tempfile.mkdtemp(prefix="kidney_demo_"))

    # -- setup ---------------------------------------------------------------

    @staticmethod
    def _device(name: str) -> torch.device:
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(name)

    def device_label(self) -> str:
        if self.device.type == "cuda":
            return f"GPU: {torch.cuda.get_device_name(self.device)}"
        if self.device.type == "mps":
            return "Apple GPU (MPS)"
        return f"CPU ({torch.get_num_threads()} threads)"

    def info(self) -> dict:
        return dict(device=self.device_label(), device_type=self.device.type,
                    runs=[r.public() for r in self.runs.values()],
                    examples=[{k: v for k, v in e.items() if not k.startswith("_")} for e in self.examples.values()],
                    max_display_voxels=self.args.max_display_voxels, click_raw=bool(self.args.click_raw),
                    max_boxes=SAM2_MAX_BOXES,
                    catalog=dict(training=[dict(key=k, label=lab, hint=h) for k, lab, h in TRAINING_TYPES],
                                 prompts=[dict(key=k, label=lab) for k, lab in PROMPT_TYPES], groups=GROUPS))

    # -- jobs ----------------------------------------------------------------

    def start_job(self, kind: str, fn: Callable[[dict], dict]) -> dict:
        job = dict(id=uuid.uuid4().hex[:12], kind=kind, state="queued", progress=0.0, message="Queued",
                   result=None, error=None, started=time.time())
        self.jobs[job["id"]] = job

        def run():
            job["state"] = "running"
            try:
                job["result"] = fn(job)
                job["progress"] = 1.0
                job["state"] = "done"
                job["message"] = "Done"
            except Exception as e:  # noqa: BLE001 - reported to the browser
                traceback.print_exc()
                job["state"] = "error"
                job["error"] = str(e) or e.__class__.__name__

        threading.Thread(target=run, daemon=True).start()
        # forget old finished jobs
        now = time.time()
        for jid in [j for j, v in self.jobs.items() if v["state"] in ("done", "error") and now - v["started"] > 3600]:
            self.jobs.pop(jid, None)
        return self.job_public(job)

    @staticmethod
    def job_public(job: dict) -> dict:
        return {k: job[k] for k in ("id", "kind", "state", "progress", "message", "result", "error")}

    # -- volumes -------------------------------------------------------------

    def _norm_plan(self, modality: Optional[str] = None) -> Dict[tuple, List[Tuple[int, bool]]]:
        """norm_key -> [(img_size, axial)]: axial=True for click models, which always segment axial
        slices; prompt-free models segment along the scan's acquisition axis. Click models with a grid
        per modality (v3) get the grid of this scan's modality. SAM2 reads its own 1024 px slices."""
        plan: Dict[tuple, List[Tuple[int, bool]]] = {}
        for r in self.runs.values():
            if r.sam or not r.available:
                continue
            plan.setdefault(r.norm_key, [])
            need = (r.grid(modality) if (modality and r.kind == "click") else r.img_size, r.kind == "click")
            if need not in plan[r.norm_key]:
                plan[r.norm_key].append(need)
        if not plan:
            plan[(DEFAULT_CT_WINDOW, DEFAULT_MRI_PCT)] = [(256, False)]
        return plan

    def load_volume(self, job: dict, name: str, source: dict, modality: str, reason: Optional[str] = None) -> dict:
        job["message"] = "Reading NIfTI"
        job["progress"] = 0.05
        orig = nib.load(str(source["image"]))
        canon = nib.as_closest_canonical(orig)
        data = np.asarray(canon.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim != 3:
            raise ValueError(f"Expected a 3D volume, got shape {data.shape}")
        spacing = tuple(float(s) for s in canon.header.get_zooms()[:3])
        guess, why = guess_modality(data)
        if modality not in ("CT", "MRI"):
            modality, reason = guess, f"detected: {why}"
        elif reason is None:
            reason = ("chosen manually, matches auto-detect" if modality == guess
                      else f"chosen manually, auto-detect suggests {guess}")
        axis = choose_slice_axis(np.asarray(spacing))
        job["progress"] = 0.35

        plan = self._norm_plan(modality)
        default_key = (DEFAULT_CT_WINDOW, DEFAULT_MRI_PCT)
        display_key = default_key if default_key in plan else next(iter(plan))
        stacks: Dict[tuple, np.ndarray] = {}
        display_image = None
        stride = display_stride(data.shape, self.args.max_display_voxels)
        # (size, norm_key, slice axis) -> stack; click models need axial slices whatever the acquisition plane
        needs = {key: sorted({(size, AXIAL if axial else axis) for size, axial in v}) for key, v in plan.items()}
        n_steps = sum(len(v) for v in needs.values())
        step = 0
        for key, items in needs.items():
            job["message"] = "Normalising intensities"
            ct_window, mri_pct = key
            img = normalize(data, modality, ct_window=ct_window, mri_pct=mri_pct)
            if key == display_key:
                display_image = to_display(np.round(img * 255).astype(np.uint8), stride)
            for ax in sorted({a for _, a in items}):
                stack = to_slices(img, ax)
                for size in sorted(s for s, a in items if a == ax):
                    job["message"] = f"Resampling {AXIS_NAMES[ax]} slices to {size}×{size}"
                    stacks[(size, key, ax)] = np.round(square_resize(stack, size, False) * 255).astype(np.uint8)
                    step += 1
                    job["progress"] = 0.35 + 0.55 * step / max(n_steps, 1)
                del stack
            del img
        shape = tuple(int(s) for s in data.shape)
        del data

        vol = Volume(vid=uuid.uuid4().hex[:10], name=name, source=source, modality=modality,
                     modality_reason=reason, shape=shape, spacing=spacing, axis=axis,
                     orig_affine=orig.affine, orig_header=orig.header.copy(),
                     canon_ornt=nib.io_orientation(canon.affine), orig_ornt=nib.io_orientation(orig.affine),
                     stacks=stacks, display_image=display_image, stride=stride)
        if not source.get("masks") and source.get("tmpdir") and self.gt_finder is not None \
                and not source.get("gt_searched"):
            job["message"] = "Looking for the ground truth in the dataset"
            source["gt_searched"] = True        # a re-load (other modality) does not search again
            try:
                hit = self.gt_finder.find(Path(source["image"]), name)
            except OSError:
                hit = None
            if hit is not None:
                source.update(masks=hit["masks"], gt_label=hit["gt_label"],
                              gt_found=f"{hit['how']} {hit['modality']} {hit['case_id']}")
        if source.get("masks"):
            job["message"] = "Reading ground truth"
            try:
                self._attach_gt(vol, source["masks"], source.get("gt_label"))
            except ValueError as e:
                if not source.get("gt_found"):
                    raise
                print(f"[demo] ground truth found by {source['gt_found']} does not fit the scan: {e}")
                source.update(masks=[], gt_found=None)
            if source.get("gt_found"):
                vol.gt_name = f"{vol.gt_name} ({source['gt_found']})"
        self._store_volume(vol)
        return vol.public()

    def _attach_gt(self, vol: Volume, paths: List[Path], label: Optional[int], append: bool = False) -> None:
        gt = vol.gt.copy() if (append and vol.gt is not None) else np.zeros(vol.shape, dtype=bool)
        parts = list(vol.gt_parts or ([vol.gt] if vol.gt is not None else [])) if append else []
        for p in paths:
            m = np.asarray(nib.as_closest_canonical(nib.load(str(p))).dataobj)
            if m.ndim == 4:
                m = m[..., 0]
            if tuple(m.shape) != tuple(vol.shape):
                raise ValueError(f"Mask shape {tuple(m.shape)} does not match the scan {tuple(vol.shape)}")
            lab = label
            if lab is None and vol.modality == "CT" and len(paths) == 1:
                # AbdomenCT-1K convention: 1 liver, 2 kidney, 3 spleen, 4 pancreas
                vals = np.unique(m[:: max(1, m.shape[0] // 64), :, :])
                lab = 2 if vals.max() > 1 and 2 in vals else None
            part = (m == lab) if lab is not None else (m > 0)
            gt |= part
            parts.append(part)
        vol.gt = gt
        vol.gt_parts = parts if len(parts) > 1 else None   # SAM2's oracle boxes are per kidney file (test_sam2.py)
        vol.gt_grid.clear()
        names = ", ".join(Path(p).name for p in paths)
        vol.gt_name = f"{vol.gt_name}, {names}" if (append and vol.gt_name) else names
        for r in vol.results.values():
            r.mask_cache.clear()

    def _store_volume(self, vol: Volume) -> None:
        with self.state_lock:
            self.volumes[vol.vid] = vol
            while len(self.volumes) > self.args.max_volumes:
                _, old = self.volumes.popitem(last=False)
                tmp = old.source.get("tmpdir")
                # a re-loaded scan (other modality) shares its upload folder with the old copy
                if tmp and not any(v.source.get("tmpdir") == tmp for v in self.volumes.values()):
                    shutil.rmtree(tmp, ignore_errors=True)

    def get_volume(self, vid: str) -> Volume:
        with self.state_lock:
            vol = self.volumes.get(vid)
            if vol is None:
                raise KeyError("This scan is no longer loaded on the server. Load it again.")
            self.volumes.move_to_end(vid)
            return vol

    # -- models --------------------------------------------------------------

    def _load_click_model(self, run: RunInfo):
        """Same loading as benchmark_click_models.py: build, load best.pt, wrap with the run's own
        inference extras (flip TTA / keep-clicked components) unless --click-raw."""
        cfg = run.cfg
        if cfg.get("model_module"):   # e.g. train_point_prompt_large (pretrained-encoder Click U-Net)
            model = importlib.import_module(cfg["model_module"]).build_click_model(cfg)
        else:
            model = build_model(cfg["arch"], in_ch=cfg["in_ch"], img_size=cfg["img_size"], size=cfg["model_size"],
                                **cfg.get("model_kwargs", {}))
        state = torch.load(run.path / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.to(self.device).eval()
        inf = cfg.get("inference") or {}
        net = model
        if not self.args.click_raw and (inf.get("tta") or inf.get("keep_clicked")):
            module = importlib.import_module(cfg["model_module"]) if cfg.get("model_module") else None
            if module is None or not hasattr(module, "inference_model"):  # U-Net click runs
                module = importlib.import_module("train_point_prompt_large")
            net = module.inference_model(model, bool(inf.get("tta")), bool(inf.get("keep_clicked")))
        return model, net

    def _evict_models(self) -> None:
        """Keep at most --max-models loaded (a SAM2 checkpoint counts once for its box and point entries)."""
        evicted = False
        while len(self.models) > max(1, self.args.max_models):
            key, _ = self.models.popitem(last=False)
            evicted = True
            if key.startswith("sam2:"):
                for k in [k for k in self.sam_emb if k[1] == key[5:]]:
                    self.sam_emb.pop(k, None)
        if evicted and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def get_model(self, run: RunInfo):
        """(network to run, config) of a student; call with gpu_lock held."""
        if not run.available:
            raise ValueError(f"{run.name}: {run.unavailable}")
        if run.id in self.models:
            self.models.move_to_end(run.id)
            return self.models[run.id]
        if run.kind == "click":
            model, net = self._load_click_model(run)
            cfg = run.cfg
        else:
            model, cfg, _ = load_run(run.path, self.device)
            net = model
        if run.params_m is None:
            run.params_m = round(count_params(model) / 1e6, 2)
        self.models[run.id] = (net, cfg)
        self._evict_models()
        return net, cfg

    def get_sam(self, run: RunInfo):
        """The SAM2 model of a SAM2 entry (its box and point entries share it); call with gpu_lock held."""
        if not run.available:
            raise ValueError(f"{run.name}: {run.unavailable}")
        key = "sam2:" + run.sam["key"]
        if key in self.models:
            self.models.move_to_end(key)
            return self.models[key][0]
        teacher = sam_lib().Teacher(run.sam["checkpoint"], self.device, self.args.sam_amp)
        self.models[key] = (teacher, {})
        self._evict_models()
        for r in self.runs.values():
            if r.sam and r.sam["key"] == run.sam["key"]:
                r.params_m = teacher.info.params_M
        return teacher

    @torch.no_grad()
    def _predict(self, model, cfg, vol_u8: np.ndarray, job: dict) -> np.ndarray:
        amp = self.args.amp
        if cfg["arch"] == "unet3d":
            job["message"] = "Running 3D sliding window"
            return predict_volume_3d(model, vol_u8, cfg["patch_depth"], self.device, amp=amp)
        model.eval()
        context = int(cfg.get("context", 1))
        d = vol_u8.shape[0]
        batch = self.args.batch
        prob = np.zeros(vol_u8.shape, dtype=np.float32)
        t = torch.from_numpy(np.asarray(vol_u8, dtype=np.float32) / 255.0)
        for s in range(0, d, batch):
            zs = list(range(s, min(s + batch, d)))
            idx = torch.tensor([[min(max(z + o, 0), d - 1) for o in range(-context, context + 1)] for z in zs])
            x = t[idx].to(self.device)
            with autocast_ctx(self.device, amp):
                out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            logit = out.float()
            if self.args.tta:
                flip = model(x.flip(-1))
                flip = flip[0] if isinstance(flip, (list, tuple)) else flip
                logit = (logit + flip.float().flip(-1)) / 2
            prob[zs[0]:zs[-1] + 1] = torch.sigmoid(logit)[:, 0].cpu().numpy()
            job["progress"] = 0.1 + 0.8 * (zs[-1] + 1) / d
            job["message"] = f"Segmenting slice {zs[-1] + 1} of {d}"
        return prob

    def run_model(self, job: dict, vid: str, rid: str) -> dict:
        vol = self.get_volume(vid)
        run = self.runs.get(rid)
        if run is None:
            raise KeyError(f"Unknown model {rid}")
        if run.kind == "click":
            raise ValueError(f"{run.name} needs clicks: click the kidneys on an axial slice")
        if run.kind == "box":
            raise ValueError(f"{run.name} needs boxes: drag a box around each kidney on an axial slice")
        if not run.available:
            raise ValueError(f"{run.name}: {run.unavailable}")
        if rid in vol.results:
            return self.result_public(vol, vol.results[rid])
        job["message"] = "Waiting for the GPU" if self.device.type != "cpu" else "Waiting for the previous model"
        with self.gpu_lock:
            if rid in vol.results:
                return self.result_public(vol, vol.results[rid])
            job["message"] = "Loading checkpoint"
            job["progress"] = 0.05
            model, cfg = self.get_model(run)
            key = (run.img_size, run.norm_key, vol.axis)
            stack = vol.stacks.get(key)
            if stack is None:
                raise RuntimeError("This scan was loaded before the model list changed. Load it again.")
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            prob = self._predict(model, cfg, stack, job)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.time() - t0
        job["message"] = "Mapping back to the scan grid"
        native = np.empty(vol.shape, dtype=np.uint8)
        view = np.moveaxis(native, vol.axis, 0)   # (D, h, w) view into the canonical array
        h, w = view.shape[1:]
        p = max(h, w)
        ph, pw = (p - h) // 2, (p - w) // 2
        for s in range(0, prob.shape[0], 16):
            tt = torch.from_numpy(prob[s:s + 16])[:, None]
            tt = F.interpolate(tt, size=(p, p), mode="bilinear", align_corners=False)[:, 0, ph:ph + h, pw:pw + w]
            view[s:s + 16] = np.floor(tt.clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)
        res = Result(run_id=rid, prob=native, seconds=seconds, slices=int(prob.shape[0]))
        with vol.lock:
            vol.results[rid] = res
        return self.result_public(vol, res)

    # -- prompted models (click students, SAM2) ---------------------------------

    def _prompt_run(self, rid: str, kinds=("click", "box")) -> RunInfo:
        run = self.runs.get(rid)
        if run is None:
            raise KeyError(f"Unknown model {rid}")
        if run.kind not in kinds:
            what = {"click": "a point-prompted (click) model", "box": "a box-prompted model"}
            raise ValueError(f"{run.name} is not " + " or ".join(what[k] for k in kinds))
        if not run.available:
            raise ValueError(f"{run.name}: {run.unavailable}")
        return run

    def _click_run(self, rid: str) -> RunInfo:
        return self._prompt_run(rid, ("click",))

    @torch.no_grad()
    def _click_forward(self, net, cfg: dict, stack: np.ndarray, items, job: Optional[dict] = None,
                       sigma: Optional[float] = None) -> Dict[int, np.ndarray]:
        """stack (Z, S, S) uint8 axial model input; items [(z, [(row, col) on the S x S grid], [negative
        clicks])] -> {z: (S, S) probability}. Same input encoding as benchmark_click_models.predict_volume;
        runs with negative clicks (v3 --prompt corrective) get a negative-click map as last channel."""
        L = click_lib()
        neg_on = bool(cfg.get("negative_clicks"))
        k_max = max([max(1, int(cfg.get("max_clicks", 1)))] + ([len(it[1]) for it in items] if neg_on else []))
        sigma = float(cfg["click_sigma"] if sigma is None else sigma)
        context = int(cfg.get("context", 0) or 0)  # 2.5D click runs (train_point_prompt_v2.py)
        d = stack.shape[0]
        out: Dict[int, np.ndarray] = {}
        batch = max(1, int(round(self.args.batch * (256 / stack.shape[-1]) ** 2)))   # --batch is for 256 px grids
        for s in range(0, len(items), batch):
            chunk = items[s:s + batch]
            x = torch.from_numpy(np.stack([stack[[min(max(it[0] + o, 0), d - 1) for o in range(-context, context + 1)]]
                                           for it in chunk])).to(self.device).float() / 255.0
            pts = np.zeros((len(chunk), k_max, 2), np.float32)
            val = np.zeros((len(chunk), k_max), np.float32)
            for i, it in enumerate(chunk):
                for j, rc in enumerate(it[1][:k_max]):
                    pts[i, j] = rc
                    val[i, j] = 1.0
            pts_t, val_t = torch.from_numpy(pts).to(self.device), torch.from_numpy(val).to(self.device)
            inp = L.make_input(x, pts_t, val_t, sigma)
            if neg_on:
                n_neg = max([len(it[2]) if len(it) > 2 else 0 for it in chunk] + [0])
                npt = np.zeros((len(chunk), n_neg, 2), np.float32)
                nval = np.zeros((len(chunk), n_neg), np.float32)
                for i, it in enumerate(chunk):
                    for j, rc in enumerate(it[2] if len(it) > 2 else []):
                        npt[i, j] = rc
                        nval[i, j] = 1.0
                neg_map = (L.click_heatmap(torch.from_numpy(npt).to(self.device), torch.from_numpy(nval).to(self.device),
                                           x.shape[-1], sigma) if n_neg else torch.zeros_like(x[:, :1]))
                inp = torch.cat([inp, neg_map.to(inp.dtype)], 1)
            with autocast_ctx(self.device, self.args.amp):
                logit = L.main_logit(net(inp))
            p = torch.sigmoid(logit.float())[:, 0].cpu().numpy()
            for i, it in enumerate(chunk):
                out[it[0]] = p[i]
            if job is not None and len(items) > batch:
                job["progress"] = 0.1 + 0.8 * min(s + batch, len(items)) / len(items)
                job["message"] = f"Segmenting clicked slice {min(s + batch, len(items))} of {len(items)}"
        return out

    def _click_result(self, vol: Volume, rid: str) -> Result:
        """The prompted model's result on this scan (created empty on first use); call with vol.lock held."""
        run = self.runs.get(rid)
        kind = run.kind if run else "click"
        res = vol.results.get(rid)
        if res is None or res.kind != kind:
            res = Result(run_id=rid, prob=np.zeros(vol.shape, np.uint8), seconds=0.0, slices=0, kind=kind)
            vol.results[rid] = res
        return res

    def _store_click_slices(self, vol: Volume, res: Result, probs: Dict[int, np.ndarray]) -> None:
        """(S, S) grid probabilities -> the native axial slices of res.prob (inverse of square_resize)."""
        X, Y, _ = vol.shape
        zs = sorted(probs)
        for s in range(0, len(zs), 32):
            chunk = zs[s:s + 32]
            native = unsquare_resize(np.stack([probs[z] for z in chunk]), X, Y)
            u8 = np.floor(np.clip(native, 0, 1) * 255 + 0.5).astype(np.uint8)
            for i, z in enumerate(chunk):
                res.prob[:, :, z] = u8[i]

    def _click_stack(self, vol: Volume, run: RunInfo) -> np.ndarray:
        stack = vol.stacks.get((run.grid(vol.modality), run.norm_key, AXIAL))
        if stack is None:
            raise RuntimeError("This scan was loaded before the model list changed. Load it again.")
        return stack

    def run_clicks(self, job: dict, vid: str, rid: str, slices: Dict[int, list], reset: bool = False) -> dict:
        """Set the clicks of some axial slices (canonical voxel (x, y) per kidney; [] clears a slice) and
        segment those slices. reset=True first drops every earlier click of this model on the scan."""
        run = self._click_run(rid)
        if run.sam:
            return self._sam_prompts(job, vid, run, slices, reset)
        vol = self.get_volume(vid)
        X, Y, Z = vol.shape
        clean: Dict[int, List[Tuple[float, float]]] = {}
        negs: Dict[int, List[Tuple[float, float]]] = {}
        for z, pts in slices.items():
            z = int(z)
            if not 0 <= z < Z:
                raise ValueError(f"Axial slice {z} is outside the scan (0-{Z - 1})")
            out, neg = [], []
            for pt in pts:   # [x, y] = positive click, [x, y, -1] = negative click
                x, y = float(pt[0]), float(pt[1])
                if not (-1 <= x <= X and -1 <= y <= Y):
                    raise ValueError("A click lies outside the scan")
                xy = (min(max(x, 0.0), X - 1.0), min(max(y, 0.0), Y - 1.0))
                (neg if len(pt) > 2 and float(pt[2]) < 0 else out).append(xy)
            if len(out) > run.max_clicks:
                raise ValueError(f"{run.name} takes at most {run.max_clicks} positive click(s) per slice"
                                 + ("" if run.negative_clicks else ", one per kidney"))
            if neg and not out:
                raise ValueError("A slice needs a positive click on a kidney before negative clicks")
            clean[z] = out
            negs[z] = neg if run.negative_clicks else []   # one-click models ignore negative clicks
        L = click_lib()
        S = run.grid(vol.modality)
        items = [(z, [L.native_to_grid(x, y, X, Y, S) for x, y in pts], [L.native_to_grid(x, y, X, Y, S) for x, y in negs[z]])
                 for z, pts in sorted(clean.items()) if pts]
        job["message"] = "Waiting for the GPU" if self.device.type != "cpu" else "Waiting for the previous model"
        with self.gpu_lock:
            job["message"] = "Loading checkpoint" if run.id not in self.models else "Segmenting"
            net, cfg = self.get_model(run)
            stack = self._click_stack(vol, run)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            probs = (self._click_forward(net, cfg, stack, items, job, sigma=run.click_setting("click_sigma", vol.modality))
                     if items else {})
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.time() - t0
        job["message"] = "Mapping back to the scan grid"
        with vol.lock:
            res = self._click_result(vol, rid)
            if reset:
                res.prob[:] = 0
                res.clicks = {}
            if clean or reset:
                res.oracle = False
            for z, pts in clean.items():
                if not pts:
                    res.prob[:, :, z] = 0
                    res.clicks.pop(z, None)
            self._store_click_slices(vol, res, probs)
            for z, pts in clean.items():
                if pts:
                    res.clicks[z] = pts
            res.seconds, res.slices = seconds, len(items)
            res.version += 1
            res.mask_cache.clear()
        return dict(self.result_public(vol, res), changed=sorted(clean))

    def run_boxes(self, job: dict, vid: str, rid: str, slices: Dict[int, list], reset: bool = False) -> dict:
        """Set the boxes of some axial slices ([x0, y0, x1, y1] canonical voxel coordinates, one per
        kidney; [] clears a slice) and segment those slices with a box-prompted SAM2."""
        run = self._prompt_run(rid, ("box",))
        return self._sam_prompts(job, vid, run, slices, reset)

    def _gt_grid(self, vol: Volume, size: int) -> np.ndarray:
        """Axial ground truth on the model grid (Z, S, S), resampled like the training cache."""
        with vol.lock:
            g = vol.gt_grid.get(size)
        if g is None:
            g = square_resize(to_slices(vol.gt, AXIAL), size, True) >= 0.5
            with vol.lock:
                vol.gt_grid[size] = g
        return g

    def run_oracle(self, job: dict, vid: str, rid: str) -> dict:
        """Prompts from the ground truth on every kidney slice, then segment all those slices: one click per
        kidney at its centre on every axial kidney slice for the click students (benchmark_click_models.py),
        the protocol of test_sam2.py / test_sam2_points.py for SAM2."""
        run = self._prompt_run(rid)
        if run.sam:
            return self._sam_oracle(job, vid, run)
        vol = self.get_volume(vid)
        if vol.gt is None:
            raise ValueError("Oracle clicks come from the ground truth: load a ground-truth mask first")
        X, Y, Z = vol.shape
        job["message"] = "Placing one click per kidney from the ground truth"
        job["progress"] = 0.03
        S = run.grid(vol.modality)
        grid = self._gt_grid(vol, S)
        L = click_lib()
        side_gap = int(run.click_setting("side_gap", vol.modality) or 8)
        min_area = max(1, int(round(CLICK_MIN_AREA * (S / 256) ** 2)))   # same physical size on every grid
        items = []
        for z in np.where(grid.reshape(Z, -1).any(1))[0]:
            lab, areas = L.kidney_instances(grid[z], side_gap)
            clicks = [L.centre_click(lab == k) for k in range(1, len(areas)) if areas[k] >= min_area]
            if clicks:
                items.append((int(z), clicks[:2]))
        if not items:
            raise ValueError("The ground truth has no axial kidney slice to click")
        job["message"] = "Waiting for the GPU" if self.device.type != "cpu" else "Waiting for the previous model"
        with self.gpu_lock:
            job["message"] = "Loading checkpoint" if run.id not in self.models else "Segmenting"
            net, cfg = self.get_model(run)
            stack = self._click_stack(vol, run)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            probs = self._click_forward(net, cfg, stack, items, job, sigma=run.click_setting("click_sigma", vol.modality))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.time() - t0
        job["message"] = "Mapping back to the scan grid"
        with vol.lock:
            res = self._click_result(vol, rid)
            res.prob[:] = 0
            self._store_click_slices(vol, res, probs)
            res.clicks = {z: [tuple(float(np.clip(v, 0, n - 1)) for v, n in zip(grid_to_native(r, c, X, Y, S), (X, Y)))
                              for r, c in clicks] for z, clicks in items}
            res.oracle = True
            res.axis = AXIAL
            res.n_prompts, res.n_prompt_slices = sum(len(c) for _, c in items), len(items)
            res.seconds, res.slices = seconds, len(items)
            res.version += 1
            res.mask_cache.clear()
            clicks_out = {str(z): [[round(x, 2), round(y, 2)] for x, y in pts] for z, pts in res.clicks.items()}
        return dict(self.result_public(vol, res), clicks=clicks_out)

    # -- SAM2 ---------------------------------------------------------------------

    def _teacher_norm(self):
        if self.sam_norm is None:
            L = sam_lib()
            d = _read_json(Path(self.args.data_root) / "teacher_norm.json")
            self.sam_norm = L.Norm.from_dict(d.get("norm", d)) if d else L.Norm(**SAM2_TEACHER_NORM)
        return self.sam_norm

    def _sam_volume(self, vol: Volume) -> np.ndarray:
        """The scan normalised like the SAM2 tests (teacher_norm.json), float32 (X, Y, Z) so that SAM2 sees exactly
        the test's input; call with gpu_lock held."""
        if vol.sam_img is None:
            img = nib.as_closest_canonical(nib.load(str(vol.source["image"])))
            data = np.asarray(img.dataobj, dtype=np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            if tuple(data.shape) != tuple(vol.shape):
                raise RuntimeError("The scan file changed since it was loaded. Load it again.")
            vol.sam_img = self._teacher_norm().apply(data, vol.modality).astype(np.float32, copy=False)
        return vol.sam_img

    def _sam_images(self, vol: Volume, axis: int, zs: List[int], size: int) -> np.ndarray:
        """(len(zs), size, size) float32 in [0, 1]: slices along `axis`, padded to a square and resized
        (distillation.teacher.CaseSlicer.images)."""
        stack = np.moveaxis(np.take(self._sam_volume(vol), zs, axis=axis), axis, 0).astype(np.float32)
        return np.clip(square_resize(stack, size, is_mask=False), 0.0, 1.0)

    def _sam_embed(self, vol: Volume, run: RunInfo, teacher, axis: int, zs: List[int], cache: bool) -> List[torch.Tensor]:
        """SAM2 image embeddings of slices zs; with cache=True, recently prompted slices are reused."""
        if not cache:
            return teacher.encode(teacher.pixel_values(self._sam_images(vol, axis, zs, teacher.size)))
        key = run.sam["key"]
        have = {z: self.sam_emb.get((vol.vid, key, axis, z)) for z in zs}
        miss = [z for z in zs if have[z] is None]
        if miss:
            emb = teacher.encode(teacher.pixel_values(self._sam_images(vol, axis, miss, teacher.size)))
            for i, z in enumerate(miss):
                have[z] = [e[i:i + 1].clone() for e in emb]
                self.sam_emb[(vol.vid, key, axis, z)] = have[z]
        for z in zs:
            if (vol.vid, key, axis, z) in self.sam_emb:
                self.sam_emb.move_to_end((vol.vid, key, axis, z))
        while len(self.sam_emb) > max(0, self.args.sam_cache):
            self.sam_emb.popitem(last=False)
        return [torch.cat([have[z][lvl] for z in zs]) for lvl in range(len(have[zs[0]]))]

    def _sam_run(self, vol: Volume, run: RunInfo, teacher, axis: int, items, job: Optional[dict],
                 cache: bool) -> Dict[int, np.ndarray]:
        """items [(z, prompts)] -> {z: (L, L) merged low-res logits}; prompts are boxes [x0, y0, x1, y1] or
        [[x, y]] points (one per kidney) in SAM input pixels."""
        out: Dict[int, np.ndarray] = {}
        bs = max(1, int(self.args.sam_batch))
        multimask = bool(run.sam.get("multimask"))
        for s in range(0, len(items), bs):
            chunk = items[s:s + bs]
            zs = [z for z, _ in chunk]
            emb = self._sam_embed(vol, run, teacher, axis, zs, cache)
            prompts = [p for _, p in chunk]
            low = teacher.decode(emb, prompts) if run.kind == "box" else sam_decode_points(teacher, emb, prompts, multimask)
            low = low.float().cpu().numpy()
            for i, z in enumerate(zs):
                out[z] = low[i]
            if job is not None and len(items) > bs:
                job["progress"] = 0.1 + 0.8 * min(s + bs, len(items)) / len(items)
                job["message"] = f"SAM2 on prompted slice {min(s + bs, len(items))} of {len(items)}"
        return out

    @staticmethod
    def _store_sam_slices(vol: Volume, res: Result, axis: int, lows: Dict[int, np.ndarray]) -> None:
        """(L, L) logits -> native slices along `axis` of res.prob: resized like test_sam2.py (logits,
        then sigmoid), so the 0.5 threshold is its logit > 0."""
        if not lows:
            return
        view = np.moveaxis(res.prob, axis, 0)
        h, w = view.shape[1:]
        zs = sorted(lows)
        for s in range(0, len(zs), 16):
            chunk = zs[s:s + 16]
            logit = unsquare_resize(np.stack([lows[z] for z in chunk]), h, w)
            u8 = np.floor(torch.sigmoid(torch.from_numpy(logit)).numpy() * 255 + 0.5).astype(np.uint8)
            for i, z in enumerate(chunk):
                view[z] = u8[i]

    @staticmethod
    def _box_to_sam(b, X: int, Y: int, S: int) -> List[float]:
        """Canonical [x0, y0, x1, y1] on an axial slice -> SAM box (x = slice column, y = slice row) on the S grid."""
        g = click_lib().native_to_grid
        r0, c0 = g(b[0], b[1], X, Y, S)
        r1, c1 = g(b[2], b[3], X, Y, S)
        return [min(c0, c1), min(r0, r1), max(c0, c1), max(r0, r1)]

    @staticmethod
    def _box_from_sam(b, X: int, Y: int, S: int) -> Tuple[float, float, float, float]:
        x0, y0 = grid_to_native(b[1], b[0], X, Y, S)
        x1, y1 = grid_to_native(b[3], b[2], X, Y, S)
        cx = lambda v: float(np.clip(v, 0, X - 1))  # noqa: E731
        cy = lambda v: float(np.clip(v, 0, Y - 1))  # noqa: E731
        return cx(min(x0, x1)), cy(min(y0, y1)), cx(max(x0, x1)), cy(max(y0, y1))

    def _sam_prompts(self, job: dict, vid: str, run: RunInfo, slices: Dict[int, list], reset: bool) -> dict:
        """SAM2 on hand-placed prompts of some axial slices: clicks [[x, y], ...] or boxes
        [[x0, y0, x1, y1], ...] in canonical voxel coordinates, one per kidney ([] clears a slice).
        Each prompt is one kidney; the kidneys' logits are max-merged (test_sam2.py)."""
        vol = self.get_volume(vid)
        box = run.kind == "box"
        X, Y, Z = vol.shape
        clean: Dict[int, list] = {}
        for z, items in slices.items():
            z = int(z)
            if not 0 <= z < Z:
                raise ValueError(f"Axial slice {z} is outside the scan (0-{Z - 1})")
            out = []
            for it in items:
                if box:
                    if len(it) < 4:
                        raise ValueError("A box is [x0, y0, x1, y1]")
                    x0, x1 = sorted((float(it[0]), float(it[2])))
                    y0, y1 = sorted((float(it[1]), float(it[3])))
                    if x1 < -1 or y1 < -1 or x0 > X or y0 > Y:
                        raise ValueError("A box lies outside the scan")
                    x0, x1, y0, y1 = max(x0, 0.0), min(x1, X - 1.0), max(y0, 0.0), min(y1, Y - 1.0)
                    if x1 - x0 < 1 or y1 - y0 < 1:
                        raise ValueError("A box needs some width and height")
                    out.append((x0, y0, x1, y1))
                else:
                    if len(it) > 2 and float(it[2]) < 0:
                        continue   # SAM2 takes positive points only here, as in its tests
                    x, y = float(it[0]), float(it[1])
                    if not (-1 <= x <= X and -1 <= y <= Y):
                        raise ValueError("A click lies outside the scan")
                    out.append((min(max(x, 0.0), X - 1.0), min(max(y, 0.0), Y - 1.0)))
            limit = SAM2_MAX_BOXES if box else run.max_clicks
            if len(out) > limit:
                raise ValueError(f"{run.name} takes at most {limit} {'boxes' if box else 'clicks'} per slice, one per kidney")
            clean[z] = out
        job["message"] = "Waiting for the GPU" if self.device.type != "cpu" else "Waiting for the previous model"
        with self.gpu_lock:
            loaded = ("sam2:" + run.sam["key"]) in self.models
            job["message"] = "Segmenting" if loaded else "Loading SAM2 (about 0.9 GB)"
            job["progress"] = 0.05
            teacher = self.get_sam(run)
            S = teacher.size
            g = click_lib().native_to_grid
            items = []
            for z, pts in sorted(clean.items()):
                if pts:
                    items.append((z, [self._box_to_sam(b, X, Y, S) for b in pts] if box
                                  else [[[c, r]] for r, c in (g(x, y, X, Y, S) for x, y in pts)]))
            job["message"] = "Segmenting"
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            lows = self._sam_run(vol, run, teacher, AXIAL, items, job, cache=True) if items else {}
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.time() - t0
        job["message"] = "Mapping back to the scan grid"
        with vol.lock:
            res = self._click_result(vol, run.id)
            if reset or res.axis != AXIAL:   # an oracle result on another plane does not mix with axial prompts
                res.prob[:] = 0
                res.clicks, res.boxes = {}, {}
            res.axis = AXIAL
            if clean or reset:
                res.oracle = False
            store = res.boxes if box else res.clicks
            for z, pts in clean.items():
                if not pts:
                    res.prob[:, :, z] = 0
                    store.pop(z, None)
            self._store_sam_slices(vol, res, AXIAL, lows)
            for z, pts in clean.items():
                if pts:
                    store[z] = pts
            res.seconds, res.slices = seconds, len(items)
            res.version += 1
            res.mask_cache.clear()
        return dict(self.result_public(vol, res), changed=sorted(clean))

    def _sam_oracle_prompts(self, vol: Volume, box: bool, axis: int, S: int):
        """[(z, prompts)] for every ground-truth kidney slice along `axis`, at SAM2's input size: a box per
        kidney component of every ground-truth file (test_sam2.py), or one centre point per kidney
        (test_sam2_points.py)."""
        L, C = sam_lib(), click_lib()
        parts = vol.gt_parts or [vol.gt]
        other = tuple(a for a in range(3) if a != axis)
        zs = np.where(vol.gt.any(axis=other))[0].tolist()
        scale = S / 256.0
        items = []
        for s in range(0, len(zs), 16):
            chunk = zs[s:s + 16]
            inst = [square_resize(np.moveaxis(np.take(p, chunk, axis=axis), axis, 0).astype(np.float32), S, True)
                    .astype(np.uint8) for p in parts]
            for i, z in enumerate(chunk):
                if box:
                    prompts = L.kidney_boxes([m[i] for m in inst], SAM2_BOX_MIN_AREA, SAM2_BOX_MAX, SAM2_BOX_PAD)
                else:
                    merged = np.zeros(inst[0][i].shape, bool)
                    for m in inst:
                        merged |= m[i] > 0
                    lab, areas = C.kidney_instances(merged, int(round(SAM2_PT_SIDE_GAP * scale)))
                    prompts = []
                    for k in range(1, len(areas)):
                        if areas[k] >= int(round(SAM2_PT_MIN_AREA * scale ** 2)):
                            r, c = C.centre_click(lab == k)
                            prompts.append([[float(c), float(r)]])
                if prompts:
                    items.append((int(z), prompts))
        return items

    def _sam_oracle(self, job: dict, vid: str, run: RunInfo) -> dict:
        """SAM2's test protocol on this scan: oracle prompts on every kidney slice of the acquisition plane."""
        vol = self.get_volume(vid)
        if vol.gt is None:
            raise ValueError("Oracle prompts come from the ground truth: load a ground-truth mask first")
        box = run.kind == "box"
        axis = vol.axis
        X, Y, _ = vol.shape
        job["message"] = "Waiting for the GPU" if self.device.type != "cpu" else "Waiting for the previous model"
        with self.gpu_lock:
            loaded = ("sam2:" + run.sam["key"]) in self.models
            job["message"] = "Loading SAM2 (about 0.9 GB)" if not loaded else "Placing prompts from the ground truth"
            job["progress"] = 0.03
            teacher = self.get_sam(run)
            S = teacher.size
            job["message"] = f"Placing {'a box' if box else 'one point'} per kidney from the ground truth"
            items = self._sam_oracle_prompts(vol, box, axis, S)
            if not items:
                raise ValueError("The ground truth has no kidney slice to prompt")
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            lows = self._sam_run(vol, run, teacher, axis, items, job, cache=False)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.time() - t0
        job["message"] = "Mapping back to the scan grid"
        with vol.lock:
            res = self._click_result(vol, run.id)
            res.prob[:] = 0
            res.clicks, res.boxes = {}, {}
            res.axis = axis
            self._store_sam_slices(vol, res, axis, lows)
            if axis == AXIAL:   # prompts on axial slices can be drawn in the browser
                if box:
                    res.boxes = {z: [self._box_from_sam(b, X, Y, S) for b in p] for z, p in items}
                else:
                    res.clicks = {z: [tuple(float(np.clip(v, 0, n - 1)) for v, n in
                                            zip(grid_to_native(q[0][1], q[0][0], X, Y, S), (X, Y))) for q in p]
                                  for z, p in items}
            res.oracle = True
            res.n_prompts, res.n_prompt_slices = sum(len(p) for _, p in items), len(items)
            res.seconds, res.slices = seconds, len(items)
            res.version += 1
            res.mask_cache.clear()
            out = dict(self.result_public(vol, res))
            if box:
                out["boxes"] = {str(z): [[round(v, 2) for v in b] for b in bs] for z, bs in res.boxes.items()}
            else:
                out["clicks"] = {str(z): [[round(x, 2), round(y, 2)] for x, y in pts] for z, pts in res.clicks.items()}
        return out

    # -- results --------------------------------------------------------------------

    def _keep_clicked(self, vol: Volume, res: Result, mask: np.ndarray) -> np.ndarray:
        """Per clicked slice, keep only the predicted blobs under a click or within CLICK_KEEP_DIST grid px
        of one (predict_point_prompt.clicked_components)."""
        run = self.runs.get(res.run_id)
        size = run.grid(vol.modality) if run else 256
        X, Y, _ = vol.shape
        max_dist = CLICK_KEEP_DIST * max(X, Y) / size
        cc = click_lib().clicked_components
        for z, clicks in res.clicks.items():
            sl = mask[:, :, z]
            if sl.any():
                mask[:, :, z] = cc(sl, clicks, max_dist=max_dist)
        return mask

    @staticmethod
    def _prompt_counts(res: Result) -> Tuple[int, int]:
        """(prompts, prompted slices) of a prompted result; call with vol.lock held."""
        if res.oracle and res.n_prompt_slices:
            return res.n_prompts, res.n_prompt_slices
        n = sum(len(v) for v in res.clicks.values()) + sum(len(v) for v in res.boxes.values())
        return n, len(set(res.clicks) | set(res.boxes))

    def result_public(self, vol: Volume, res: Result) -> dict:
        run = self.runs.get(res.run_id)
        out = dict(vid=vol.vid, run_id=res.run_id, seconds=round(res.seconds, 3), slices=res.slices,
                   ms_per_slice=round(1000 * res.seconds / max(res.slices, 1), 2),
                   params_m=run.params_m if run else None, kind=res.kind)
        if res.kind in ("click", "box"):
            n, k = self._prompt_counts(res)
            out.update(prompt="box" if res.kind == "box" else "point", prompts=n, prompt_slices=k,
                       oracle=res.oracle, prompt_axis=AXIS_NAMES.get(res.axis, "axial"))
        return out

    def mask_and_stats(self, vol: Volume, rid: str, thr: float, pp: bool):
        res = vol.results.get(rid)
        if res is None:
            raise KeyError("Run this model on the scan first.")
        run = self.runs.get(rid)
        sam = bool(run and run.sam)
        cut = threshold_cut(thr)
        with vol.lock:
            key = (cut, bool(pp), vol.gt is not None, res.version)
            if key in res.mask_cache:
                return res.mask_cache[key]
            mask = res.prob >= cut
            clicks = {z: list(v) for z, v in res.clicks.items()}
            zs = sorted(set(res.clicks) | set(res.boxes))
            oracle = res.oracle
            n_prompts, n_slices = self._prompt_counts(res)
        prompted = res.kind in ("click", "box")
        if prompted:
            # click students: post-processing = keep the clicked blobs of each clicked slice (3D largest
            # components would drop clicked slices that are not connected to the others). SAM2 is shown as
            # predicted, as in its tests.
            if pp and clicks and not sam:
                mask = self._keep_clicked(vol, SimpleNamespace(run_id=res.run_id, clicks=clicks), mask)
        elif pp:
            mask = keep_largest_components(mask)
        vox = int(mask.sum())
        stats = dict(threshold=cut / 255, postprocess=bool(pp) and not sam, voxels=vox,
                     volume_ml=round(vox * float(np.prod(vol.spacing)) / 1000, 2))
        if prompted:
            stats.update(kind=res.kind, prompt="box" if res.kind == "box" else "point", prompts=n_prompts,
                         prompt_slices=n_slices, oracle=oracle, scope="volume" if oracle else "prompted slices")
        if vol.gt is not None and (not prompted or oracle):
            stats.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in overlap_metrics(mask, vol.gt).items()})
            sd = surface_distances(mask, vol.gt, vol.spacing)
            stats.update({k: (None if math.isnan(v) else round(v, 2)) for k, v in sd.items()})
        elif vol.gt is not None and zs:
            # hand-placed prompts segment a few axial slices: score those slices only (2D, no surface distances)
            stats.update({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in overlap_metrics(mask[:, :, zs], vol.gt[:, :, zs]).items()})
            stats.update(hd95=None, assd=None)
        out = (mask, stats)
        with vol.lock:
            res.mask_cache.clear()   # keep only the latest setting per result (memory)
            res.mask_cache[key] = out
        return out

    def export_mask(self, vol: Volume, rid: str, thr: float, pp: bool) -> bytes:
        mask, _ = self.mask_and_stats(vol, rid, thr, pp)
        tr = nib.orientations.ornt_transform(vol.canon_ornt, vol.orig_ornt)
        out = nib.orientations.apply_orientation(mask.astype(np.uint8), tr)
        hdr = vol.orig_header.copy()
        hdr.set_data_dtype(np.uint8)
        try:
            hdr.set_slope_inter(1.0, 0.0)
        except Exception:
            pass
        img = nib.Nifti1Image(out, vol.orig_affine, hdr)
        tmp = self.tmp_root / f"export_{uuid.uuid4().hex}.nii.gz"
        nib.save(img, str(tmp))
        try:
            return tmp.read_bytes()
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


def _safe_suffix(name: str) -> str:
    n = name.lower()
    if n.endswith(".nii.gz"):
        return ".nii.gz"
    if n.endswith(".nii"):
        return ".nii"
    raise ValueError("Use a NIfTI file (.nii or .nii.gz).")


class Handler(BaseHTTPRequestHandler):
    server_version = "KidneyDemo/1.0"
    protocol_version = "HTTP/1.1"
    app: Server = None  # set in main()

    def log_message(self, fmt, *args):  # quieter console: only errors and non-polling requests
        if "/api/job" in self.path:
            return
        sys.stderr.write("[demo] %s\n" % (fmt % args))

    # -- helpers ---------------------------------------------------------------

    def _q(self) -> Dict[str, str]:
        return {k: v[-1] for k, v in parse_qs(urlparse(self.path).query).items()}

    def _send(self, status: int, body: bytes, ctype: str, headers: Optional[dict] = None, compress=False):
        if compress and len(body) > 2048 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gzip.compress(body, compresslevel=1)
            headers = dict(headers or {}, **{"Content-Encoding": "gzip"})
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, message: str):
        self._json({"error": message}, status)

    def _binary(self, arr: np.ndarray, headers: Optional[dict] = None):
        self._send(200, np.ascontiguousarray(arr).tobytes(), "application/octet-stream", headers, compress=True)

    def _read_json_body(self, limit: int = 8 << 20) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > limit:
            raise ValueError("Request body too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON: {e}") from None
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object")
        return body

    def _read_body_to(self, path: Path) -> int:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("The upload was empty.")
        left = length
        with path.open("wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    raise ValueError("The upload was interrupted.")
                f.write(chunk)
                left -= len(chunk)
        return length

    def _prompt_slices(self) -> Tuple[Dict[int, list], bool]:
        body = self._read_json_body()
        raw = body.get("slices") or {}
        if not isinstance(raw, dict):
            raise ValueError("'slices' must map slice index -> list of prompts")
        return {int(z): list(v or []) for z, v in raw.items()}, bool(body.get("reset"))

    # -- routes ----------------------------------------------------------------

    def do_GET(self):
        app = self.app
        path = urlparse(self.path).path
        q = self._q()
        try:
            if path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8", compress=True)
            elif path == "/api/info":
                self._json(app.info())
            elif path == "/api/job":
                job = app.jobs.get(q.get("id", ""))
                if job is None:
                    return self._error(404, "Unknown job")
                self._json(app.job_public(job))
            elif path == "/api/volume/image":
                vol = app.get_volume(q["vid"])
                self._binary(vol.display_image)
            elif path == "/api/volume/gt":
                vol = app.get_volume(q["vid"])
                if vol.gt is None:
                    return self._error(404, "This scan has no ground truth")
                self._binary(to_display(vol.gt.astype(np.uint8), vol.stride))
            elif path == "/api/result/prob":
                vol = app.get_volume(q["vid"])
                res = vol.results.get(q["rid"])
                if res is None:
                    return self._error(404, "Run this model on the scan first.")
                self._binary(to_display(res.prob, vol.stride))
            elif path == "/api/result/mask":
                vol = app.get_volume(q["vid"])
                mask, stats = app.mask_and_stats(vol, q["rid"], float(q.get("thr", 0.5)), q.get("pp", "1") == "1")
                self._binary(to_display(mask.astype(np.uint8), vol.stride), {"X-Stats": json.dumps(stats)})
            elif path == "/api/result/slices":
                # a few axial slices of a prompted model's result in display layout: for every z in zs the
                # probability slice (Yd, Xd) then the mask slice (Yd, Xd); stats in X-Stats
                vol = app.get_volume(q["vid"])
                res = vol.results.get(q["rid"])
                if res is None:
                    return self._error(404, "Run this model on the scan first.")
                mask, stats = app.mask_and_stats(vol, q["rid"], float(q.get("thr", 0.5)), q.get("pp", "1") == "1")
                f = vol.stride
                parts = []
                for z in [int(v) for v in q.get("zs", "").split(",") if v.strip()]:
                    if not 0 <= z < vol.shape[AXIAL] or z % f:
                        raise ValueError(f"Slice {z} is not an axial slice shown in the browser")
                    parts.append(res.prob[::f, ::f, z].T.ravel())
                    parts.append(mask[::f, ::f, z].T.astype(np.uint8).ravel())
                body = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
                self._binary(body, {"X-Stats": json.dumps(stats)})
            elif path == "/api/download":
                vol = app.get_volume(q["vid"])
                rid = q["rid"]
                data = app.export_mask(vol, rid, float(q.get("thr", 0.5)), q.get("pp", "1") == "1")
                base = re.sub(r"\.nii(\.gz)?$", "", vol.name, flags=re.I)
                fname = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{base}_{rid.replace('/', '_')}_kidneys.nii.gz")
                self._send(200, data, "application/gzip",
                           {"Content-Disposition": f'attachment; filename="{fname}"'})
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._error(404, "Not found")
        except KeyError as e:
            self._error(404, str(e.args[0]) if e.args else "Not found")
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._error(500, str(e))

    def do_POST(self):
        app = self.app
        path = urlparse(self.path).path
        q = self._q()
        try:
            if path == "/api/upload":
                name = Path(q.get("name", "scan.nii.gz")).name
                suffix = _safe_suffix(name)
                tmpdir = Path(tempfile.mkdtemp(dir=app.tmp_root))
                dst = tmpdir / f"image{suffix}"
                self._read_body_to(dst)
                source = dict(image=dst, masks=[], gt_label=None, tmpdir=str(tmpdir))
                self._json(app.start_job("load", lambda job: app.load_volume(job, name, source, q.get("modality", "auto"))))
            elif path == "/api/example":
                ex = app.examples.get(q.get("id", ""))
                if ex is None:
                    return self._error(404, "Unknown example")
                p = ex["_paths"]
                source = dict(image=p["image"], masks=p["masks"], gt_label=p["gt_label"], tmpdir=None)
                name = f"{ex['modality']} {ex['case_id']}"
                self._json(app.start_job("load", lambda job: app.load_volume(job, name, source, ex["modality"],
                                                                             reason="from the dataset")))
            elif path == "/api/reload":
                # same source files, different modality (intensity normalisation)
                vol = app.get_volume(q["vid"])
                source = dict(vol.source)
                self._json(app.start_job("load", lambda job: app.load_volume(job, vol.name, source, q.get("modality", "auto"))))
            elif path == "/api/gt":
                vol = app.get_volume(q["vid"])
                name = Path(q.get("name", "mask.nii.gz")).name
                suffix = _safe_suffix(name)
                tmpdir = Path(vol.source.get("tmpdir") or tempfile.mkdtemp(dir=app.tmp_root))
                vol.source["tmpdir"] = str(tmpdir)
                dst = tmpdir / f"gt_{uuid.uuid4().hex[:6]}{suffix}"
                self._read_body_to(dst)

                append = q.get("append") == "1" and vol.gt is not None

                def attach(job):
                    job["message"] = "Reading ground truth"
                    tmp_name = dst.with_name(name)
                    dst.rename(tmp_name)            # keep the user's file name for display
                    app._attach_gt(vol, [tmp_name], None, append=append)
                    prev = list(vol.source.get("masks") or []) if append else []
                    vol.source["masks"] = prev + [tmp_name]
                    vol.source["gt_label"] = None
                    vol.source["gt_found"] = None
                    return vol.public()
                self._json(app.start_job("gt", attach))
            elif path == "/api/run":
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                run = app.runs.get(rid)
                if run is None:
                    return self._error(404, f"Unknown model {rid}")
                if run.kind in ("click", "box"):
                    what = "clicks: click the kidneys" if run.kind == "click" else "boxes: drag a box around each kidney"
                    return self._error(400, f"{run.name} needs {what} on an axial slice")
                if not run.available:
                    return self._error(400, f"{run.name}: {run.unavailable}")
                self._json(app.start_job("run", lambda job: app.run_model(job, vid, rid)))
            elif path == "/api/clicks":
                # body {"slices": {"<axial z>": [[x, y], ...]}, "reset": false}; x, y = canonical voxel
                # coordinates (floats) of one click per kidney; an empty list clears that slice
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                app._click_run(rid)
                slices, reset = self._prompt_slices()
                self._json(app.start_job("click", lambda job: app.run_clicks(job, vid, rid, slices, reset)))
            elif path == "/api/boxes":
                # body {"slices": {"<axial z>": [[x0, y0, x1, y1], ...]}, "reset": false}; canonical voxel
                # coordinates of one box per kidney; an empty list clears that slice
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                app._prompt_run(rid, ("box",))
                slices, reset = self._prompt_slices()
                self._json(app.start_job("click", lambda job: app.run_boxes(job, vid, rid, slices, reset)))
            elif path == "/api/oracle":
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                app._prompt_run(rid)
                self._json(app.start_job("oracle", lambda job: app.run_oracle(job, vid, rid)))
            else:
                self._error(404, "Not found")
        except KeyError as e:
            self._error(404, str(e.args[0]) if e.args else "Not found")
        except ValueError as e:
            self._error(400, str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._error(500, str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other machines on the network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    ap.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"],
                    help="mixed precision of the students on CUDA (none = exactly like predict_nifti.py)")
    ap.add_argument("--tta", action="store_true", help="horizontal-flip test-time augmentation")
    ap.add_argument("--batch", type=int, default=32, help="slices per forward pass")
    ap.add_argument("--runs-root", default=str(PHASE3 / "runs"))
    ap.add_argument("--point-runs-root", default=str(PHASE3 / "runs_point"),
                    help="click-prompted runs (distill_point_prompt.py, train_point_prompt_*.py)")
    ap.add_argument("--click-raw", action="store_true",
                    help="run click models without their flip TTA / keep-clicked extras (about 3x faster)")
    ap.add_argument("--results-root", default=str(PHASE3 / "results"))
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--no-auto-gt", action="store_true",
                    help="do not look up the ground-truth mask of uploaded scans in --data-root")
    ap.add_argument("--max-volumes", type=int, default=3, help="scans kept in memory")
    ap.add_argument("--max-models", type=int, default=8, help="models kept loaded (a SAM2 checkpoint counts once)")
    ap.add_argument("--max-display-voxels", type=int, default=80_000_000,
                    help="larger scans are shown downsampled in the browser (metrics stay at full resolution)")
    g = ap.add_argument_group("SAM2 teachers")
    g.add_argument("--no-sam2", action="store_true", help="do not list the SAM2 teachers")
    g.add_argument("--sam2-base", default=SAM2_BASE_ID,
                   help="the zero-shot SAM2: a Hugging Face id or a local save_pretrained folder")
    g.add_argument("--sam-amp", default="auto", choices=["auto", "bf16", "fp16", "none"],
                   help="SAM2 precision; auto = bf16 on CUDA, as in the SAM2 tests")
    g.add_argument("--sam-batch", type=int, default=2, help="slices per SAM2 forward pass")
    g.add_argument("--sam-cache", type=int, default=16, help="SAM2 slice embeddings kept for re-prompting a slice")
    args = ap.parse_args()

    app = Server(args)
    Handler.app = app
    if not app.runs:
        print(f"[demo] warning: no runs with config.json + best.pt found under {args.runs_root} "
              f"or {args.point_runs_root}")
    rs = list(app.runs.values())
    n_teach = sum(r.role == "teacher" for r in rs)
    n_free = sum(r.kind == "volume" for r in rs)
    n_click = sum(r.kind == "click" and not r.sam for r in rs)
    print(f"[demo] {n_teach} SAM2 teacher entries (box and point), {n_click} click-prompted + {n_free} prompt-free "
          f"students; {len(app.examples)} example cases; device: {app.device_label()}")
    for h in app.hidden:
        print(f"[demo] not listed, weights not found: {h}")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"[demo] open http://{shown}:{args.port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        shutil.rmtree(app.tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
