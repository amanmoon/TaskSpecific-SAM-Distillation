#!/usr/bin/env python3
"""Live kidney-segmentation demo: load a CT / MRI NIfTI, pick trained models, scroll through
the slices with every model's prediction scrolling in sync.

Run from the project root:

    python demo.py                         # http://127.0.0.1:7860
    python demo.py --host 0.0.0.0          # reachable from other machines on your network
    python demo.py --device cpu --port 8000

Every run directory under phase3_distillation/runs/ that has a config.json + best.pt shows up
as a selectable model (distilled students, scratch baselines, pilot models ...). Held-out test
cases listed in the slice-cache index (data/multimodal_cache_*/index.json) are offered as
one-click examples with their ground truth, so Dice can be shown live. An uploaded scan that is
one of the dataset's images (same file, or a dataset file name such as train_0040_0000.nii.gz or
s0040) gets its ground-truth mask attached automatically (--no-auto-gt switches this off); the
ground truth is then shown as its own panel and every model is scored against it.

Click-prompted models (phase3_distillation/runs_point/: distill_point_prompt.py,
train_point_prompt_gt.py, train_point_prompt_large.py) are listed too. They segment one axial
slice from one click per kidney: click the kidneys on an axial slice and every ticked click model
segments that slice. With a ground truth loaded, "Click every kidney slice" places one oracle
click per kidney on every kidney slice (the protocol of benchmark_click_models.py) and the panels
show the 3D Dice. Click models use their run's own inference settings (flip TTA and
keep-clicked components for train_point_prompt_large.py runs; --click-raw switches them off).

Only the standard library is used for the web server; the model code is the project's own
(multimodal_seg), with exactly the preprocessing of predict_nifti.py / benchmark_multimodal.py
(and of predict_point_prompt.py / benchmark_click_models.py for the click models).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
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
PHASE3 = ROOT / "phase3_distillation"                  # multimodal_seg/, runs/, results/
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

_CLICK = None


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


def grid_to_native(row: float, col: float, h: int, w: int, size: int) -> Tuple[float, float]:
    """Inverse of predict_point_prompt.native_to_grid: S x S model grid -> pixel of the h x w slice."""
    p = max(h, w)
    ph, pw = (p - h) // 2, (p - w) // 2
    s = size / p
    return (row + 0.5) / s - 0.5 - ph, (col + 0.5) / s - 0.5 - pw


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
    kind: str = "volume"        # "volume": segments the whole scan | "click": one axial slice per click set
    max_clicks: int = 0         # click models: positive clicks per slice (one per kidney, more with corrections)
    negative_clicks: bool = False   # click models trained with negative (correction) clicks (v3 --prompt corrective)
    sizes: dict = field(default_factory=dict)   # click models: grid size per modality (v3 runs)

    def grid(self, modality: str) -> int:
        """The model grid for this modality (v3 runs read CT and MRI on different grids)."""
        return int(self.sizes.get(modality, self.img_size))

    def click_setting(self, key: str, modality: str):
        return (self.cfg.get(f"{key}_by_modality") or {}).get(modality, self.cfg.get(key))

    @property
    def norm_key(self):
        return (tuple(self.ct_window), tuple(self.mri_pct))

    def public(self) -> dict:
        return dict(id=self.id, group=self.group, name=self.name, family=self.family, arch=self.arch,
                    img_size=self.img_size, params_m=self.params_m, metrics=self.metrics,
                    trained_on=self.cfg.get("modalities", ["CT", "MRI"]),
                    distilled=bool(self.cfg.get("teacher")),
                    method=self.cfg.get("method") or ("logit_kd" if self.cfg.get("teacher") else None),
                    kind=self.kind, max_clicks=self.max_clicks, negative_clicks=self.negative_clicks,
                    inference=self.cfg.get("inference") if self.kind == "click" else None)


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


def _load_leaderboards(results_root: Path) -> List[dict]:
    """Every results/*/leaderboard.csv row, tagged with the slice cache it was benchmarked on."""
    rows = []
    for lb in sorted(results_root.glob("*/leaderboard.csv")):
        cache = None
        bm = lb.parent / "BENCHMARK.md"
        if bm.exists():
            m = re.search(r"Cache:\s*`([^`]+)`", bm.read_text(errors="ignore"))
            cache = m.group(1) if m else None
        try:
            with lb.open() as f:
                for r in csv.DictReader(f):
                    rows.append(dict(row=r, cache=cache, source=lb.parent.name, mtime=lb.stat().st_mtime))
        except Exception:
            continue
    return rows


def _num(x) -> Optional[float]:
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def discover_runs(runs_root: Path, results_root: Path) -> Dict[str, RunInfo]:
    boards = _load_leaderboards(results_root)
    runs: Dict[str, RunInfo] = {}
    for cfg_path in sorted(runs_root.rglob("config.json")):
        run_dir = cfg_path.parent
        if not (run_dir / "best.pt").exists():
            continue
        cfg = _read_json(cfg_path)
        if not cfg or not all(k in cfg for k in ("arch", "in_ch", "img_size", "model_size")):
            continue
        rid = run_dir.relative_to(runs_root).as_posix()
        name = cfg.get("display_name") or DISPLAY_NAMES.get(cfg["arch"], cfg["arch"])
        mods = cfg.get("modalities", ["CT", "MRI"])
        if sorted(mods) != ["CT", "MRI"]:
            name += f" ({'+'.join(mods)} only)"
        meta = _cache_meta(cfg.get("cache_dir"))
        summary = _read_json(run_dir / "train_summary.json") or {}
        params = summary.get("params")

        metrics = None
        cands = [b for b in boards if b["row"].get("run") == run_dir.name
                 and (b["cache"] is None or b["cache"] == cfg.get("cache_dir"))]
        if cands:
            b = max(cands, key=lambda b: b["mtime"])
            r = b["row"]
            metrics = dict(ct_dice=_num(r.get("CT_dice")), mri_dice=_num(r.get("MRI_dice")),
                           mean_dice=_num(r.get("mean_dice")), ct_hd95=_num(r.get("CT_hd95")),
                           mri_hd95=_num(r.get("MRI_hd95")), source=f"results/{b['source']}")
            if params is None and _num(r.get("params")) is not None:
                params = _num(r.get("params")) * 1e6

        runs[rid] = RunInfo(
            id=rid, path=run_dir, cfg=cfg, group=rid.split("/")[0] if "/" in rid else "runs",
            name=name, family=cfg.get("family") or FAMILY.get(cfg["arch"], ""), arch=cfg["arch"],
            img_size=int(cfg["img_size"]),
            ct_window=tuple(float(v) for v in meta.get("ct_window", DEFAULT_CT_WINDOW)),
            mri_pct=tuple(float(v) for v in meta.get("mri_percentiles", DEFAULT_MRI_PCT)),
            params_m=round(params / 1e6, 2) if params else None, metrics=metrics)
    return runs


def _click_metrics(results_root: Path) -> Dict[str, dict]:
    """Test Dice of the click models from benchmark_click_models.py summary.csv files (centre clicks,
    each run's default inference); the newest file wins."""
    out: Dict[str, dict] = {}
    files = sorted(results_root.rglob("summary.csv"), key=lambda p: p.stat().st_mtime)
    for f in files:
        try:
            with f.open() as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            continue
        rows = [r for r in rows if {"run", "modality", "dice_mean"} <= set(r) and "click" in (r.get("prompt") or "")]
        for r in rows:
            m = out.setdefault(r["run"], dict(source=f"results/{f.parent.relative_to(results_root).as_posix()}, "
                                                     f"centre clicks"))
            mod = (r["modality"] or "").lower()
            if mod in ("ct", "mri"):
                m[f"{mod}_dice"] = _num(r.get("dice_mean"))
                m[f"{mod}_hd95"] = _num(r.get("hd95_mean"))
    for m in out.values():
        if m.get("ct_dice") is not None and m.get("mri_dice") is not None:
            m["mean_dice"] = (m["ct_dice"] + m["mri_dice"]) / 2
    return out


def discover_click_runs(root: Path, results_root: Path) -> Dict[str, RunInfo]:
    """Click-prompted runs (config.json with prompt == "point" + best.pt) under runs_point/."""
    runs: Dict[str, RunInfo] = {}
    if not root.exists():
        return runs
    metrics = _click_metrics(results_root) if results_root.exists() else {}
    for cfg_path in sorted(root.rglob("config.json")):
        run_dir = cfg_path.parent
        if not (run_dir / "best.pt").exists():
            continue
        cfg = _read_json(cfg_path)
        if not cfg or cfg.get("prompt") != "point" or "img_size" not in cfg or "click_sigma" not in cfg:
            continue
        rid = f"{root.name}/{run_dir.relative_to(root).as_posix()}"
        pp = cfg.get("preprocessing") or {}
        summary = _read_json(run_dir / "train_summary.json") or {}
        params = summary.get("params") or cfg.get("params")
        name = cfg.get("display_name") or DISPLAY_NAMES.get(cfg.get("arch"), cfg.get("arch") or run_dir.name)
        runs[rid] = RunInfo(
            id=rid, path=run_dir, cfg=cfg, group=root.name, name=name,
            family=cfg.get("family") or "click-prompted", arch=cfg.get("arch", ""), img_size=int(cfg["img_size"]),
            ct_window=tuple(float(v) for v in pp.get("ct_window", DEFAULT_CT_WINDOW)),
            mri_pct=tuple(float(v) for v in pp.get("mri_percentiles", DEFAULT_MRI_PCT)),
            params_m=round(params / 1e6, 2) if params else None, metrics=metrics.get(run_dir.name),
            kind="click", max_clicks=MAX_CORRECTION_CLICKS if cfg.get("negative_clicks") else max(1, int(cfg.get("max_clicks", 1))),
            negative_clicks=bool(cfg.get("negative_clicks")),
            sizes={m: int(v) for m, v in (cfg.get("img_size_by_modality") or {}).items()})
    return runs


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
    kind: str = "volume"        # "click": only the clicked axial slices are segmented
    clicks: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)  # axial z -> [(x, y)] canonical
    oracle: bool = False        # clicks placed from the ground truth on every kidney slice
    version: int = 0            # bumped whenever the clicked slices change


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
    gt_name: Optional[str] = None
    results: Dict[str, Result] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    gt_grid: Dict[int, np.ndarray] = field(default_factory=dict)   # size -> (Z, S, S) bool axial GT (oracle clicks)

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
        self.runs = discover_runs(Path(args.runs_root), Path(args.results_root))
        self.runs.update(discover_click_runs(Path(args.point_runs_root), Path(args.results_root)))
        self.examples = discover_examples(self.runs, Path(args.data_root))
        self.gt_finder = None if args.no_auto_gt else GroundTruthFinder(Path(args.data_root))
        self.volumes: "OrderedDict[str, Volume]" = OrderedDict()
        self.models: "OrderedDict[str, tuple]" = OrderedDict()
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
                    max_display_voxels=self.args.max_display_voxels, click_raw=bool(self.args.click_raw))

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
        per modality (v3) get the grid of this scan's modality."""
        plan: Dict[tuple, List[Tuple[int, bool]]] = {}
        for r in self.runs.values():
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
            gt |= (m == lab) if lab is not None else (m > 0)
        vol.gt = gt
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

    def get_model(self, run: RunInfo):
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
        while len(self.models) > self.args.max_models:
            self.models.popitem(last=False)
        return model, cfg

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

    # -- click-prompted models ----------------------------------------------------

    def _click_run(self, rid: str) -> RunInfo:
        run = self.runs.get(rid)
        if run is None:
            raise KeyError(f"Unknown model {rid}")
        if run.kind != "click":
            raise ValueError(f"{run.name} is not a click-prompted model")
        return run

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
        """The click model's result on this scan (created empty on first use); call with vol.lock held."""
        res = vol.results.get(rid)
        if res is None or res.kind != "click":
            res = Result(run_id=rid, prob=np.zeros(vol.shape, np.uint8), seconds=0.0, slices=0, kind="click")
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
        vol = self.get_volume(vid)
        run = self._click_run(rid)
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
        """One click per kidney at its centre on every axial ground-truth kidney slice (the oracle user of
        benchmark_click_models.py, centre clicks), then segment all those slices."""
        vol = self.get_volume(vid)
        run = self._click_run(rid)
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
            res.seconds, res.slices = seconds, len(items)
            res.version += 1
            res.mask_cache.clear()
            clicks_out = {str(z): [[round(x, 2), round(y, 2)] for x, y in pts] for z, pts in res.clicks.items()}
        return dict(self.result_public(vol, res), clicks=clicks_out)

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

    def result_public(self, vol: Volume, res: Result) -> dict:
        run = self.runs.get(res.run_id)
        out = dict(vid=vol.vid, run_id=res.run_id, seconds=round(res.seconds, 3), slices=res.slices,
                   ms_per_slice=round(1000 * res.seconds / max(res.slices, 1), 2),
                   params_m=run.params_m if run else None, kind=res.kind)
        if res.kind == "click":
            out.update(click_slices=len(res.clicks), clicks=sum(len(v) for v in res.clicks.values()),
                       oracle=res.oracle)
        return out

    def mask_and_stats(self, vol: Volume, rid: str, thr: float, pp: bool):
        res = vol.results.get(rid)
        if res is None:
            raise KeyError("Run this model on the scan first.")
        cut = threshold_cut(thr)
        with vol.lock:
            key = (cut, bool(pp), vol.gt is not None, res.version)
            if key in res.mask_cache:
                return res.mask_cache[key]
            mask = res.prob >= cut
            clicks = {z: list(v) for z, v in res.clicks.items()}
            oracle = res.oracle
        click = res.kind == "click"
        if click:
            # click models: post-processing = keep the clicked blobs of each clicked slice (3D largest
            # components would drop clicked slices that are not connected to the others)
            if pp and clicks:
                mask = self._keep_clicked(vol, SimpleNamespace(run_id=res.run_id, clicks=clicks), mask)
        elif pp:
            mask = keep_largest_components(mask)
        vox = int(mask.sum())
        stats = dict(threshold=cut / 255, postprocess=bool(pp), voxels=vox,
                     volume_ml=round(vox * float(np.prod(vol.spacing)) / 1000, 2))
        zs = sorted(clicks)
        if click:
            stats.update(kind="click", click_slices=len(zs), clicks=sum(len(v) for v in clicks.values()),
                         oracle=oracle, scope="volume" if oracle else "clicked slices")
        if vol.gt is not None and (not click or oracle):
            stats.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in overlap_metrics(mask, vol.gt).items()})
            sd = surface_distances(mask, vol.gt, vol.spacing)
            stats.update({k: (None if math.isnan(v) else round(v, 2)) for k, v in sd.items()})
        elif vol.gt is not None and zs:
            # hand-placed clicks segment a few slices: score those slices only (2D, so no surface distances)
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
                # a few axial slices of a click model's result in display layout: for every z in zs the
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
                if rid not in app.runs:
                    return self._error(404, f"Unknown model {rid}")
                if app.runs[rid].kind == "click":
                    return self._error(400, f"{app.runs[rid].name} needs clicks: click the kidneys on an axial slice")
                self._json(app.start_job("run", lambda job: app.run_model(job, vid, rid)))
            elif path == "/api/clicks":
                # body {"slices": {"<axial z>": [[x, y], ...]}, "reset": false}; x, y = canonical voxel
                # coordinates (floats) of one click per kidney; an empty list clears that slice
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                app._click_run(rid)
                body = self._read_json_body()
                raw = body.get("slices") or {}
                if not isinstance(raw, dict):
                    raise ValueError("'slices' must map slice index -> list of [x, y] clicks")
                slices = {int(z): list(v or []) for z, v in raw.items()}
                reset = bool(body.get("reset"))
                self._json(app.start_job("click", lambda job: app.run_clicks(job, vid, rid, slices, reset)))
            elif path == "/api/oracle":
                vid, rid = q["vid"], q["rid"]
                app.get_volume(vid)
                app._click_run(rid)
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
                    help="mixed precision on CUDA (none = exactly like predict_nifti.py)")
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
    ap.add_argument("--max-models", type=int, default=8, help="models kept loaded")
    ap.add_argument("--max-display-voxels", type=int, default=80_000_000,
                    help="larger scans are shown downsampled in the browser (metrics stay at full resolution)")
    args = ap.parse_args()

    app = Server(args)
    Handler.app = app
    if not app.runs:
        print(f"[demo] warning: no runs with config.json + best.pt found under {args.runs_root} "
              f"or {args.point_runs_root}")
    n_click = sum(r.kind == "click" for r in app.runs.values())
    print(f"[demo] {len(app.runs) - n_click} prompt-free + {n_click} click-prompted models, "
          f"{len(app.examples)} example cases, device: {app.device_label()}")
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
