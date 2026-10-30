"""On-disk store for teacher outputs, aligned slice-for-slice with a multimodal cache.

Layout of a store directory
---------------------------
    <store>/meta.json            kind ("masks" | "features"), cache_dir, size, teacher checkpoint,
                                 normalisation, prompt settings, ...
    <store>/<MOD>/<case>.npy     float16 array for cache slices z0 .. z0 + n - 1
                                   masks    : (n, S, S)      teacher logits, clipped to +/-20
                                   features : (n, C, G, G)   pooled SAM2 image embeddings
    <store>/<MOD>/<case>.json    {"z0": .., "n": .., per-slice stats, case stats}
    <store>/summary.json         aggregate written at the end of every export run

A case's .json is written after its .npy (atomic rename), so a .json means "done"; exports can
be interrupted, resumed and sharded across GPUs safely.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from multimodal_seg.data import CachedCase

STORE_VERSION = 1


class TeacherStore:
    def __init__(self, root, kind: Optional[str] = None):
        self.root = Path(root)
        self.kind = kind
        if kind is None and (self.root / "meta.json").exists():
            self.kind = self.meta().get("kind")

    # ----- metadata -----------------------------------------------------------------------

    def meta(self) -> dict:
        p = self.root / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def init(self, meta: dict, overwrite: bool = False, check_keys=()) -> dict:
        """Create the store or verify that an existing one was made with compatible settings."""
        self.root.mkdir(parents=True, exist_ok=True)
        meta = dict(meta, kind=self.kind, version=STORE_VERSION)
        old = self.meta()
        if old and not overwrite:
            bad = {k: (old.get(k), meta.get(k)) for k in check_keys if old.get(k) != meta.get(k)}
            if bad:
                raise SystemExit(
                    f"{self.root} was created with different settings {bad}.\n"
                    "Use a new --out directory, or --overwrite to recompute everything.")
            meta = dict(old, **{k: v for k, v in meta.items() if k not in old})
        meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
        (self.root / "meta.json").write_text(json.dumps(meta, indent=1))
        return meta

    # ----- per case -----------------------------------------------------------------------

    def paths(self, modality: str, case_id: str) -> Tuple[Path, Path]:
        d = self.root / modality
        return d / f"{case_id}.npy", d / f"{case_id}.json"

    def done(self, cc: CachedCase) -> bool:
        a, j = self.paths(cc.modality, cc.case_id)
        return a.exists() and j.exists()

    def save(self, cc: CachedCase, array: np.ndarray, info: dict) -> None:
        a, j = self.paths(cc.modality, cc.case_id)
        a.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.with_name(a.stem + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(array))
        os.replace(tmp, a)
        info = dict(info, modality=cc.modality, case_id=cc.case_id, split=cc.split,
                    shape=list(array.shape), dtype=str(array.dtype))
        tmpj = j.with_name(j.stem + ".tmp.json")
        tmpj.write_text(json.dumps(info))
        os.replace(tmpj, j)

    def info(self, modality: str, case_id: str) -> Optional[dict]:
        _, j = self.paths(modality, case_id)
        return json.loads(j.read_text()) if j.exists() else None

    def index(self) -> Dict[Tuple[str, str], dict]:
        """(modality, case_id) -> case info incl. absolute 'path' to the array."""
        out = {}
        for mod_dir in sorted(p for p in self.root.iterdir() if p.is_dir()) if self.root.exists() else []:
            for j in sorted(mod_dir.glob("*.json")):
                if j.name.endswith(".tmp.json"):
                    continue
                info = json.loads(j.read_text())
                a = j.with_suffix(".npy")
                if a.exists():
                    info["path"] = str(a)
                    out[(info["modality"], info["case_id"])] = info
        return out

    def open(self, info: dict) -> np.ndarray:
        return np.load(info["path"], mmap_mode="r")

    def write_summary(self) -> dict:
        idx = self.index()
        summ = {"kind": self.kind, "n_cases": len(idx), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "per_modality": {}}
        for mod in sorted({m for m, _ in idx}):
            infos = [v for (m, _), v in idx.items() if m == mod]
            row = {"cases": len(infos), "slices": int(sum(v["n"] for v in infos))}
            if self.kind == "masks":
                d = [v["case_dice"] for v in infos if v.get("case_dice") is not None]
                if d:
                    row.update(case_dice_mean=round(float(np.mean(d)), 4),
                               case_dice_median=round(float(np.median(d)), 4),
                               case_dice_min=round(float(np.min(d)), 4))
                row["prompted_slices"] = int(sum(v.get("n_prompted", 0) for v in infos))
            row["gigabytes"] = round(sum(Path(v["path"]).stat().st_size for v in infos) / 1e9, 3)
            summ["per_modality"][mod] = row
        (self.root / "summary.json").write_text(json.dumps(summ, indent=1))
        return summ
