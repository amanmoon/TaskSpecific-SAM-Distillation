"""Volume inference helpers shared by training-time validation and the benchmark."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import CachedCase, from_slices, load_native_gt, unsquare_resize
from .models import build_model


def autocast_ctx(device, amp: str):
    if device.type == "cuda" and amp in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def predict_volume_2d(model, vol: np.ndarray, context: int, device, batch: int = 32, amp: str = "none",
                      z_range=None, tta: bool = False) -> np.ndarray:
    """vol: (D, S, S) uint8 -> sigmoid probabilities (D, S, S) float32. Slices outside
    z_range (inclusive) are left at 0 (used for fast validation)."""
    model.eval()
    d = vol.shape[0]
    z0, z1 = (0, d - 1) if z_range is None else (max(z_range[0], 0), min(z_range[1], d - 1))
    prob = np.zeros(vol.shape, dtype=np.float32)
    t = torch.from_numpy(np.asarray(vol, dtype=np.float32) / 255.0)
    for s in range(z0, z1 + 1, batch):
        zs = list(range(s, min(s + batch, z1 + 1)))
        idx = torch.tensor([[min(max(z + o, 0), d - 1) for o in range(-context, context + 1)] for z in zs])
        x = t[idx].to(device)  # [B, C, S, S]
        with autocast_ctx(device, amp):
            logit = model(x).float()
            if tta:
                logit = (logit + model(x.flip(-1)).float().flip(-1)) / 2
        prob[zs[0]:zs[-1] + 1] = torch.sigmoid(logit)[:, 0].cpu().numpy()
    return prob


@torch.no_grad()
def predict_volume_3d(model, vol: np.ndarray, patch_depth: int, device, overlap: float = 0.5,
                      amp: str = "none") -> np.ndarray:
    """Sliding window along D (full in-plane). vol (D, S, S) uint8 -> probs float32."""
    model.eval()
    d = vol.shape[0]
    pd = patch_depth
    pad = max(pd - d, 0)
    t = torch.from_numpy(np.asarray(vol, dtype=np.float32) / 255.0)
    if pad:
        t = F.pad(t, (0, 0, 0, 0, 0, pad))
    D = t.shape[0]
    step = max(1, int(pd * (1 - overlap)))
    starts = list(range(0, D - pd + 1, step))
    if starts[-1] != D - pd:
        starts.append(D - pd)
    acc = torch.zeros((D,) + t.shape[1:])
    cnt = torch.zeros((D, 1, 1))
    w = torch.ones(pd)  # uniform weighting
    for s in starts:
        x = t[s:s + pd][None, None].to(device)
        with autocast_ctx(device, amp):
            p = torch.sigmoid(model(x).float())[0, 0].cpu()
        acc[s:s + pd] += p * w[:, None, None]
        cnt[s:s + pd] += w[:, None, None]
    return (acc / cnt)[:d].numpy()


def load_run(run_dir: Path, device, which: str = "best"):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model = build_model(cfg["arch"], in_ch=cfg["in_ch"], img_size=cfg["img_size"], size=cfg["model_size"],
                        **cfg.get("model_kwargs", {}))
    state = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, cfg, state


def predict_case(model, cfg, vol, device, amp="none", tta=False):
    if cfg["arch"] == "unet3d":
        return predict_volume_3d(model, vol, cfg["patch_depth"], device, amp=amp)
    return predict_volume_2d(model, vol, cfg["context"], device, amp=amp, tta=tta)


def to_native(prob: np.ndarray, case: CachedCase, threshold: float = 0.5) -> np.ndarray:
    """Cache-space probabilities (D, S, S) -> boolean mask in canonical native voxel space."""
    h, w = case.slice_hw
    native = unsquare_resize(prob, h, w) >= threshold
    return from_slices(native, case.axis)


__all__ = ["predict_volume_2d", "predict_volume_3d", "load_run", "predict_case", "to_native", "load_native_gt"]
