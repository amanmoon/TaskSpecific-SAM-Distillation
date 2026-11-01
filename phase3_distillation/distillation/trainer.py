"""Shared training loop for the distillation-method scripts (distill_*.py).

Every method script defines a `Method` subclass (its loss, extra CLI flags, optional extra modules
and optional dynamic sampling) and calls `run(MethodClass)`. Everything else is shared and identical
to train_distilled_unet.py: same cache, teacher stores, modality-balanced sampling, joint
augmentation, LR schedule, validation and checkpoint format. So benchmark_multimodal.py and
predict_nifti.py work on every run unchanged, and runs differ only in the method / architecture.

Additions over train_distilled_unet.py (all optional):
  * any architecture from multimodal_seg.models, including the new students
    (resenc_unet, convnext_unet, unet_mhsa, mobile_unet)
  * --deep-supervision: auxiliary heads at 1/2, 1/4, 1/8 resolution (nnU-Net style weights)
  * --ema: exponential moving average of the weights, used for validation and best.pt
  * per-method dynamic sampling (hard-example mining)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from multimodal_seg.data import load_cache_meta, load_index, seed_worker, select
from multimodal_seg.inference import autocast_ctx
from multimodal_seg.models import DISPLAY_NAMES, FAMILY, MODEL_2D, build_model, count_params
from multimodal_seg.models.students import STUDENT_FEATURE_LAYERS, STUDENT_MODELS

from .kd import FEATURE_LAYERS, FeatureAdapter, FeatureTap, KDSliceDataset, augment_kd
from .targets import TeacherStore
from .teacher import FILL_LOGIT

ALL_FEATURE_LAYERS = {**FEATURE_LAYERS, **STUDENT_FEATURE_LAYERS}
DS_ARCHS = set(STUDENT_MODELS)  # architectures with multi-resolution deep-supervision heads


# ---------------------------------------------------------------------------
# helpers shared by the methods
# ---------------------------------------------------------------------------


def down_mask(y: torch.Tensor, size) -> torch.Tensor:
    """Binary mask -> lower resolution (area average, threshold 0.5)."""
    return (F.adaptive_avg_pool2d(y, size) >= 0.5).float()


def down_logit(t: torch.Tensor, size, clip: float = -FILL_LOGIT) -> torch.Tensor:
    """Teacher logits -> lower resolution by averaging probabilities (not logits)."""
    p = F.adaptive_avg_pool2d(torch.sigmoid(t), size).clamp(1e-6, 1 - 1e-6)
    return torch.logit(p).clamp(-clip, clip)


def ds_weights(n: int) -> List[float]:
    w = [0.5 ** i for i in range(n)]
    s = sum(w)
    return [v / s for v in w]


def soft_dice_loss(p: torch.Tensor, q: torch.Tensor, w: Optional[torch.Tensor] = None, smooth: float = 1.0):
    """Batch soft Dice between two probability maps; w (B,) masks samples, or (B,1,H,W) weights pixels."""
    if w is None:
        w = torch.ones_like(p)
    elif w.dim() == 1:
        w = w.view(-1, 1, 1, 1).expand_as(p)
    inter = (w * p * q).sum()
    return 1 - (2 * inter + smooth) / ((w * (p + q)).sum() + smooth)


def bin_kl_map(s_logit: torch.Tensor, t_logit: torch.Tensor, T: float) -> torch.Tensor:
    """Per-pixel T^2 * KL(Bern(sigmoid(t/T)) || Bern(sigmoid(s/T))), shape like the inputs."""
    q = torch.sigmoid(t_logit / T)
    bce = F.binary_cross_entropy_with_logits(s_logit / T, q, reduction="none")
    qc = q.clamp(1e-6, 1 - 1e-6)
    ent = -(qc * qc.log() + (1 - qc) * (1 - qc).log())
    return (bce - ent) * (T * T)


def masked_mean(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean of per-sample values v (B,) over samples with weight w (B,)."""
    ws = w.sum()
    return (v * w).sum() / ws if ws > 0 else v.sum() * 0.0


class GTLoss(nn.Module):
    """BCE + batch soft Dice vs ground truth, with nnU-Net-style deep supervision."""

    def forward(self, outs: List[torch.Tensor], y: torch.Tensor):
        total = 0.0
        for wgt, o in zip(ds_weights(len(outs)), outs):
            yy = y if o.shape[-2:] == y.shape[-2:] else down_mask(y, o.shape[-2:])
            total = total + wgt * (F.binary_cross_entropy_with_logits(o, yy) + soft_dice_loss(torch.sigmoid(o), yy))
        return total


class _Indexed(Dataset):
    """Adds the item index to every sample (needed for per-slice statistics)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return (*self.ds[i], i)


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        msd = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


# ---------------------------------------------------------------------------
# Method interface
# ---------------------------------------------------------------------------


class Method:
    """Base class: plain GT + pixel logit KD (the method of train_distilled_unet.py)."""

    name = "logit_kd"            # used for run names
    display = "logit KD"         # shown in the benchmark table
    needs_features = False       # teacher feature store required
    uses_features = False        # teacher feature store used if given
    needs_feature_tap = False    # hook on the student's stride-16 bottleneck
    force_deep_supervision = False
    dynamic_sampling = False     # re-weight the sampler at every validation

    @staticmethod
    def add_args(ap: argparse.ArgumentParser):
        pass

    def __init__(self, args, ctx: dict):
        self.args, self.ctx = args, ctx

    def extra_modules(self) -> Dict[str, nn.Module]:
        """Training-only modules (adapters ...) optimised together with the student."""
        return {}

    def config(self) -> dict:
        return {}

    # ---- loss ----------------------------------------------------------------------------
    def kd_terms(self, main, outs, batch) -> (torch.Tensor, Dict[str, float]):
        """Distillation part of the loss. Default: T^2 KL + soft Dice vs teacher on the main output."""
        a = self.args
        t, wk = batch["t"], batch["wk"]
        kl = masked_mean(bin_kl_map(main, t, a.temperature).mean(dim=(1, 2, 3)), wk)
        kdd = soft_dice_loss(torch.sigmoid(main), torch.sigmoid(t), wk)
        return kl + a.kd_dice_weight * kdd, {"kl": kl, "kd_dice": kdd}

    def loss(self, outs: List[torch.Tensor], batch: dict, ramp: float):
        a = self.args
        main = outs[0]
        l_gt = self.ctx["gt_crit"](outs, batch["y"])
        l_kd, logs = self.kd_terms(main, outs, batch)
        loss = a.gt_weight * l_gt + ramp * a.kd_weight * l_kd
        logs = dict(gt=l_gt, kd=l_kd, **logs)
        return loss, logs

    # ---- dynamic sampling hooks --------------------------------------------------------------
    def observe(self, idx: torch.Tensor, per_sample_loss: torch.Tensor):
        pass

    def sampling_weights(self, base_w: torch.Tensor) -> torch.Tensor:
        return base_w

    def state_dict(self) -> dict:
        return {k: m.state_dict() for k, m in self.extra_modules().items()}

    def load_state_dict(self, st: dict):
        for k, m in self.extra_modules().items():
            if k in (st or {}):
                m.load_state_dict(st[k])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def common_args(method_cls, description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--teacher-masks", required=True, help="store from export_teacher_masks.py")
    ap.add_argument("--teacher-features", default=None, help="store from export_teacher_features.py")
    ap.add_argument("--out-dir", required=True)
    g = ap.add_argument_group("student")
    g.add_argument("--arch", default="unet", choices=MODEL_2D)
    g.add_argument("--model-size", default="base", choices=["small", "base"])
    g.add_argument("--base-width", type=int, default=None, help="override the base width (U-Net family / students)")
    g.add_argument("--deep-supervision", action="store_true",
                   help="aux heads at 1/2, 1/4, 1/8 (new students and unetpp only)")
    g.add_argument("--context", type=int, default=1, help="2.5D input: neighbours on each side (in_ch = 2k+1)")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("distillation (shared)")
    g.add_argument("--gt-weight", type=float, default=0.5)
    g.add_argument("--kd-weight", type=float, default=0.5)
    g.add_argument("--temperature", type=float, default=2.0)
    g.add_argument("--kd-dice-weight", type=float, default=1.0)
    g.add_argument("--min-teacher-dice", type=float, default=0.5)
    g.add_argument("--kd-warmup-frac", type=float, default=0.0)
    g = ap.add_argument_group(f"method: {method_cls.name}")
    method_cls.add_args(g)
    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=None, help="default 1e-3 (CNN) / 5e-4 (attention models)")
    g.add_argument("--weight-decay", type=float, default=None, help="default 1e-4 (CNN) / 5e-2 (attention models)")
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (e.g. 0.999); 0 = off")
    g.add_argument("--pos-frac", type=float, default=0.67)
    g.add_argument("--no-modality-balance", action="store_true")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--aug-invert-p", type=float, default=0.0)
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--val-margin", type=int, default=10)
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--threads", type=int, default=None)
    g.add_argument("--device", default="auto")
    g.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume", action="store_true")
    return ap


ATTENTION_ARCHS = {"transunet", "segformer", "unet_mhsa", "convnext_unet"}


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------


def run(method_cls, description: str = ""):
    from train_multimodal import lr_lambda, validate  # noqa: E402  (same schedule + validation)

    args = common_args(method_cls, description or method_cls.__doc__ or "").parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    lr = args.lr or (5e-4 if args.arch in ATTENTION_ARCHS else 1e-3)
    wd = args.weight_decay if args.weight_decay is not None else (5e-2 if args.arch in ATTENTION_ARCHS else 1e-4)

    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    cases = load_index(cache_dir)
    train_cases = select(cases, "train", args.modalities)
    val_cases = select(cases, "val", None)
    in_ch = 2 * args.context + 1

    mstore = TeacherStore(args.teacher_masks)
    mmeta = mstore.meta()
    if mmeta.get("kind") != "masks" or int(mmeta["size"]) != img_size:
        raise SystemExit(f"{args.teacher_masks}: not a {img_size}px teacher-mask store (run export_teacher_masks.py)")
    if method_cls.needs_features and not args.teacher_features:
        raise SystemExit(f"{method_cls.name} needs --teacher-features (run export_teacher_features.py first)")
    use_feat = bool(args.teacher_features) and (method_cls.needs_features or method_cls.uses_features)
    fstore = fmeta = None
    if use_feat:
        fstore = TeacherStore(args.teacher_features)
        fmeta = fstore.meta()
        if fmeta.get("kind") != "features" or int(fmeta["size"]) != img_size:
            raise SystemExit(f"{args.teacher_features}: not a feature store for {img_size} px")

    # ---- student -------------------------------------------------------------------------
    ds_on = args.deep_supervision or method_cls.force_deep_supervision
    model_kwargs = {}
    if args.base_width:
        model_kwargs["base"] = args.base_width
    if ds_on:
        if args.arch in DS_ARCHS or args.arch == "unetpp":
            model_kwargs["deep_supervision"] = True
        else:
            print(f"note: {args.arch} has no deep-supervision heads; multi-scale terms use the main output only")
    model = build_model(args.arch, in_ch=in_ch, img_size=img_size, size=args.model_size, **model_kwargs).to(device)
    n_params = count_params(model)

    tap = None
    if use_feat or method_cls.needs_feature_tap:
        layer = ALL_FEATURE_LAYERS.get(args.arch)
        if layer is None:
            raise SystemExit(f"no stride-16 feature layer known for {args.arch}")
        tap = FeatureTap(model, layer)
        with torch.no_grad():
            model.eval()
            model(torch.zeros(1, in_ch, img_size, img_size, device=device))
            model.train()
        print(f"feature tap: {layer} -> {tuple(tap.out.shape[1:])}")

    ctx = dict(model=model, tap=tap, device=device, amp=amp, img_size=img_size, in_ch=in_ch,
               fmeta=fmeta, use_feat=use_feat, gt_crit=GTLoss(), n_iters=args.iters)
    method = method_cls(args, ctx)
    extra = method.extra_modules()
    for m in extra.values():
        m.to(device)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    disp = method.display + (" + features" if use_feat and not method_cls.needs_features else "")
    cfg = dict(vars(args), arch=args.arch, in_ch=in_ch, img_size=img_size, model_size=args.model_size,
               model_kwargs=model_kwargs, device=str(device), amp=amp, lr=lr, weight_decay=wd,
               method=method_cls.name, method_config=method.config(),
               display_name=f"{DISPLAY_NAMES.get(args.arch, args.arch)} (SAM2-distilled, {disp})",
               family=f"{FAMILY.get(args.arch, 'CNN')}, distilled from SAM2",
               teacher=mmeta.get("teacher"), teacher_params_M=mmeta.get("teacher_params_M"),
               teacher_norm=mmeta.get("norm"),
               distillation=dict(method=method_cls.name, gt_weight=args.gt_weight, kd_weight=args.kd_weight,
                                 temperature=args.temperature, kd_dice_weight=args.kd_dice_weight,
                                 min_teacher_dice=args.min_teacher_dice, **method.config()),
               n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
               n_val_cases=len(val_cases))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"method {method_cls.name} | student {args.arch} ({args.model_size}, kwargs {model_kwargs}): "
          f"{n_params / 1e6:.2f}M params | teacher {mmeta.get('teacher_params_M')}M | device {device} | amp {amp}")

    params = list(model.parameters()) + [p for m in extra.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.iters, warm))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    ema = EMA(model, args.ema) if args.ema > 0 else None

    start_step, best, best_step, t_prev = 0, -1.0, 0, 0.0
    hist_path, last_path = out / "history.csv", out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        method.load_state_dict(st.get("method"))
        if ema is not None and st.get("ema") is not None:
            ema.model.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_step, best, best_step = int(st["step"]), float(st["best"]), int(st["best_step"])
        t_prev = float(st.get("train_seconds", 0.0))
        print(f"Resumed from step {start_step} (best {best:.4f} @ {best_step})")

    ds = KDSliceDataset(train_cases, args.context, mstore, fstore, args.min_teacher_dice)
    good, tot = ds.kd_coverage()
    print(f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney); teacher targets usable on {good}/{tot} "
          f"kidney slices ({100 * good / max(tot, 1):.1f}%)")
    if good == 0 and args.kd_weight > 0:
        raise SystemExit("No usable teacher targets - check --teacher-masks.")
    ctx["dataset"] = ds
    base_w = ds.sampling_weights(args.pos_frac, not args.no_modality_balance)
    ids = _Indexed(ds)

    def make_loader(n_steps: int, seed: int):
        w = method.sampling_weights(base_w) if method.dynamic_sampling else base_w
        sampler = WeightedRandomSampler(w, max(n_steps * args.batch_size, 1), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
        return DataLoader(ids, args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True,
                          worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                          persistent_workers=False)

    log_keys: List[str] = []
    acc: Dict[str, float] = {}
    n_acc = 0
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    hist_header_written = hist_path.exists() and start_step > 0

    while step < args.iters:
        seg = args.val_every - (step % args.val_every) if method.dynamic_sampling else args.iters - step
        seg = min(seg, args.iters - step)
        ctx["step"] = step
        for x, y, t, wk, f, wf, mod, idx in make_loader(seg, args.seed + step):
            ts = time.time()
            x, y, t = (v.to(device, non_blocking=True) for v in (x, y, t))
            wk, f, wf, mod = wk.to(device).float(), f.to(device, non_blocking=True), wf.to(device).float(), mod.to(device)
            if not args.no_aug:
                x, y, t, f = augment_kd(x, y, t, f if use_feat else None, p_invert=args.aug_invert_p)
            ramp = min(1.0, (step + 1) / max(args.kd_warmup_frac * args.iters, 1)) if args.kd_warmup_frac > 0 else 1.0
            with autocast_ctx(device, amp):
                raw = model(x)
            outs = [o.float() for o in raw] if isinstance(raw, (list, tuple)) else [raw.float()]
            if len(outs) > 1 and all(o.shape == outs[0].shape for o in outs):  # UNet++ DS: same resolution
                outs = [torch.stack(outs).mean(0)] + outs
            batch = dict(x=x, y=y, t=t, wk=wk, f=f, wf=wf, mod=mod, idx=idx, step=step)
            loss, logs = method.loss(outs, batch, ramp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model, step)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train += time.time() - ts
            step += 1
            logs = dict(loss=loss, **logs, kd_frac=wk.mean())
            for k, v in logs.items():
                if k not in log_keys:
                    log_keys.append(k)
                acc[k] = acc.get(k, 0.0) + (float(v.detach()) if torch.is_tensor(v) else float(v))
            n_acc += 1

            if step % 50 == 0:
                n = max(n_acc, 1)
                print(f"step {step}/{args.iters} " + " | ".join(f"{k} {acc[k] / n:.4f}" for k in log_keys) +
                      f" | lr {sched.get_last_lr()[0]:.2e} {t_train / max(step - start_step, 1):.2f}s/it", flush=True)
            if step % args.val_every == 0 or step == args.iters:
                eval_model = ema.model if ema is not None else model
                v = validate(eval_model, cfg, val_cases, device, amp, args.val_margin, args.modalities)
                n = max(n_acc, 1)
                elapsed = (time.time() - t0) / 60
                if not hist_header_written:
                    with hist_path.open("w", newline="") as fh:
                        csv.writer(fh).writerow(["step"] + log_keys + ["lr", "val_ct_dice", "val_mri_dice",
                                                                       "val_score", "elapsed_min"])
                    hist_header_written = True
                with hist_path.open("a", newline="") as fh:
                    csv.writer(fh).writerow([step] + [round(acc.get(k, 0.0) / n, 5) for k in log_keys] +
                                            [sched.get_last_lr()[0], round(v.get("CT", float("nan")), 5),
                                             round(v.get("MRI", float("nan")), 5), round(v["score"], 5),
                                             round(elapsed, 2)])
                print(f"  [val] step {step}: CT {v.get('CT', float('nan')):.4f} | MRI {v.get('MRI', float('nan')):.4f} "
                      f"| score {v['score']:.4f} | {elapsed:.1f} min", flush=True)
                acc, n_acc = {}, 0
                if v["score"] > best:
                    best, best_step = v["score"], step
                    torch.save({"model": eval_model.state_dict(), "step": step, "val": v}, out / "best.pt")
                    print(f"  new best {best:.4f}", flush=True)
                torch.save({"model": model.state_dict(), "method": method.state_dict(),
                            "ema": ema.model.state_dict() if ema is not None else None,
                            "step": step, "val": v, "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "scaler": scaler.state_dict(), "best": best, "best_step": best_step,
                            "train_seconds": t_train}, last_path)
                model.train()
            if step >= args.iters:
                break

    if tap is not None:
        tap.remove()
    summary = dict(arch=args.arch, method=method_cls.name, params=n_params,
                   teacher_params_M=mmeta.get("teacher_params_M"),
                   compression=round(float(mmeta.get("teacher_params_M") or 0) * 1e6 / n_params, 1),
                   best_val_score=best, best_step=best_step, iters=args.iters, train_minutes=round(t_train / 60, 2),
                   wall_minutes=round((time.time() - t0) / 60, 2), sec_per_iter=round(t_train / max(step, 1), 4),
                   modalities=args.modalities, distillation=cfg["distillation"])
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
