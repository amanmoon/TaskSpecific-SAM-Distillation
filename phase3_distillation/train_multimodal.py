#!/usr/bin/env python3
"""Train ONE multi-modal kidney segmentation model on CT + MRI together.

A single network sees CT and MRI slices in the same mini-batches (modality-balanced
sampling, no modality flag), and predicts both kidneys at once (binary kidney mask,
no prompts). Run once per architecture; the benchmark script then compares them.

Examples
--------
    # GPU, full scale
    python train_multimodal.py --cache-dir ../data/multimodal_cache_256 --arch unet --model-size base \
        --iters 40000 --batch-size 32 --out-dir runs/multimodal_256/unet

    # CPU pilot (what produced results/multimodal_pilot)
    python train_multimodal.py --cache-dir ../data/multimodal_cache_128 --arch unet --model-size small \
        --iters 1200 --batch-size 16 --out-dir runs/multimodal_128/unet

    # single-modality baseline for comparison
    python train_multimodal.py ... --modalities CT --out-dir runs/.../unet_ct_only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from multimodal_seg.augment import augment_batch
from multimodal_seg.data import (
    PatchDataset3D,
    SliceDataset,
    load_cache_meta,
    load_index,
    seed_worker,
    select,
)
from multimodal_seg.inference import autocast_ctx, predict_volume_2d, predict_volume_3d
from multimodal_seg.losses import DiceBCELoss
from multimodal_seg.metrics import overlap_metrics
from multimodal_seg.models import ARCHITECTURES, build_model, count_params

TRANSFORMERS = {"transunet", "segformer"}


def get_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--arch", required=True, choices=ARCHITECTURES)
    ap.add_argument("--model-size", default="base", choices=["small", "base"])
    ap.add_argument(
        "--modalities",
        nargs="+",
        default=["CT", "MRI"],
        choices=["CT", "MRI"],
        help="training modalities (default both = multi-modal model)",
    )
    ap.add_argument(
        "--context",
        type=int,
        default=1,
        help="2.5D: neighbouring slices on each side (in_ch = 2k+1)",
    )
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument(
        "--lr",
        type=float,
        default=None,
        help="default 1e-3 (CNN) / 5e-4 (transformers)",
    )
    ap.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="default 1e-4 (CNN) / 1e-2 (transformers)",
    )
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument(
        "--pos-frac",
        type=float,
        default=0.67,
        help="fraction of samples containing kidney",
    )
    ap.add_argument("--no-modality-balance", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument(
        "--aug-invert-p",
        type=float,
        default=0.0,
        help="probability of intensity inversion (try 0.2 to help across MRI contrasts)",
    )
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument(
        "--val-margin",
        type=int,
        default=10,
        help="validate on kidney slice range +/- margin",
    )
    ap.add_argument(
        "--patch-depth",
        type=int,
        default=32,
        help="3D U-Net patch depth (multiple of 16)",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue from <out-dir>/last.pt if it exists",
    )
    return ap.parse_args()


def lr_lambda(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))


def validate(model, cfg, cases, device, amp, margin, score_modalities=None):
    """Volumetric Dice per val case (kidney slice range +/- margin). The selection score is the
    mean over `score_modalities` (the training modalities), so single-modality baselines are not
    selected using the other modality's validation data."""
    model.eval()
    per_case = []
    for c in cases:
        vol = np.load(c.img_path, mmap_mode="r")
        msk = np.load(c.msk_path, mmap_mode="r")
        z0, z1 = c.fg_slices[0] - margin, c.fg_slices[1] + margin
        z0, z1 = max(z0, 0), min(z1, vol.shape[0] - 1)
        if cfg["arch"] == "unet3d":
            sub = np.ascontiguousarray(vol[z0 : z1 + 1])
            prob = predict_volume_3d(model, sub, cfg["patch_depth"], device, amp=amp)
        else:
            prob = predict_volume_2d(
                model, vol, cfg["context"], device, amp=amp, z_range=(z0, z1)
            )[z0 : z1 + 1]
        m = overlap_metrics(prob >= 0.5, np.asarray(msk[z0 : z1 + 1]) > 0)
        per_case.append((c.modality, m["dice"]))
    out = {}
    for mod in sorted({m for m, _ in per_case}):
        out[mod] = float(np.mean([d for m, d in per_case if m == mod]))
    keys = [m for m in (score_modalities or list(out)) if m in out]
    out["score"] = float(np.mean([out[m] for m in keys]))
    model.train()
    return out


def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    amp = args.amp
    if amp == "auto":
        amp = (
            ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
            if device.type == "cuda"
            else "none"
        )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    meta = load_cache_meta(Path(args.cache_dir))
    cases = load_index(Path(args.cache_dir))
    train_cases = select(cases, "train", args.modalities)
    val_cases = select(cases, "val", None)  # always validate on BOTH modalities
    img_size = meta["size"]
    is3d = args.arch == "unet3d"
    in_ch = 1 if is3d else 2 * args.context + 1

    lr = args.lr or (5e-4 if args.arch in TRANSFORMERS else 1e-3)
    wd = (
        args.weight_decay
        if args.weight_decay is not None
        else (1e-2 if args.arch in TRANSFORMERS else 1e-4)
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        vars(args),
        arch=args.arch,
        in_ch=in_ch,
        img_size=img_size,
        lr=lr,
        weight_decay=wd,
        device=str(device),
        amp=amp,
        n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
        n_val_cases=len(val_cases),
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    model = build_model(
        args.arch, in_ch=in_ch, img_size=img_size, size=args.model_size
    ).to(device)
    n_params = count_params(model)
    print(
        f"{args.arch} ({args.model_size}): {n_params / 1e6:.2f}M params | device {device} | amp {amp}"
    )
    print(
        f"train cases: {cfg['n_train_cases']} | val cases: {len(val_cases)} | img {img_size} | in_ch {in_ch}"
    )

    # ----- optimiser / schedule (+ optional resume after an interruption) -----
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.iters, warm)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    crit = DiceBCELoss()

    start_step, best, best_step, t_train_prev = 0, -1.0, 0, 0.0
    hist_path = out / "history.csv"
    resume_path = out / "last.pt"
    if args.resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        start_step = int(st["step"])
        if "opt" in st:
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            print(f"Resumed full training state from step {start_step}")
        else:  # weights-only checkpoint: fast-forward the LR schedule, fresh optimiser moments
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(start_step):
                    sched.step()
            print(
                f"Resumed weights from step {start_step} (optimiser state re-initialised)"
            )
        best = float(st.get("best", st["val"]["score"]))
        best_step = int(st.get("best_step", start_step))
        if (out / "best.pt").exists():
            bst = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            best, best_step = float(bst["val"]["score"]), int(bst["step"])
        t_train_prev = float(st.get("train_seconds", 0.0))
        cfg["resumed_from_step"] = start_step
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(
                [
                    "step",
                    "train_loss",
                    "lr",
                    "val_ct_dice",
                    "val_mri_dice",
                    "val_score",
                    "elapsed_min",
                ]
            )
    if start_step >= args.iters:
        print("Run already complete.")

    n_samples = max(args.iters - start_step, 0) * args.batch_size
    if is3d:
        ds = PatchDataset3D(
            train_cases,
            args.patch_depth,
            n_samples,
            args.pos_frac,
            args.seed + start_step,
        )
        loader = DataLoader(
            ds,
            args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            drop_last=True,
            worker_init_fn=seed_worker,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0 and n_samples > 0,
        )
    else:
        ds = SliceDataset(train_cases, args.context)
        w = ds.sampling_weights(args.pos_frac, not args.no_modality_balance)
        sampler = WeightedRandomSampler(
            w,
            max(n_samples, 1),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed + start_step),
        )
        loader = DataLoader(
            ds,
            args.batch_size,
            sampler=sampler,
            num_workers=args.workers,
            drop_last=True,
            worker_init_fn=seed_worker,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0 and n_samples > 0,
        )
        print(f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney)")

    run_loss, run_n = 0.0, 0
    t0 = time.time()
    t_train = t_train_prev
    model.train()
    step = start_step
    for x, y, _ in loader if n_samples > 0 else []:
        ts = time.time()
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if not args.no_aug:
            x, y = augment_batch(x, y, p_invert=args.aug_invert_p)
        with autocast_ctx(device, amp):
            logits = model(x)
        if isinstance(logits, (list, tuple)):
            logits = [l.float() for l in logits]
        else:
            logits = logits.float()
        loss = crit(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - ts
        run_loss += loss.item()
        run_n += 1
        step += 1

        if step % 50 == 0:
            print(
                f"step {step}/{args.iters} loss {run_loss / run_n:.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{t_train / step:.2f}s/it",
                flush=True,
            )
        if step % args.val_every == 0 or step == args.iters:
            v = validate(
                model, cfg, val_cases, device, amp, args.val_margin, args.modalities
            )
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow(
                    [
                        step,
                        round(run_loss / max(run_n, 1), 5),
                        sched.get_last_lr()[0],
                        round(v.get("CT", float("nan")), 5),
                        round(v.get("MRI", float("nan")), 5),
                        round(v["score"], 5),
                        round(elapsed, 2),
                    ]
                )
            print(
                f"  [val] step {step}: CT {v.get('CT', float('nan')):.4f} | MRI {v.get('MRI', float('nan')):.4f} "
                f"| score {v['score']:.4f} | {elapsed:.1f} min",
                flush=True,
            )
            run_loss, run_n = 0.0, 0
            if v["score"] > best:
                best, best_step = v["score"], step
                torch.save(
                    {"model": model.state_dict(), "step": step, "val": v},
                    out / "best.pt",
                )
                print(f"  new best {best:.4f}", flush=True)
            # full state for --resume (optimiser moments, schedule, timing)
            torch.save(
                {
                    "model": model.state_dict(),
                    "step": step,
                    "val": v,
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best": best,
                    "best_step": best_step,
                    "train_seconds": t_train,
                },
                out / "last.pt",
            )
        if step >= args.iters:
            break

    summary = dict(
        arch=args.arch,
        params=n_params,
        best_val_score=best,
        best_step=best_step,
        iters=args.iters,
        train_minutes=round(t_train / 60, 2),
        wall_minutes=round((time.time() - t0) / 60, 2),
        sec_per_iter=round(t_train / max(step, 1), 4),
        modalities=args.modalities,
        resumed_from_step=cfg.get("resumed_from_step"),
    )
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
