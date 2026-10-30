#!/usr/bin/env python3
"""Distillation step 3: train ONE small U-Net on CT + MRI from the fine-tuned SAM2 teacher.

The student is prompt-free and modality-agnostic: CT and MRI slices are mixed in every batch
(modality-balanced sampling, no modality flag), exactly like train_multimodal.py, so the
same checkpoint segments both kidneys in CT and in MRI. What changes is the loss:

    L = gt_weight   * (BCE + Dice)(student, GT)
      + kd_weight   * [ T^2 KL(teacher_T || student_T) + kd_dice_weight * softDice(student, teacher) ]
      + feat_weight * (1 - cos)(adapter(student bottleneck), teacher image embedding)   [optional]

  * teacher logits come from export_teacher_masks.py (soft, temperature T applied here)
  * teacher features come from export_teacher_features.py (only with --teacher-features)
  * the KD term is switched off per slice where the teacher is unreliable
    (teacher Dice vs GT < --min-teacher-dice) -> those slices train on GT only
  * --gt-weight 0 gives pure distillation (teacher targets only)

Output (same format as train_multimodal.py, so benchmark_multimodal.py and predict_nifti.py
work unchanged):  <out-dir>/best.pt, last.pt, config.json, history.csv, train_summary.json

Examples
--------
    # logit distillation (recommended first run)
    python train_distilled_unet.py --cache-dir ../data/multimodal_cache_256 \
        --teacher-masks ../data/teacher_masks_256 --out-dir runs/distill_256/unet_kd \
        --iters 40000 --batch-size 32

    # + feature distillation
    python train_distilled_unet.py ... --teacher-features ../data/teacher_features_256 --feat-weight 0.5 \
        --out-dir runs/distill_256/unet_kd_feat

    # smaller student (1.9 M params)
    python train_distilled_unet.py ... --model-size small --out-dir runs/distill_256/unet_small_kd

    # evaluate next to the scratch-trained models
    python benchmark_multimodal.py --cache-dir ../data/multimodal_cache_256 \
        --runs runs/multimodal_256/unet runs/distill_256/unet_kd --out-dir results/distill_256
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from distillation.kd import (
    FEATURE_LAYERS,
    FeatureAdapter,
    FeatureTap,
    KDSliceDataset,
    augment_kd,
    feature_loss,
    kd_loss,
)
from distillation.targets import TeacherStore
from multimodal_seg.data import load_cache_meta, load_index, seed_worker, select
from multimodal_seg.inference import autocast_ctx
from multimodal_seg.losses import DiceBCELoss
from multimodal_seg.models import (
    ARCHITECTURES,
    DISPLAY_NAMES,
    FAMILY,
    build_model,
    count_params,
)
from train_multimodal import lr_lambda, validate

STUDENT_ARCHS = [a for a in ARCHITECTURES if a != "unet3d"]


def get_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument(
        "--teacher-masks", required=True, help="store from export_teacher_masks.py"
    )
    ap.add_argument(
        "--teacher-features",
        default=None,
        help="store from export_teacher_features.py (enables feature KD)",
    )
    ap.add_argument("--out-dir", required=True)
    g = ap.add_argument_group("student")
    g.add_argument("--arch", default="unet", choices=STUDENT_ARCHS)
    g.add_argument(
        "--model-size",
        default="base",
        choices=["small", "base"],
        help="U-Net base: 7.8M params, small: 1.9M (teacher: ~224M)",
    )
    g.add_argument(
        "--base-width",
        type=int,
        default=None,
        help="override the U-Net-family base width",
    )
    g.add_argument(
        "--context",
        type=int,
        default=1,
        help="2.5D input: neighbours on each side (in_ch = 2k+1)",
    )
    g.add_argument(
        "--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"]
    )
    g = ap.add_argument_group("distillation")
    g.add_argument("--gt-weight", type=float, default=0.5)
    g.add_argument("--kd-weight", type=float, default=0.5)
    g.add_argument("--temperature", type=float, default=2.0)
    g.add_argument(
        "--kd-dice-weight",
        type=float,
        default=1.0,
        help="soft Dice vs teacher inside the KD term",
    )
    g.add_argument(
        "--min-teacher-dice",
        type=float,
        default=0.5,
        help="no KD on kidney slices where the teacher's Dice vs GT is below this",
    )
    g.add_argument(
        "--feat-weight",
        type=float,
        default=0.5,
        help="used only with --teacher-features",
    )
    g.add_argument(
        "--feat-layer",
        default=None,
        help="student module to match (default: stride-16 bottleneck)",
    )
    g.add_argument(
        "--kd-warmup-frac",
        type=float,
        default=0.0,
        help="ramp the KD/feature weights linearly from 0 over this fraction of iterations",
    )
    g = ap.add_argument_group("optimisation (defaults match train_multimodal.py)")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--warmup-frac", type=float, default=0.05)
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
    return ap.parse_args()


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

    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    cases = load_index(cache_dir)
    train_cases = select(cases, "train", args.modalities)
    val_cases = select(cases, "val", None)
    in_ch = 2 * args.context + 1

    mstore = TeacherStore(args.teacher_masks)
    mmeta = mstore.meta()
    if mmeta.get("kind") != "masks":
        raise SystemExit(
            f"{args.teacher_masks}: not a teacher-mask store (run export_teacher_masks.py)"
        )
    if int(mmeta["size"]) != img_size:
        raise SystemExit(
            f"teacher masks are {mmeta['size']} px but the cache is {img_size} px"
        )
    fstore = None
    use_feat = bool(args.teacher_features) and args.feat_weight > 0
    if use_feat:
        fstore = TeacherStore(args.teacher_features)
        fmeta = fstore.meta()
        if fmeta.get("kind") != "features" or int(fmeta["size"]) != img_size:
            raise SystemExit(
                f"{args.teacher_features}: not a feature store for {img_size} px"
            )

    model_kwargs = {"base": args.base_width} if args.base_width else {}
    model = build_model(
        args.arch, in_ch=in_ch, img_size=img_size, size=args.model_size, **model_kwargs
    ).to(device)
    n_params = count_params(model)

    tap = adapter = None
    if use_feat:
        layer = args.feat_layer or FEATURE_LAYERS.get(args.arch)
        if layer is None:
            raise SystemExit(
                f"no default feature layer for {args.arch}; pass --feat-layer"
            )
        tap = FeatureTap(model, layer)
        with torch.no_grad():
            model.eval()
            model(torch.zeros(1, in_ch, img_size, img_size, device=device))
            model.train()
        c_s = tap.out.shape[1]
        adapter = FeatureAdapter(c_s, int(fmeta["channels"])).to(device)
        print(
            f"feature KD: student {layer} {tuple(tap.out.shape[1:])} -> teacher "
            f"({fmeta['channels']}, {fmeta['grid']}, {fmeta['grid']})"
        )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kd_name = "logit + feature KD" if use_feat else "logit KD"
    cfg = dict(
        vars(args),
        arch=args.arch,
        in_ch=in_ch,
        img_size=img_size,
        model_size=args.model_size,
        model_kwargs=model_kwargs,
        device=str(device),
        amp=amp,
        display_name=f"{DISPLAY_NAMES.get(args.arch, args.arch)} (SAM2-distilled, {kd_name})",
        family=f"{FAMILY.get(args.arch, 'CNN')}, distilled from SAM2",
        teacher=mmeta.get("teacher"),
        teacher_params_M=mmeta.get("teacher_params_M"),
        teacher_norm=mmeta.get("norm"),
        distillation=dict(
            gt_weight=args.gt_weight,
            kd_weight=args.kd_weight,
            temperature=args.temperature,
            kd_dice_weight=args.kd_dice_weight,
            min_teacher_dice=args.min_teacher_dice,
            feat_weight=args.feat_weight if use_feat else 0.0,
        ),
        n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
        n_val_cases=len(val_cases),
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(
        f"student {args.arch} ({args.model_size}{', base=' + str(args.base_width) if args.base_width else ''}): "
        f"{n_params / 1e6:.2f}M params | teacher {mmeta.get('teacher_params_M')}M | device {device} | amp {amp}"
    )
    print(
        f"train cases: {cfg['n_train_cases']} | val cases: {len(val_cases)} | img {img_size} | in_ch {in_ch}"
    )

    params = list(model.parameters()) + (
        list(adapter.parameters()) if adapter is not None else []
    )
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.iters, warm)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    gt_crit = DiceBCELoss()

    start_step, best, best_step, t_prev = 0, -1.0, 0, 0.0
    hist_path, last_path = out / "history.csv", out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        if adapter is not None and st.get("adapter") is not None:
            adapter.load_state_dict(st["adapter"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_step, best, best_step = (
            int(st["step"]),
            float(st["best"]),
            int(st["best_step"]),
        )
        t_prev = float(st.get("train_seconds", 0.0))
        print(f"Resumed from step {start_step} (best {best:.4f} @ {best_step})")
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(
                [
                    "step",
                    "train_loss",
                    "gt_loss",
                    "kd_kl",
                    "kd_dice",
                    "feat_loss",
                    "kd_frac",
                    "lr",
                    "val_ct_dice",
                    "val_mri_dice",
                    "val_score",
                    "elapsed_min",
                ]
            )

    ds = KDSliceDataset(
        train_cases, args.context, mstore, fstore, args.min_teacher_dice
    )
    good, tot = ds.kd_coverage()
    print(
        f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney); teacher targets usable on {good}/{tot} "
        f"kidney slices ({100 * good / max(tot, 1):.1f}%)"
        + (
            f"; {ds.n_missing_teacher} train cases have no teacher masks (GT only)"
            if ds.n_missing_teacher
            else ""
        )
    )
    if good == 0 and args.kd_weight > 0:
        raise SystemExit(
            "No usable teacher targets - check --teacher-masks (run check_teacher_outputs.py report)."
        )
    n_samples = max(args.iters - start_step, 0) * args.batch_size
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

    acc = dict(loss=0.0, gt=0.0, kl=0.0, dice=0.0, feat=0.0, kdfrac=0.0, n=0)
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    for x, y, t, wk, f, wf, _ in loader if n_samples > 0 else []:
        ts = time.time()
        x, y, t = (v.to(device, non_blocking=True) for v in (x, y, t))
        wk, f, wf = wk.to(device), f.to(device, non_blocking=True), wf.to(device)
        if not args.no_aug:
            x, y, t, f = augment_kd(
                x, y, t, f if use_feat else None, p_invert=args.aug_invert_p
            )
        ramp = (
            min(1.0, (step + 1) / max(args.kd_warmup_frac * args.iters, 1))
            if args.kd_warmup_frac > 0
            else 1.0
        )
        with autocast_ctx(device, amp):
            logits = model(x)
        logits = (
            [l.float() for l in logits]
            if isinstance(logits, (list, tuple))
            else logits.float()
        )
        main_logit = torch.stack(logits).mean(0) if isinstance(logits, list) else logits
        l_gt = gt_crit(logits, y)
        l_kd, kl, kdd = kd_loss(
            main_logit, t, wk, args.temperature, args.kd_dice_weight
        )
        loss = args.gt_weight * l_gt + ramp * args.kd_weight * l_kd
        l_feat = torch.zeros((), device=device)
        if use_feat:
            with autocast_ctx(device, amp):
                s_feat = adapter(tap.out)
            l_feat = feature_loss(s_feat.float(), f, wf)
            loss = loss + ramp * args.feat_weight * l_feat
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - ts
        step += 1
        for k, v in (
            ("loss", loss),
            ("gt", l_gt),
            ("kl", kl),
            ("dice", kdd),
            ("feat", l_feat),
        ):
            acc[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
        acc["kdfrac"] += float(wk.mean())
        acc["n"] += 1

        if step % 50 == 0:
            n = max(acc["n"], 1)
            print(
                f"step {step}/{args.iters} loss {acc['loss'] / n:.4f} (gt {acc['gt'] / n:.4f} | kl {acc['kl'] / n:.4f} "
                f"| kd-dice {acc['dice'] / n:.4f}"
                + (f" | feat {acc['feat'] / n:.4f}" if use_feat else "")
                + f") lr {sched.get_last_lr()[0]:.2e} {t_train / max(step - start_step, 1):.2f}s/it",
                flush=True,
            )
        if step % args.val_every == 0 or step == args.iters:
            v = validate(
                model, cfg, val_cases, device, amp, args.val_margin, args.modalities
            )
            n = max(acc["n"], 1)
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow(
                    [
                        step,
                        round(acc["loss"] / n, 5),
                        round(acc["gt"] / n, 5),
                        round(acc["kl"] / n, 5),
                        round(acc["dice"] / n, 5),
                        round(acc["feat"] / n, 5),
                        round(acc["kdfrac"] / n, 3),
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
            acc = dict(loss=0.0, gt=0.0, kl=0.0, dice=0.0, feat=0.0, kdfrac=0.0, n=0)
            if v["score"] > best:
                best, best_step = v["score"], step
                torch.save(
                    {"model": model.state_dict(), "step": step, "val": v},
                    out / "best.pt",
                )
                print(f"  new best {best:.4f}", flush=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "adapter": adapter.state_dict() if adapter is not None else None,
                    "step": step,
                    "val": v,
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best": best,
                    "best_step": best_step,
                    "train_seconds": t_train,
                },
                last_path,
            )
            model.train()
        if step >= args.iters:
            break

    if tap is not None:
        tap.remove()
    summary = dict(
        arch=args.arch,
        params=n_params,
        teacher_params_M=mmeta.get("teacher_params_M"),
        compression=round(
            float(mmeta.get("teacher_params_M") or 0) * 1e6 / n_params, 1
        ),
        best_val_score=best,
        best_step=best_step,
        iters=args.iters,
        train_minutes=round(t_train / 60, 2),
        wall_minutes=round((time.time() - t0) / 60, 2),
        sec_per_iter=round(t_train / max(step, 1), 4),
        modalities=args.modalities,
        distillation=cfg["distillation"],
    )
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
