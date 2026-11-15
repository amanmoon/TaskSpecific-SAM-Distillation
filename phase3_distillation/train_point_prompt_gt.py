#!/usr/bin/env python3
"""Train the click-prompted kidney segmenter on GROUND TRUTH only - no SAM2 teacher.

This is the no-distillation baseline for distill_point_prompt.py. Everything except the loss is the
same: the student (one axial slice + one click per kidney, CT + MRI in one model, axial-acquired
cases only), the click simulation, augmentation, optimiser, schedule, validation and test.

    distill_point_prompt.py : L = 0.5 * (BCE + Dice)(student, GT) + 0.5 * KD(student, SAM2 teacher)
    this script             : L =       (BCE + Dice)(student, GT)

No teacher masks are needed. The run directory has the same files and config keys as a distillation
run (best.pt, last.pt, config.json, history.csv, train_summary.json, test_metrics.json,
test_per_slice.csv), so
  * predict_point_prompt.py works on it unchanged, and
  * `distill_point_prompt.py --eval-only` re-scores it,
and the test_metrics.json of the two runs compare directly.

Examples (from phase3_distillation/)
--------
    # GT-only twin of runs_point/unet_2click_kd (same model and schedule)
    python train_point_prompt_gt.py --cache-dir ../data/multimodal_cache_256 \
        --out-dir runs_point/unet_2click_gt --iters 40000 --batch-size 32

    # smaller student
    python train_point_prompt_gt.py --cache-dir ../data/multimodal_cache_256 \
        --model-size small --out-dir runs_point/unet_small_2click_gt

    # use it
    python predict_point_prompt.py --run runs_point/unet_2click_gt --modality CT --input scan.nii.gz \
        --voxel 180 250 45 --voxel 330 250 45 --output kidneys_z45.nii.gz --png kidneys_z45.png

Keep --out-dir outside runs/: demo.py and benchmark_multimodal.py treat every run under runs/ as a
prompt-free model.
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

from distill_point_prompt import (AXIAL_AXIS, ATTENTION_ARCHS, IN_CH, MAX_CLICKS, augment_clicks, evaluate, fmt,
                                  kidney_instances, lr_lambda, main_logit, make_input, run_test, sample_click,
                                  sample_negative_click)
from distillation.trainer import GTLoss
from multimodal_seg.data import SliceDataset, load_cache_meta, load_index, seed_worker, select
from multimodal_seg.inference import autocast_ctx
from multimodal_seg.models import DISPLAY_NAMES, FAMILY, MODEL_2D, build_model, count_params


class ClickGTDataset(SliceDataset):
    """One axial slice + simulated clicks (one per kidney) and the GT of the clicked kidneys.
    Same click simulation as distill_point_prompt.ClickKDDataset, without teacher targets.

    Item: img (1, S, S), y (1, S, S) clicked kidneys, clicks (MAX_CLICKS, 2) (row, col),
          valid (MAX_CLICKS,), on_kidney (MAX_CLICKS,), modality id
    """

    def __init__(self, cases, side_gap: int, min_area: int, one_click_p: float, neg_click_p: float,
                 uniform_click_p: float, click_margin: float, neg_margin: float):
        super().__init__(cases, context=0)
        self.side_gap, self.min_area = side_gap, min_area
        self.one_click_p, self.neg_click_p = one_click_p, neg_click_p
        self.uniform_click_p, self.click_margin, self.neg_margin = uniform_click_p, click_margin, neg_margin

    def __getitem__(self, i):
        x, y, mod = super().__getitem__(i)
        rng = np.random.default_rng(np.random.randint(1 << 31))  # worker-seeded (seed_worker)
        img, msk = x[0].numpy(), y[0].numpy() > 0.5
        lab, areas = kidney_instances(msk, self.side_gap)
        kidneys = [k for k in range(1, len(areas)) if areas[k] >= self.min_area]
        chosen = list(kidneys)
        if len(chosen) == 2 and rng.random() < self.one_click_p:
            chosen = [chosen[int(rng.integers(2))]]                      # click only one of two kidneys
        hit = [k for k in chosen if rng.random() >= self.neg_click_p]   # the rest become misses
        n_miss = len(chosen) - len(hit) if kidneys else int(rng.integers(1, MAX_CLICKS + 1))

        clicks = [(sample_click(lab == k, rng, self.uniform_click_p, self.click_margin), 1.0) for k in hit]
        clicks += [(sample_negative_click(msk, img, rng, self.neg_margin), 0.0) for _ in range(n_miss)]
        rng.shuffle(clicks)
        pts = np.zeros((MAX_CLICKS, 2), np.float32)
        valid = np.zeros(MAX_CLICKS, np.float32)
        on_kidney = np.zeros(MAX_CLICKS, np.float32)
        for j, ((r, c), on) in enumerate(clicks[:MAX_CLICKS]):
            pts[j], valid[j], on_kidney[j] = (r, c), 1.0, on
        y_out = np.isin(lab, hit).astype(np.float32) if hit else np.zeros(msk.shape, np.float32)
        return (x, torch.from_numpy(y_out)[None], torch.from_numpy(pts), torch.from_numpy(valid),
                torch.from_numpy(on_kidney), mod)


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="multimodal cache (prepare_multimodal_data.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-only", action="store_true", help="only evaluate <out-dir>/best.pt on the test split")
    g = ap.add_argument_group("student")
    g.add_argument("--arch", default="unet", choices=MODEL_2D)
    g.add_argument("--model-size", default="base", choices=["small", "base"],
                   help="U-Net base: 7.8 M params, small: 1.9 M")
    g.add_argument("--base-width", type=int, default=None, help="override the base width")
    g.add_argument("--modalities", nargs="+", default=["CT", "MRI"], choices=["CT", "MRI"])
    g = ap.add_argument_group("clicks (one per kidney) - same defaults as distill_point_prompt.py")
    g.add_argument("--click-sigma", type=float, default=5.0, help="Gaussian click encoding, pixels on the S grid")
    g.add_argument("--side-gap", type=int, default=8,
                   help="kidney pieces whose row (left-right) extents are closer than this (px) are one kidney")
    g.add_argument("--min-area", type=int, default=16, help="smallest kidney cross-section (px on the S grid) to click")
    g.add_argument("--one-click-p", type=float, default=0.2,
                   help="probability that a two-kidney slice gets a click on only one kidney (target = that kidney)")
    g.add_argument("--neg-click-p", type=float, default=0.05,
                   help="probability that a kidney's click misses (lands on background; kidney not in the target)")
    g.add_argument("--uniform-click-p", type=float, default=0.5,
                   help="share of uniform clicks; the rest are centre-biased")
    g.add_argument("--click-margin", type=float, default=2.0, help="training clicks stay this far (px) inside the kidney")
    g.add_argument("--neg-margin", type=float, default=8.0, help="background clicks are this far (px) from any kidney")
    g = ap.add_argument_group("optimisation - same defaults as distill_point_prompt.py")
    g.add_argument("--iters", type=int, default=40000)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=None, help="default 1e-3 (CNN) / 5e-4 (attention models)")
    g.add_argument("--weight-decay", type=float, default=None, help="default 1e-4 (CNN) / 5e-2 (attention models)")
    g.add_argument("--warmup-frac", type=float, default=0.05)
    g.add_argument("--pos-frac", type=float, default=0.9,
                   help="share of sampled slices that contain kidney (the rest get background clicks)")
    g.add_argument("--no-modality-balance", action="store_true")
    g.add_argument("--no-aug", action="store_true")
    g.add_argument("--aug-invert-p", type=float, default=0.0)
    g.add_argument("--val-every", type=int, default=2000)
    g.add_argument("--val-stride", type=int, default=2, help="validate on every n-th kidney slice")
    g.add_argument("--test-random-clicks", type=int, default=3, help="sets of random clicks per slice in the test")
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
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    lr = args.lr or (5e-4 if args.arch in ATTENTION_ARCHS else 1e-3)
    wd = args.weight_decay if args.weight_decay is not None else (5e-2 if args.arch in ATTENTION_ARCHS else 1e-4)

    # ---- data: axial cases only (same selection as distill_point_prompt.py) -------------------
    cache_dir = Path(args.cache_dir)
    meta = load_cache_meta(cache_dir)
    img_size = int(meta["size"])
    all_cases = select(load_index(cache_dir), None, args.modalities)
    cases = [c for c in all_cases if c.axis == AXIAL_AXIS]
    train_cases, val_cases, test_cases = (select(cases, s, None) for s in ("train", "val", "test"))
    print(f"axial cases: {len(cases)} of {len(all_cases)} (skipped {len(all_cases) - len(cases)} coronal / "
          f"sagittal-acquired volumes)")
    for m in args.modalities:
        print(f"  {m:3s}: train {len(select(train_cases, None, [m]))} | val {len(select(val_cases, None, [m]))} "
              f"| test {len(select(test_cases, None, [m]))}")

    out = Path(args.out_dir)
    cfg_path = out / "config.json"
    if args.eval_only:
        if not cfg_path.exists():
            raise SystemExit(f"--eval-only: {cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        model = build_model(cfg["arch"], in_ch=IN_CH, img_size=img_size, size=cfg["model_size"],
                            **cfg.get("model_kwargs", {})).to(device)
        run_test(model, out, cfg, test_cases, device, amp, args)
        return

    # ---- student ---------------------------------------------------------------------------
    model_kwargs = {"base": args.base_width} if args.base_width else {}
    model = build_model(args.arch, in_ch=IN_CH, img_size=img_size, size=args.model_size, **model_kwargs).to(device)
    n_params = count_params(model)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), arch=args.arch, in_ch=IN_CH, context=0, img_size=img_size, model_size=args.model_size,
               model_kwargs=model_kwargs, device=str(device), amp=amp, lr=lr, weight_decay=wd,
               prompt="point", max_clicks=MAX_CLICKS, plane="axial", slice_axis=AXIAL_AXIS,
               input_channels=["image", f"max of one Gaussian per click (sigma {args.click_sigma} px)"],
               click_order="(row, col) on the S x S slice = (canonical x, canonical y) after centre-pad + resize",
               preprocessing=dict(ct_window=meta.get("ct_window"), mri_percentiles=meta.get("mri_percentiles"),
                                  note="multimodal_seg.data.normalize -> square_resize -> uint8, as the cache"),
               display_name=f"{DISPLAY_NAMES.get(args.arch, args.arch)} (click per kidney, GT only)",
               family=f"{FAMILY.get(args.arch, 'CNN')}, click prompts, trained on ground truth",
               teacher=None, training="ground truth only (BCE + Dice)",
               distillation=dict(gt_weight=1.0, kd_weight=0.0),
               n_train_cases={m: len(select(train_cases, None, [m])) for m in args.modalities},
               n_val_cases={m: len(select(val_cases, None, [m])) for m in args.modalities})
    cfg_path.write_text(json.dumps(cfg, indent=1))
    print(f"student {args.arch} ({args.model_size}{', base=' + str(args.base_width) if args.base_width else ''}): "
          f"{n_params / 1e6:.2f}M params | in_ch {IN_CH} (slice + clicks) | ground truth only | device {device} "
          f"| amp {amp}")

    ds = ClickGTDataset(train_cases, args.side_gap, args.min_area, args.one_click_p, args.neg_click_p,
                        args.uniform_click_p, args.click_margin, args.neg_margin)
    print(f"train slices: {len(ds)} ({sum(ds.is_pos)} with kidney)")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = int(args.warmup_frac * args.iters)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.iters, warm))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    gt_crit = GTLoss()

    start_step, best, best_step, t_prev = 0, -1.0, 0, 0.0
    hist_path, last_path = out / "history.csv", out / "last.pt"
    if args.resume and last_path.exists():
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_step, best, best_step = int(st["step"]), float(st["best"]), int(st["best_step"])
        t_prev = float(st.get("train_seconds", 0.0))
        print(f"Resumed from step {start_step} (best {best:.4f} @ {best_step})")
    if start_step == 0 or not hist_path.exists():
        with hist_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(["step", "train_loss", "kidney_clicks_per_slice", "lr", "val_ct_dice",
                                     "val_mri_dice", "val_score", "elapsed_min"])

    n_samples = max(args.iters - start_step, 0) * args.batch_size
    sampler = WeightedRandomSampler(ds.sampling_weights(args.pos_frac, not args.no_modality_balance),
                                    max(n_samples, 1), replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed + start_step))
    loader = DataLoader(ds, args.batch_size, sampler=sampler, num_workers=args.workers, drop_last=True,
                        worker_init_fn=seed_worker, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0 and n_samples > 0)

    acc_loss = acc_hits = 0.0
    n_acc = 0
    t0 = time.time()
    t_train = t_prev
    step = start_step
    model.train()
    for img, y, pts, valid, on_kid, _mod in (loader if n_samples > 0 else []):
        ts = time.time()
        img, y = img.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pts, valid, on_kid = (v.to(device).float() for v in (pts, valid, on_kid))
        if not args.no_aug:  # augment_clicks also warps a teacher map; pass the GT in its place and ignore it
            img, y, _, pts = augment_clicks(img, y, y, pts, valid, on_kid, p_invert=args.aug_invert_p)
        x = make_input(img, pts, valid, args.click_sigma)
        with autocast_ctx(device, amp):
            raw = model(x)
        loss = gt_crit([main_logit(raw)], y)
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
        step += 1
        acc_loss += float(loss.detach())
        acc_hits += float((on_kid * valid).sum(1).mean())
        n_acc += 1

        if step % 50 == 0:
            n = max(n_acc, 1)
            print(f"step {step}/{args.iters} loss {acc_loss / n:.4f} (BCE + Dice) | kidney clicks/slice "
                  f"{acc_hits / n:.2f} | lr {sched.get_last_lr()[0]:.2e} {t_train / max(step - start_step, 1):.2f}s/it",
                  flush=True)
        if step % args.val_every == 0 or step == args.iters:
            v = evaluate(model, val_cases, cfg, device, amp, slice_stride=args.val_stride,
                         score_modalities=args.modalities)
            n = max(n_acc, 1)
            elapsed = (time.time() - t0) / 60
            with hist_path.open("a", newline="") as fh:
                csv.writer(fh).writerow([step, round(acc_loss / n, 5), round(acc_hits / n, 5), sched.get_last_lr()[0],
                                         round(v.get("CT", float("nan")), 5), round(v.get("MRI", float("nan")), 5),
                                         round(v["score"], 5), round(elapsed, 2)])
            print(f"  [val] step {step}: Dice with a centre click per kidney CT {fmt(v, 'CT')} | MRI {fmt(v, 'MRI')} | "
                  f"score {v['score']:.4f} | {elapsed:.1f} min", flush=True)
            acc_loss = acc_hits = 0.0
            n_acc = 0
            if v["score"] > best:
                best, best_step = v["score"], step
                torch.save({"model": model.state_dict(), "step": step, "val": v}, out / "best.pt")
                print(f"  new best {best:.4f}", flush=True)
            torch.save({"model": model.state_dict(), "step": step, "val": v, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": best,
                        "best_step": best_step, "train_seconds": t_train}, last_path)
            model.train()
        if step >= args.iters:
            break

    summary = dict(arch=args.arch, prompt="one click per kidney", plane="axial", training="ground truth only",
                   params=n_params, best_val_score=best, best_step=best_step, iters=args.iters,
                   train_minutes=round(t_train / 60, 2), wall_minutes=round((time.time() - t0) / 60, 2),
                   sec_per_iter=round(t_train / max(step, 1), 4), modalities=args.modalities)
    test = run_test(model, out, cfg, test_cases, device, amp, args)
    if test is not None:
        summary["test"] = {m: {"centre_clicks_dice": test.get(m), "random_clicks_dice": test.get(f"{m}_random"),
                               "one_kidney_clicked_dice": test.get(f"{m}_single")}
                           for m in args.modalities if m in test}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
