#!/usr/bin/env python3
"""3D test of the click-prompted kidney models (runs_point/*) with the report's protocol.

The click models (distill_point_prompt.py, train_point_prompt_gt.py, train_point_prompt_large.py)
segment one axial slice from one click per kidney. To score them like every other model in the
report - per 3D test volume, at native resolution - each test volume is segmented slice by slice
with an "oracle user":

  * every slice that contains kidney in the ground truth gets one click per kidney (left / right,
    distill_point_prompt.kidney_instances), at the kidney's centre (the pixel farthest from its
    border) or, with --clicks random, at a random interior pixel
  * slices without kidney get no click and are predicted as background
  * the slice predictions are stacked, mapped back to the native voxel grid (the same
    to_native() as benchmark_multimodal.py) and compared with the native ground truth:
    Dice, IoU, precision, recall, HD95, ASSD

This is the same oracle-prompt protocol as the SAM2 teacher test (phase2_finetune/test_sam2.py:
one GT box per kidney on every GT kidney slice) and test_sam2_points.py (one GT point per kidney),
so the numbers compare directly. The click models are axial-only, so only test volumes acquired
axially are used (CT 71 of 72, MRI 94 of 142).

Inference: each run's own default (config.json "inference": flip TTA + keep-clicked blobs for
train_point_prompt_large.py runs, the validation-chosen setting incl. z-smoothing for
train_point_prompt_v2.py / v3 runs, plain forward for the U-Net runs). 2.5D runs get their context
slices; train_point_prompt_v3.py runs are tested on each modality's own cache (config.json "caches"). --variants raw adds a row
without TTA / post-processing for runs whose default uses them.

Outputs (in --out-dir): per_case.csv (same columns as benchmark_multimodal.py, so compare_runs.py
and analyze_per_plane.py work on it), summary.csv, BENCHMARK.md, compare_<A>_vs_<B>.csv,
per_run/<name>.csv (cached; recomputed when best.pt is newer).

    python benchmark_click_models.py --cache-dir ../data/multimodal_cache_256 \
        --runs runs_point/unet_2click_kd runs_point/unet_2click_gt runs_point/convnext_t_2click_gt \
        --clicks centre random --out-dir results/test_all_256/click \
        --compare unet_2click_gt:unet_2click_kd unet_2click_gt:convnext_t_2click_gt

    # runs on different grids (same split): each run is tested on the cache of its own grid size;
    # the oracle's smallest clicked piece keeps its physical size (4 px at 256 = 16 px at 512)
    python benchmark_click_models.py --cache-dir ../data/multimodal_cache_256 \
        --extra-cache-dirs ../data/multimodal_cache_512_ct \
        --runs runs_point/convnext_t_2click_gt runs_point/convnext_t_v2_ct512 --out-dir results/click_v2_ct512 \
        --compare convnext_t_2click_gt:convnext_t_v2_ct512
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_runs import paired
from distill_point_prompt import (AXIAL_AXIS, MAX_CLICKS, centre_click, kidney_instances, main_logit, make_input,
                                  sample_click)
from multimodal_seg.data import load_cache_meta, load_index, load_native_gt, select, stack_context
from multimodal_seg.inference import autocast_ctx, to_native
from multimodal_seg.metrics import all_metrics
from multimodal_seg.models import build_model, count_params

PLANE = {0: "sagittal", 1: "coronal", 2: "axial"}


def load_click_run(run_dir: Path, device):
    cfg = json.loads((run_dir / "config.json").read_text())
    if cfg.get("prompt") != "point":
        raise SystemExit(f"{run_dir} is not a click-prompted run")
    if int(cfg.get("max_clicks", 1)) < MAX_CLICKS:
        raise SystemExit(f"{run_dir} is a one-click run; this test gives one click per kidney")
    if cfg.get("model_module"):
        model = importlib.import_module(cfg["model_module"]).build_click_model(cfg)
    else:
        model = build_model(cfg["arch"], in_ch=cfg["in_ch"], img_size=cfg["img_size"], size=cfg["model_size"],
                            **cfg.get("model_kwargs", {}))
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, state


def wrap(model, cfg, raw: bool):
    inf = cfg.get("inference") or {}
    if raw or not (inf.get("tta") or inf.get("keep_clicked")):
        return model
    module = importlib.import_module(cfg["model_module"]) if cfg.get("model_module") else None
    if module is None or not hasattr(module, "inference_model"):
        module = importlib.import_module("train_point_prompt_large")
    return module.inference_model(model, bool(inf.get("tta")), bool(inf.get("keep_clicked")))


def oracle_clicks(msk_z: np.ndarray, cfg: dict, mode: str, rng, min_area: int):
    lab, areas = kidney_instances(msk_z > 0, cfg["side_gap"])
    kid = [k for k in range(1, len(areas)) if areas[k] >= min_area]
    if mode == "centre":
        return [centre_click(lab == k) for k in kid]
    return [sample_click(lab == k, rng, 1.0, 1.0) for k in kid]


@torch.no_grad()
def predict_volume(net, cfg, vol, msk, device, amp, mode, rng, min_area, batch, raw: bool = False):
    """Cache volume (D, S, S) uint8 + cache GT -> (prob (D, S, S), clicked slices, clicks).
    2.5D runs (config "context" > 0) get slices z-context..z+context; runs whose "inference" has
    zsmooth (train_point_prompt_v2.py) average neighbouring clicked slices unless raw."""
    prob = np.zeros(vol.shape, np.float32)
    context = int(cfg.get("context", 0) or 0)
    items = []
    for z in np.where(msk.reshape(len(msk), -1).any(1))[0]:
        clicks = oracle_clicks(np.asarray(msk[z]), cfg, mode, rng, min_area)
        if clicks:
            items.append((int(z), clicks[:MAX_CLICKS]))
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        x = torch.from_numpy(np.stack([stack_context(vol, z, context) for z, _ in chunk])).to(device).float() / 255.0
        pts = torch.zeros(len(chunk), MAX_CLICKS, 2, device=device)
        val = torch.zeros(len(chunk), MAX_CLICKS, device=device)
        for i, (_, cl) in enumerate(chunk):
            for j, rc in enumerate(cl):
                pts[i, j] = torch.tensor(rc, device=device)
                val[i, j] = 1.0
        with autocast_ctx(device, amp):
            logit = main_logit(net(make_input(x, pts, val, cfg["click_sigma"])))
        p = torch.sigmoid(logit.float())[:, 0].cpu().numpy()
        for i, (z, _) in enumerate(chunk):
            prob[z] = p[i]
    if not raw and (cfg.get("inference") or {}).get("zsmooth") and items:
        from train_point_prompt_v2 import zsmooth_stack

        zs = [z for z, _ in items]
        prob[zs] = zsmooth_stack(prob[zs], zs)
    return prob, len(items), sum(len(c) for _, c in items)


def bootstrap_ci(v, n=2000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True,
                    help="cache to test on. A run trained on another grid size (config.json img_size) is tested on the "
                         "cache of its size from --extra-cache-dirs or its own config.json cache_dir")
    ap.add_argument("--extra-cache-dirs", nargs="*", default=[],
                    help="caches of other grid sizes with the same split, e.g. ../data/multimodal_cache_512_ct")
    ap.add_argument("--runs", nargs="+", required=True, help="click-model run directories (runs_point/...)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--clicks", nargs="+", default=["centre"], choices=["centre", "random"],
                    help="oracle click position(s); 'random' adds rows named <run>__random")
    ap.add_argument("--variants", nargs="+", default=["default"], choices=["default", "raw"],
                    help="'raw' adds rows <run>__raw without TTA / keep-clicked (only for runs that use them)")
    ap.add_argument("--min-click-area", type=int, default=4,
                    help="smallest kidney cross-section that gets a click, in px of a 256 px grid "
                         "(scaled by (S / 256)^2 for a run on an S px grid, i.e. the same physical size)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", nargs="*", default=[], metavar="A:B",
                    help="paired comparisons (diff = B - A) between row names, e.g. unet_2click_gt:unet_2click_kd")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"

    caches = {}

    def cases_of(cache_dir):
        """(grid size, axial cases of the split) of one cache, loaded once."""
        key = str(Path(cache_dir).resolve())
        if key not in caches:
            all_cases = select(load_index(Path(cache_dir)), args.split, None)
            cs = [c for c in all_cases if c.axis == AXIAL_AXIS]
            size = int(load_cache_meta(Path(cache_dir))["size"])
            print(f"{cache_dir} ({size} px): {len(cs)} axial {args.split} volumes (of {len(all_cases)}): "
                  + ", ".join(f"{m}={sum(c.modality == m for c in cs)}" for m in ("CT", "MRI")))
            caches[key] = (size, cs)
        return caches[key]

    def cache_for(cfg, run_path):
        size = int(cfg["img_size"])
        cands = [args.cache_dir, *args.extra_cache_dirs] + ([cfg["cache_dir"]] if cfg.get("cache_dir") else [])
        for d in cands:
            if (Path(d) / "index.json").exists() and int(load_cache_meta(Path(d))["size"]) == size:
                return d
        raise SystemExit(f"{run_path} was trained on a {size} px grid but none of {cands} is a {size} px cache; "
                         f"pass it with --extra-cache-dirs")

    cases_of(args.cache_dir)
    out = Path(args.out_dir)
    (out / "per_run").mkdir(parents=True, exist_ok=True)
    gts = {}
    rows, info = [], {}

    for run_path in map(Path, args.runs):
        if not (run_path / "best.pt").exists():
            print(f"skip {run_path}: no best.pt")
            continue
        model, cfg, state = load_click_run(run_path, device)
        if cfg.get("caches"):   # train_point_prompt_v3.py: every modality on its own grid
            run_cases = []
            for mod, d in cfg["caches"].items():
                size_m, cs = cases_of(d)
                run_cases += [(c, size_m) for c in cs if c.modality == mod]
        else:
            size, cs = cases_of(cache_for(cfg, run_path))
            run_cases = [(c, size) for c in cs]
        if not (run_path / "train_summary.json").exists():
            print(f"note: {run_path.name} has no train_summary.json - training may still be running; "
                  f"testing its current best.pt (step {state.get('step')})")
        inf0 = cfg.get("inference") or {}
        has_extras = bool(inf0.get("tta") or inf0.get("keep_clicked") or inf0.get("zsmooth"))
        for variant in args.variants:
            if variant == "raw" and not has_extras:
                continue
            net = wrap(model, cfg, raw=(variant == "raw"))
            for mode in args.clicks:
                name = run_path.name + ("" if variant == "default" else "__raw") + ("" if mode == "centre" else "__random")
                inf = cfg.get("inference") or {}
                extras = "".join(t for t, on in ((" +TTA", inf0.get("tta")), (" +keep-clicked", inf0.get("keep_clicked")),
                                                 (" +z-smoothing", inf0.get("zsmooth"))) if on)
                label = (cfg.get("display_name") or cfg["arch"]) + ("" if variant == "raw" else extras) + (
                    ", random clicks" if mode == "random" else "")
                info[name] = dict(run=name, model=label, params_M=round(count_params(model) / 1e6, 2),
                                  prompt="1 click per kidney", best_step=state.get("step"),
                                  training=cfg.get("training") or ("distilled from SAM2 + GT"
                                                                   if cfg.get("kd_weight", 0) else "GT"),
                                  tta=bool(inf.get("tta")) and variant == "default",
                                  keep_clicked=bool(inf.get("keep_clicked")) and variant == "default")
                cache_csv = out / "per_run" / f"{name}.csv"
                if (cache_csv.exists() and cache_csv.stat().st_mtime > (run_path / "best.pt").stat().st_mtime
                        and not args.recompute):
                    rows += pd.read_csv(cache_csv).to_dict("records")
                    print(f"== {name}: reused {cache_csv}")
                    continue
                print(f"\n== {name}: {label} ({info[name]['params_M']}M params, best step {state.get('step')})")
                rng = np.random.default_rng(args.seed)
                run_rows = []
                for c, size in run_cases:
                    vol, msk = np.load(c.img_path), np.load(c.msk_path)
                    ccfg = dict(cfg, **{k: cfg[f"{k}_by_modality"][c.modality] for k in ("click_sigma", "side_gap")
                                        if c.modality in (cfg.get(f"{k}_by_modality") or {})})
                    min_area = max(1, int(round(args.min_click_area * (size / 256) ** 2)))
                    if c.case_id not in gts:
                        gts[c.case_id] = load_native_gt(c)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    prob, n_sl, n_cl = predict_volume(net, ccfg, vol, msk, device, amp, mode, rng,
                                                      min_area, max(1, int(round(args.batch * (256 / size) ** 2))),
                                                      raw=(variant == "raw"))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    pred = to_native(prob, c, args.threshold)
                    m = all_metrics(pred, gts[c.case_id], c.spacing)
                    row = dict(run=name, model=label, family="click-prompted", modality=c.modality,
                               case_id=c.case_id, **m, clicked_slices=n_sl,
                               gt_slices=int(msk.reshape(len(msk), -1).any(1).sum()), n_clicks=n_cl,
                               infer_sec=round(dt, 3), n_slices=c.n_slices, slice_axis=c.axis, clicks=mode)
                    run_rows.append(row)
                    print(f"  {c.modality:3s} {c.case_id:11s} Dice {m['dice']:.4f} HD95 {m['hd95']:.1f}mm "
                          f"{n_sl} slices / {n_cl} clicks {dt:.1f}s", flush=True)
                pd.DataFrame(run_rows).to_csv(cache_csv, index=False)
                rows += run_rows
        del model

    if not rows:
        raise SystemExit("nothing evaluated")
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_case.csv", index=False)

    agg = []
    for (name, mod), g in df.groupby(["run", "modality"], sort=False):
        lo, hi = bootstrap_ci(g.dice)
        agg.append(dict(run=name, model=g.model.iloc[0], modality=mod, n=len(g),
                        params_M=info.get(name, {}).get("params_M"), prompt="1 click per kidney",
                        dice_mean=g.dice.mean(), dice_ci_low=lo, dice_ci_high=hi, dice_median=g.dice.median(),
                        dice_std=g.dice.std(), iou_mean=g.iou.mean(), precision=g.precision.mean(),
                        recall=g.recall.mean(), hd95_mean=np.nanmean(g.hd95), assd_mean=np.nanmean(g.assd),
                        fails_lt_0_5=int((g.dice < 0.5).sum()), sec_per_volume=g.infer_sec.mean()))
    summary = pd.DataFrame(agg)
    summary.to_csv(out / "summary.csv", index=False)

    lines = ["# Click-prompted models: 3D test (oracle click per kidney on every kidney slice)", "",
             f"Split `{args.split}`, axial volumes only; Dice per volume at native resolution; "
             f"95% bootstrap CI over volumes. Click position: {', '.join(args.clicks)}.", "",
             "| Model | Run | Modality | n | Dice (95% CI) | Median | IoU | Precision | Recall | HD95 (mm) "
             "| Dice < 0.5 | s / volume |",
             "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.model} | `{r.run}` | {r.modality} | {r.n} | {r.dice_mean:.4f} ({r.dice_ci_low:.3f}–"
                     f"{r.dice_ci_high:.3f}) | {r.dice_median:.4f} | {r.iou_mean:.4f} | {r.precision:.4f} "
                     f"| {r.recall:.4f} | {r.hd95_mean:.2f} | {r.fails_lt_0_5} | {r.sec_per_volume:.2f} |")

    if args.compare:
        df["plane"] = df.slice_axis.map(PLANE)
        lines += ["", "## Paired comparisons (diff = B - A, same volumes)", "",
                  "| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |",
                  "|---|---|---|---:|---:|---:|---|---:|---:|"]
        for spec in args.compare:
            a_name, b_name = spec.split(":")
            if a_name not in set(df.run) or b_name not in set(df.run):
                print(f"skip comparison {spec}: run not found")
                continue
            a = df[df.run == a_name].set_index(["modality", "case_id"])
            b = df[df.run == b_name].set_index(["modality", "case_id"])
            common = a.index.intersection(b.index)
            crow = []
            for mod in sorted(set(common.get_level_values(0))):
                idx = [k for k in common if k[0] == mod]
                va, vb = a.loc[idx].dice.values, b.loc[idx].dice.values
                d, lo, hi, p = paired(vb - va)
                crow.append(dict(group=mod, n=len(idx), A=round(va.mean(), 4), B=round(vb.mean(), 4),
                                 diff=round(d, 4), ci_low=round(lo, 4), ci_high=round(hi, 4), wilcoxon_p=round(p, 4),
                                 better=int((vb - va > 0.005).sum()), worse=int((vb - va < -0.005).sum())))
                lines.append(f"| `{a_name}` | `{b_name}` | {mod} | {len(idx)} | {va.mean():.4f} | {vb.mean():.4f} "
                             f"| {d:+.4f} ({lo:+.4f} to {hi:+.4f}) | {p:.4f} | {crow[-1]['better']} / {crow[-1]['worse']} |")
            pd.DataFrame(crow).to_csv(out / f"compare_{a_name}_vs_{b_name}.csv", index=False)
    (out / "BENCHMARK.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {out / 'per_case.csv'}, {out / 'summary.csv'}, {out / 'BENCHMARK.md'}")


if __name__ == "__main__":
    main()
