#!/usr/bin/env python3
"""Average several trained click models (train_point_prompt_v2.py / v3) into one and test it.

The members must read each modality on the same grid (e.g. all v3 runs with CT at 512 px and MRI at
256 px) and use the same click encoding; they may differ in encoder, number of slices, loss and
whether they take negative clicks. The ensemble is saved as an ordinary run directory (config.json
+ best.pt), so benchmark_click_models.py, predict_point_prompt.py and demo.py use it like any other
click model. Its inference setting (flip TTA / keep-clicked / z-smoothing) is chosen on validation,
then it is tested exactly like a v3 run (test_metrics.json, test_per_case.csv).

    cd phase3_distillation
    python ensemble_click_runs.py --runs runs_point/v3_corr runs_point/v3_allplanes runs_point/v3_ctx2 \
        --out-dir runs_point/v3_ensemble
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import train_point_prompt_v3 as v3


def member(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    if not cfg.get("model_module"):
        raise SystemExit(f"{run}: only train_point_prompt_v2.py / v3 runs can be ensembled")
    model = importlib.import_module(cfg["model_module"]).build_click_model(cfg)
    if not hasattr(model, "n_img"):
        raise SystemExit(f"{run}: only train_point_prompt_v2.py / v3 runs can be ensembled")
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True)["model"])
    mods = cfg.get("modalities") or ["CT", "MRI"]
    grids = cfg.get("img_size_by_modality") or {m: int(cfg["img_size"]) for m in mods}
    caches = cfg.get("caches") or {m: cfg["cache_dir"] for m in mods}
    sig = {m: float(v3.mcfg(cfg, "click_sigma", m)) for m in mods}
    return model, cfg, mods, grids, caches, sig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test-corrections", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--val-max-cases", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "none"])
    args = ap.parse_args()
    if len(args.runs) < 2:
        raise SystemExit("give at least two runs")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    amp = args.amp
    if amp == "auto":
        amp = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "none"

    ms = [member(Path(r)) for r in args.runs]
    mods = [m for m in ("CT", "MRI") if all(m in x[2] for x in ms)]
    if not mods:
        raise SystemExit("the runs share no modality")
    for m in mods:
        for key, idx in (("grid", 3), ("click sigma", 5)):
            vals = {x[idx][m] for x in ms}
            if len(vals) > 1:
                raise SystemExit(f"{m}: the runs differ in {key} ({sorted(vals)}); ensemble runs trained on the same grids")
    first = next((x for x in ms if x[1].get("caches")), ms[0])
    caches = {m: first[4][m] for m in mods}
    ens = v3.EnsembleV3([x[0] for x in ms]).to(device).eval()
    names = [Path(r).name for r in args.runs]
    cfg = dict(first[1], model_module=v3.MODEL_MODULE, arch="click_ensemble",
               ensemble=[dict(x[1], run_dir=str(r)) for x, r in zip(ms, args.runs)],
               context=(ens.n_img - 1) // 2, n_prompt=ens.n_prompt, negative_clicks=ens.n_prompt == 2,
               modalities=mods, caches=caches, img_size_by_modality={m: first[3][m] for m in mods},
               params=sum(p.numel() for p in ens.parameters()), deep_supervision=False,
               display_name=f"Ensemble of {len(ms)} click models ({', '.join(names)})",
               training="ensemble of ground-truth-trained click models (mean logit)")
    for k in ("click_sigma", "side_gap", "min_click_area"):
        cfg[f"{k}_by_modality"] = {m: v3.mcfg(first[1], k, m) for m in mods}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.save({"model": ens.state_dict(), "step": 0, "members": args.runs}, out / "best.pt")
    print(f"{cfg['display_name']}: {cfg['params'] / 1e6:.1f}M params, {mods}, grids {cfg['img_size_by_modality']}")

    _, val, test = v3.split_cases(caches, mods, val_max=args.val_max_cases)
    t = v3.run_test(ens, out, cfg, val, test, device, amp,
                    SimpleNamespace(eval_batch=args.eval_batch, test_corrections=args.test_corrections, seed=args.seed))
    summary = dict(arch="click_ensemble", members=args.runs, params=cfg["params"], modalities=mods,
                   prompt=cfg.get("prompt_mode", "click"), best_val_score=None, best_step=0, train_minutes=0)
    if t is not None:
        summary.update(test=t["variants"], test_inference=t["inference"], test_corrections=t["corrections"])
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
