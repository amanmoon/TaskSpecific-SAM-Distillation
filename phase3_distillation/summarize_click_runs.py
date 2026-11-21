#!/usr/bin/env python3
"""One table for click-model runs (v2 / v3): what changed, validation, test Dice per modality, and for
runs with correction clicks the Dice after k correction clicks per slice and the clicks it took.

    python summarize_click_runs.py runs_point/v3_* runs_point/convnext_t_v2 runs_point/convnext_t_v2_ct512 \
        --out results/click_v3

Writes <out>/RESULTS.md and <out>/results.csv. The test numbers come from each run's own
test_metrics.json (benchmark protocol: oracle centre click per kidney on every kidney slice, Dice per
volume at native resolution, inference setting chosen on validation); benchmark_click_models.py adds
HD95 / ASSD and paired tests for the runs you pick.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def describe(cfg: dict) -> str:
    """The settings that differ between experiments, in words."""
    bits = [cfg.get("encoder", "?"), f"{2 * int(cfg.get('context', 0) or 0) + 1} slices"]
    grids = cfg.get("img_size_by_modality") or {}
    if grids:
        bits.append(" / ".join(f"{m} {s}" for m, s in grids.items()))
    elif cfg.get("img_size"):
        bits.append(f"{cfg['img_size']} px")
    if cfg.get("negative_clicks"):
        bits.append(f"correction clicks (≤ {cfg.get('max_corrections', 3)})")
    if cfg.get("loss") and cfg["loss"] != "bce_dice":
        bits.append(cfg["loss"])
    if cfg.get("deep_supervision"):
        bits.append("deep supervision")
    planes = cfg.get("train_planes") or ["axial"]
    if len(planes) > 1:
        bits.append("MRI all planes")
    if cfg.get("init_from"):
        bits.append(f"init {Path(cfg['init_from']).name}")
    mods = cfg.get("modalities") or ["CT", "MRI"]
    if sorted(mods) != ["CT", "MRI"]:
        bits.append(f"{'+'.join(mods)} only")
    return ", ".join(bits)


def f4(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/click_v3")
    args = ap.parse_args()

    rows = []
    for r in map(Path, args.runs):
        cfg, tm, ts = _read(r / "config.json"), _read(r / "test_metrics.json"), _read(r / "train_summary.json") or {}
        if not cfg:
            continue
        row = dict(run=r.name, setup=describe(cfg), params_M=round((ts.get("params") or cfg.get("params") or 0) / 1e6, 1),
                   best_step=ts.get("best_step"), val_score=ts.get("best_val_score"),
                   train_min=ts.get("train_minutes"), status="tested" if tm else "not tested yet")
        if tm:
            row["inference"] = tm.get("inference")
            for m in ("CT", "MRI"):
                row[f"test_{m}"] = tm.get(m)
                row[f"random_{m}"] = (tm.get("random_clicks") or {}).get(m)
                for k, v in (tm.get("corrections") or {}).items():
                    if k != "0":
                        row[f"{m}@{k}"] = v.get(m)
                        row[f"{m}_clicks@{k}"] = (tm.get("clicks_per_volume") or {}).get(k, {}).get(m)
                row[f"{m}_clicks@0"] = tm.get(f"{m}_clicks")
        rows.append(row)
    if not rows:
        raise SystemExit("no run with a config.json among " + " ".join(args.runs))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "results.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    tested = sorted([r for r in rows if r["status"] == "tested"], key=lambda r: -(r.get("test_MRI") or 0))
    lines = ["# Click models: CT and MRI test results", "",
             "Test split, axial volumes, Dice per volume at native resolution; one oracle click per kidney at "
             "its centre on every kidney slice (benchmark_click_models.py protocol). Inference setting chosen on "
             "validation. Sorted by MRI Dice.", "",
             "| Run | Setup | Params (M) | CT Dice | MRI Dice | MRI, random clicks | Best step | Train min |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in tested:
        lines.append(f"| `{r['run']}` | {r['setup']} | {r['params_M']} | {f4(r.get('test_CT'))} | "
                     f"{f4(r.get('test_MRI'))} | {f4(r.get('random_MRI'))} | {r.get('best_step') or '–'} | "
                     f"{r.get('train_min') or '–'} |")
    corr = [r for r in tested if any(k.startswith("MRI@") for k in r)]
    if corr:
        ks = sorted({int(k.split("@")[1]) for r in corr for k in r if k.startswith("MRI@") and "clicks" not in k})
        lines += ["", "## With correction clicks", "",
                  "Dice after k oracle correction clicks per kidney slice (each at the centre of the biggest "
                  "remaining error, positive or negative), and the clicks per volume that took.", "",
                  "| Run | Modality | " + " | ".join(["1 click / kidney"] + [f"+{k} per slice" for k in ks]) + " |",
                  "| :--- | :--- | " + " | ".join(["---:"] * (len(ks) + 1)) + " |"]
        for r in corr:
            for m in ("CT", "MRI"):
                if r.get(f"test_{m}") is None:
                    continue
                cells = [f"{f4(r.get(f'test_{m}'))} ({r.get(f'{m}_clicks@0') or 0:.0f} clicks)"]
                cells += [f"{f4(r.get(f'{m}@{k}'))} ({r.get(f'{m}_clicks@{k}') or 0:.0f})" for k in ks]
                lines.append(f"| `{r['run']}` | {m} | " + " | ".join(cells) + " |")
    pending = [r for r in rows if r["status"] != "tested"]
    if pending:
        lines += ["", "Not tested yet: " + ", ".join(f"`{r['run']}`" for r in pending)]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out / 'RESULTS.md'} and {out / 'results.csv'}")


if __name__ == "__main__":
    main()
