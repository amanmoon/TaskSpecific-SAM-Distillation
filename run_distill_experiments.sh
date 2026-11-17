#!/usr/bin/env bash
# Architecture + distillation-method sweep on top of the existing teacher exports.
# Needs ../data/teacher_masks_<S> (run_distillation.sh step 2). Feature-based methods (cwd with features,
# structured_kd) also need ../data/teacher_features_<S> (FEATURES=1 bash run_distillation.sh, or
# export_teacher_features.py); they are skipped if it is missing.
#
#   bash run_distill_experiments.sh                  # phase A (architectures) + phase B (methods) + benchmark
#   PHASE=A bash run_distill_experiments.sh          # architectures only
#   PHASE=B ARCH=resenc_unet bash run_distill_experiments.sh   # methods on another student
#   ONLY="resenc_unet__ds_kd unet__boundary_kd" bash run_distill_experiments.sh   # chosen runs only
#   ITERS=20000 bash run_distill_experiments.sh      # quicker screening
#
# Run names are <arch>__<method>. Finished runs (train_summary.json present) are skipped, unfinished
# ones resume from last.pt, so the script can simply be re-run.
set -euo pipefail
cd "$(dirname "$0")/phase3_distillation"   # the scripts, ../data and runs/ are relative to phase3_distillation/

SIZE="${SIZE:-256}"
CACHE="${CACHE:-../data/multimodal_cache_${SIZE}}"
MASKS="${MASKS:-../data/teacher_masks_${SIZE}}"
FEATS="${FEATS:-../data/teacher_features_${SIZE}}"
RUNS="${RUNS:-runs/distill_${SIZE}}"
OUT="${OUT:-results/distill_${SIZE}}"
ITERS="${ITERS:-40000}"
BATCH="${BATCH:-32}"
VAL_EVERY="${VAL_EVERY:-2000}"
WORKERS="${WORKERS:-6}"
MODEL_SIZE="${MODEL_SIZE:-base}"
EMA="${EMA:-0}"                 # e.g. EMA=0.999
PHASE="${PHASE:-AB}"
ARCH="${ARCH:-unet}"            # student used in phase B (unet = same student as the 0.862 baseline)
ONLY="${ONLY:-}"
EXTRA="${EXTRA:-}"              # extra flags for every run

[[ -f "$MASKS/meta.json" ]] || { echo "No teacher masks in $MASKS - run run_distillation.sh first"; exit 1; }
HAVE_FEATS=0; [[ -f "$FEATS/meta.json" ]] && HAVE_FEATS=1

declare -A SCRIPT=( [logit_kd]=distill_logit_kd.py [ds_kd]=distill_ds_kd.py [boundary_kd]=distill_boundary_kd.py
                    [cwd]=distill_cwd.py [structured_kd]=distill_structured_kd.py [hard_kd]=distill_hard_mining_kd.py )

EXPS=()
if [[ "$PHASE" == *A* ]]; then
  # Phase A: architectures under the baseline loss (+ deep supervision where the arch has DS heads)
  for a in resenc_unet convnext_unet unet_mhsa mobile_unet unetpp attention_unet; do EXPS+=("${a}__logit_kd"); done
fi
if [[ "$PHASE" == *B* ]]; then
  # Phase B: distillation methods on one student
  for m in ds_kd boundary_kd hard_kd cwd structured_kd; do EXPS+=("${ARCH}__${m}"); done
fi
[[ -n "$ONLY" ]] && read -r -a EXPS <<< "$ONLY"

for e in "${EXPS[@]}"; do
  arch="${e%%__*}"; method="${e##*__}"
  script="${SCRIPT[$method]:-}"
  [[ -n "$script" ]] || { echo "unknown method in $e"; exit 1; }
  dir="$RUNS/$e"
  if [[ -f "$dir/train_summary.json" ]]; then echo ">> $e already trained, skipping"; continue; fi
  args=(--cache-dir "$CACHE" --teacher-masks "$MASKS" --arch "$arch" --model-size "$MODEL_SIZE"
        --iters "$ITERS" --batch-size "$BATCH" --val-every "$VAL_EVERY" --workers "$WORKERS" --resume
        --out-dir "$dir")
  [[ "$EMA" != "0" ]] && args+=(--ema "$EMA")
  case "$arch" in resenc_unet|convnext_unet|unet_mhsa|mobile_unet|unetpp) [[ "$method" == logit_kd ]] && args+=(--deep-supervision);; esac
  if [[ "$method" == structured_kd ]]; then
    [[ $HAVE_FEATS == 1 ]] || { echo ">> $e skipped: no teacher features in $FEATS"; continue; }
    args+=(--teacher-features "$FEATS")
  fi
  [[ "$method" == cwd && $HAVE_FEATS == 1 ]] && args+=(--teacher-features "$FEATS")
  echo ">> Training $e  ($script)"
  # shellcheck disable=SC2086
  python "$script" "${args[@]}" $EXTRA
done

echo ">> Benchmark"
python benchmark_multimodal.py --cache-dir "$CACHE" --runs "$RUNS"/*/ --out-dir "$OUT" \
    --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
    --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv
python analyze_per_plane.py --results "$OUT"
echo ">> Done: $OUT/BENCHMARK.md and $OUT/PER_PLANE.md"
