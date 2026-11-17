#!/usr/bin/env bash
# Run ONLY the distillation methods, all on the same student architecture, then benchmark them.
# Every run is multi-modal (CT + MRI together) and segments both kidneys (one kidney mask).
#
#   bash run_distill_methods.sh                         # 5 methods on unet, 40k iters each
#   ITERS=20000 bash run_distill_methods.sh             # quicker screening
#   ARCH=resenc_unet bash run_distill_methods.sh        # same methods on another student
#   METHODS="boundary_kd hard_kd" bash run_distill_methods.sh   # only some methods
#   INCLUDE_BASELINE=1 bash run_distill_methods.sh      # also retrain plain logit KD on this arch
#   EXPORT_FEATURES=1 bash run_distill_methods.sh       # export SAM2 features first (for structured_kd / cwd)
#
# Long runs: nohup bash run_distill_methods.sh > /dev/null 2>&1 &   (everything still goes to logs/)
#
# Methods, in run order:
#   ds_kd          distill_ds_kd.py          multi-scale deep-supervised KD
#   boundary_kd    distill_boundary_kd.py    boundary / uncertainty-weighted KD
#   hard_kd        distill_hard_mining_kd.py pixel OHEM + hard-slice re-sampling
#   cwd            distill_cwd.py            channel-wise KD (+ SAM2 features if exported)
#   structured_kd  distill_structured_kd.py  pair-wise affinity KD (needs SAM2 features; skipped otherwise)
#
# Logs: logs/methods_<timestamp>/<run>.log per run + sweep.log for the whole script.
# Finished runs are skipped and interrupted runs resume, so just re-run the same command.
set -euo pipefail
cd "$(dirname "$0")/phase3_distillation"   # the scripts, ../data and runs/ are relative to phase3_distillation/

SIZE="${SIZE:-256}"
CACHE="${CACHE:-../data/multimodal_cache_${SIZE}}"
MASKS="${MASKS:-../data/teacher_masks_${SIZE}}"
FEATS="${FEATS:-../data/teacher_features_${SIZE}}"
TEACHER="${TEACHER:-../phase2_finetune/checkpoints/sam2_ct_mri/best}"
NORM="${NORM:-../data/teacher_norm.json}"
ARCH="${ARCH:-unet}"
MODEL_SIZE="${MODEL_SIZE:-base}"
ITERS="${ITERS:-40000}"
BATCH="${BATCH:-32}"
VAL_EVERY="${VAL_EVERY:-2000}"
WORKERS="${WORKERS:-6}"
EMA="${EMA:-0}"                                   # e.g. EMA=0.999
METHODS="${METHODS:-ds_kd boundary_kd hard_kd cwd structured_kd}"
INCLUDE_BASELINE="${INCLUDE_BASELINE:-0}"
EXPORT_FEATURES="${EXPORT_FEATURES:-0}"
TEACHER_BATCH="${TEACHER_BATCH:-8}"
RUNS="${RUNS:-runs/distill_${SIZE}}"
OUT="${OUT:-results/distill_${SIZE}_methods}"
BASELINE_RUN="${BASELINE_RUN:-runs/distill_${SIZE}/unet_base_kd}"   # existing logit-KD U-Net, benchmarked alongside
EXTRA="${EXTRA:-}"                                # extra flags passed to every training script

LOGDIR="${LOGDIR:-logs/methods_$(date +%F_%H%M)}"
mkdir -p "$LOGDIR"
exec > >(tee -a "$LOGDIR/sweep.log") 2>&1
echo ">> $(date '+%F %T')  arch=$ARCH size=$MODEL_SIZE iters=$ITERS batch=$BATCH methods=[$METHODS] logs=$LOGDIR"

[[ -f "$CACHE/index.json" ]] || { echo "No cache at $CACHE (run run_distillation.sh first)"; exit 1; }
[[ -f "$MASKS/meta.json" ]] || { echo "No teacher masks at $MASKS (run run_distillation.sh first)"; exit 1; }

if [[ "$EXPORT_FEATURES" == "1" && ! -f "$FEATS/summary.json" ]]; then
  echo ">> $(date '+%T') Exporting SAM2 teacher features -> $FEATS"
  python export_teacher_features.py --cache-dir "$CACHE" --teacher "$TEACHER" --out "$FEATS" \
      --norm-config "$NORM" --batch-size "$TEACHER_BATCH" 2>&1 | tee "$LOGDIR/export_features.log"
fi
HAVE_FEATS=0; [[ -f "$FEATS/meta.json" ]] && HAVE_FEATS=1
echo ">> teacher features: $([[ $HAVE_FEATS == 1 ]] && echo "found ($FEATS)" || echo "not found (structured_kd will be skipped, cwd runs logit-only)")"

declare -A SCRIPT=( [logit_kd]=distill_logit_kd.py [ds_kd]=distill_ds_kd.py [boundary_kd]=distill_boundary_kd.py
                    [hard_kd]=distill_hard_mining_kd.py [cwd]=distill_cwd.py [structured_kd]=distill_structured_kd.py )

LIST=()
[[ "$INCLUDE_BASELINE" == "1" ]] && LIST+=(logit_kd)
read -r -a M <<< "$METHODS"
LIST+=("${M[@]}")

DONE_RUNS=()
for method in "${LIST[@]}"; do
  script="${SCRIPT[$method]:-}"
  [[ -n "$script" ]] || { echo "Unknown method '$method'. Choose from: ${!SCRIPT[*]}"; exit 1; }
  name="${ARCH}__${method}"
  dir="$RUNS/$name"
  if [[ "$method" == structured_kd && $HAVE_FEATS == 0 ]]; then
    echo ">> $name skipped: needs teacher features (EXPORT_FEATURES=1)"; continue
  fi
  if [[ -f "$dir/train_summary.json" ]]; then
    echo ">> $name already trained, skipping"; DONE_RUNS+=("$dir"); continue
  fi
  args=(--cache-dir "$CACHE" --teacher-masks "$MASKS" --modalities CT MRI --arch "$ARCH" --model-size "$MODEL_SIZE"
        --iters "$ITERS" --batch-size "$BATCH" --val-every "$VAL_EVERY" --workers "$WORKERS" --resume --out-dir "$dir")
  [[ "$EMA" != "0" ]] && args+=(--ema "$EMA")
  [[ "$method" == logit_kd && "$ARCH" =~ ^(resenc_unet|convnext_unet|unet_mhsa|mobile_unet|unetpp)$ ]] && args+=(--deep-supervision)
  [[ "$method" == structured_kd || ( "$method" == cwd && $HAVE_FEATS == 1 ) ]] && args+=(--teacher-features "$FEATS")
  echo ">> $(date '+%F %T') Training $name ($script)  -> $LOGDIR/$name.log"
  start=$(date +%s)
  # shellcheck disable=SC2086
  if python "$script" "${args[@]}" $EXTRA > "$LOGDIR/$name.log" 2>&1; then
    echo ">> $name finished in $(( ($(date +%s) - start) / 60 )) min: $(python -c "import json;d=json.load(open('$dir/train_summary.json'));print(f\"best val {d['best_val_score']:.4f} @ step {d['best_step']}\")")"
    DONE_RUNS+=("$dir")
  else
    echo ">> $name FAILED after $(( ($(date +%s) - start) / 60 )) min - last lines of $LOGDIR/$name.log:"
    tail -n 15 "$LOGDIR/$name.log"
    echo ">> continuing with the next method (re-run this script to resume $name)"
  fi
done

[[ -f "$BASELINE_RUN/best.pt" ]] && DONE_RUNS+=("$BASELINE_RUN")
if [[ ${#DONE_RUNS[@]} -eq 0 ]]; then echo ">> nothing to benchmark"; exit 1; fi

echo ">> $(date '+%F %T') Benchmark (${#DONE_RUNS[@]} runs) -> $OUT"
python benchmark_multimodal.py --cache-dir "$CACHE" --runs "${DONE_RUNS[@]}" --out-dir "$OUT" \
    --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
    --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv 2>&1 | tee "$LOGDIR/benchmark.log"
python analyze_per_plane.py --results "$OUT" 2>&1 | tee -a "$LOGDIR/benchmark.log"
echo ">> $(date '+%F %T') Done: $OUT/BENCHMARK.md, $OUT/PER_PLANE.md, logs in $LOGDIR"
