#!/usr/bin/env bash
# Train the base U-Net DIRECTLY on the CT + MRI data (ground truth only, no teacher, no distillation),
# then benchmark it next to the distilled U-Net to measure what distillation adds.
#
# Everything except the loss matches the distilled student (runs/distill_256/unet_base_kd):
#   same cache and splits, same U-Net (base, 7.76 M params, 2.5D input of 3 slices), both kidneys as one
#   mask, CT + MRI in every batch (50/50, 67% kidney slices), same augmentation, AdamW lr 1e-3, 5% warm-up
#   + cosine, 40 000 iterations at batch 32, bf16, seed 42, same validation and checkpoint format.
#   Loss = BCE + Dice against the ground truth only.
#
#   bash run_scratch_unet.sh                       # train (resumable) + benchmark + paired comparison
#   ITERS=20000 bash run_scratch_unet.sh           # shorter run
#   SEED=43 NAME=unet_scratch_s43 bash run_scratch_unet.sh   # another seed
#   BENCH=0 bash run_scratch_unet.sh               # train only
#
# Long runs: nohup bash run_scratch_unet.sh > /dev/null 2>&1 &   (everything still goes to logs/)
set -euo pipefail
cd "$(dirname "$0")/phase3_distillation"   # the scripts, ../data and runs/ are relative to phase3_distillation/

SIZE="${SIZE:-256}"
CACHE="${CACHE:-../data/multimodal_cache_${SIZE}}"
MODEL_SIZE="${MODEL_SIZE:-base}"
ITERS="${ITERS:-40000}"
BATCH="${BATCH:-32}"
VAL_EVERY="${VAL_EVERY:-2000}"
WORKERS="${WORKERS:-6}"
SEED="${SEED:-42}"
AMP="${AMP:-auto}"
NAME="${NAME:-unet_scratch}"
RUN="${RUN:-runs/scratch_${SIZE}/${NAME}}"
DISTILLED="${DISTILLED:-runs/distill_${SIZE}/unet_base_kd}"     # the distilled U-Net to compare with
OUT="${OUT:-results/scratch_vs_distill_${SIZE}}"
BENCH="${BENCH:-1}"
EXTRA="${EXTRA:-}"                                             # extra flags for train_multimodal.py

LOGDIR="${LOGDIR:-logs/scratch_$(date +%F_%H%M)}"
mkdir -p "$LOGDIR"
exec > >(tee -a "$LOGDIR/run.log") 2>&1
echo ">> $(date '+%F %T') scratch U-Net (no distillation): size=$MODEL_SIZE iters=$ITERS batch=$BATCH seed=$SEED -> $RUN"

[[ -f "$CACHE/index.json" ]] || { echo "No cache at $CACHE (run prepare_multimodal_data.py / run_distillation.sh step 0)"; exit 1; }

if [[ -f "$RUN/train_summary.json" ]]; then
  echo ">> $RUN already trained, skipping training"
else
  start=$(date +%s)
  # shellcheck disable=SC2086
  python train_multimodal.py --cache-dir "$CACHE" --arch unet --model-size "$MODEL_SIZE" \
      --modalities CT MRI --context 1 --iters "$ITERS" --batch-size "$BATCH" --lr 1e-3 --weight-decay 1e-4 \
      --warmup-frac 0.05 --pos-frac 0.67 --val-every "$VAL_EVERY" --val-margin 10 --workers "$WORKERS" \
      --amp "$AMP" --seed "$SEED" --resume --out-dir "$RUN" $EXTRA 2>&1 | tee "$LOGDIR/train.log"
  echo ">> trained in $(( ($(date +%s) - start) / 60 )) min"
fi

# label the run in the benchmark tables (train_multimodal.py writes no display name)
python - "$RUN/config.json" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p))
c.setdefault("display_name", "U-Net (scratch, no distillation)")
c.setdefault("family", "CNN, trained on ground truth only")
json.dump(c, open(p, "w"), indent=1)
PY
python -c "import json;d=json.load(open('$RUN/train_summary.json'));print(f\">> best val {d['best_val_score']:.4f} @ step {d['best_step']}, {d['train_minutes']} train-min\")"

[[ "$BENCH" == "1" ]] || exit 0

RUNS=("$RUN")
[[ -f "$DISTILLED/best.pt" ]] && RUNS+=("$DISTILLED") || echo ">> no distilled run at $DISTILLED; benchmarking the scratch U-Net alone"
echo ">> $(date '+%F %T') Benchmark -> $OUT"
python benchmark_multimodal.py --cache-dir "$CACHE" --runs "${RUNS[@]}" --out-dir "$OUT" \
    --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
    --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv 2>&1 | tee "$LOGDIR/benchmark.log"
python analyze_per_plane.py --results "$OUT" 2>&1 | tee -a "$LOGDIR/benchmark.log"
if [[ -f "$DISTILLED/best.pt" ]]; then
  echo ">> Distillation gain (B = distilled minus A = scratch, same test volumes)"
  python compare_runs.py --results "$OUT" --a "$(basename "$RUN")" --b "$(basename "$DISTILLED")" 2>&1 | tee -a "$LOGDIR/benchmark.log"
fi
echo ">> $(date '+%F %T') Done: $OUT/BENCHMARK.md, $OUT/PER_PLANE.md, logs in $LOGDIR"
