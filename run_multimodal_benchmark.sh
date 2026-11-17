#!/usr/bin/env bash
# Train every architecture as ONE multi-modal (CT + MRI) kidney segmentation model, then benchmark them.
#
# Usage:
#   bash run_multimodal_benchmark.sh full     # GPU: 256 px, base widths, long schedule (default)
#   bash run_multimodal_benchmark.sh pilot    # CPU: 128 px, small widths, short schedule (what was run in the cloud pilot)
#
# Interrupted runs resume from their last validation checkpoint; finished runs are skipped.
# Override anything with env vars, e.g.  ITERS=60000 BATCH=48 ARCHS="unet transunet" bash run_multimodal_benchmark.sh full
set -euo pipefail
cd "$(dirname "$0")/phase3_distillation"   # the scripts, ../data and runs/ are relative to phase3_distillation/

MODE="${1:-full}"
if [[ "$MODE" == "pilot" ]]; then
  SIZE="${SIZE:-128}"; MODEL_SIZE="${MODEL_SIZE:-small}"; ITERS="${ITERS:-1500}"; BATCH="${BATCH:-16}"
  VAL_EVERY="${VAL_EVERY:-300}"; WORKERS="${WORKERS:-0}"; THREADS="${THREADS:-2}"
  PREP_ARGS="${PREP_ARGS:---ct-ids train_0001-train_0130 --test-per-modality 20 --val-per-modality 6 --ct-test-pool train_0001-train_0050 --mri-test-pool s0001-s0050}"
else
  SIZE="${SIZE:-256}"; MODEL_SIZE="${MODEL_SIZE:-base}"; ITERS="${ITERS:-40000}"; BATCH="${BATCH:-32}"
  VAL_EVERY="${VAL_EVERY:-2000}"; WORKERS="${WORKERS:-6}"; THREADS="${THREADS:-}"
  PREP_ARGS="${PREP_ARGS:---test-frac 0.2 --val-frac 0.1 --ct-test-pool train_0001-train_0050 --mri-test-pool s0001-s0050}"
fi
ARCHS="${ARCHS:-unet attention_unet resunet unetpp deeplabv3plus transunet segformer unet3d}"
BASELINES="${BASELINES:-1}"   # also train single-modality U-Nets (CT-only / MRI-only) for comparison
TAG="${SIZE}"; [[ "$MODE" == "pilot" ]] && TAG="pilot_${SIZE}"
CACHE="${CACHE:-../data/multimodal_cache_${SIZE}}"
RUNS="${RUNS:-runs/multimodal_${TAG}}"
OUT="${OUT:-results/multimodal_${TAG}}"
THREAD_ARG=""; [[ -n "$THREADS" ]] && THREAD_ARG="--threads $THREADS"

if [[ ! -f "$CACHE/index.json" ]]; then
  echo ">> Building cache $CACHE"
  # shellcheck disable=SC2086
  python prepare_multimodal_data.py --data-root ../data --size "$SIZE" --out "$CACHE" $PREP_ARGS
fi

for arch in $ARCHS; do
  if [[ -f "$RUNS/$arch/train_summary.json" ]]; then echo ">> $arch already trained, skipping"; continue; fi
  bs="$BATCH"; extra=""
  if [[ "$arch" == "unet3d" ]]; then bs=$(( BATCH / 8 > 1 ? BATCH / 8 : 2 )); extra="--patch-depth 32"; fi
  echo ">> Training $arch"
  # shellcheck disable=SC2086
  python train_multimodal.py --cache-dir "$CACHE" --arch "$arch" --model-size "$MODEL_SIZE" --iters "$ITERS" \
      --batch-size "$bs" --val-every "$VAL_EVERY" --workers "$WORKERS" $THREAD_ARG $extra --resume --out-dir "$RUNS/$arch"
done

if [[ "$BASELINES" == "1" ]]; then
  for mod in CT MRI; do
    name="unet_${mod,,}_only"
    if [[ -f "$RUNS/$name/train_summary.json" ]]; then continue; fi
    echo ">> Training single-modality baseline $name"
    # shellcheck disable=SC2086
    python train_multimodal.py --cache-dir "$CACHE" --arch unet --model-size "$MODEL_SIZE" --modalities "$mod" \
        --iters "$ITERS" --batch-size "$BATCH" --val-every "$VAL_EVERY" --workers "$WORKERS" $THREAD_ARG --resume --out-dir "$RUNS/$name"
  done
fi

echo ">> Benchmarking"
# shellcheck disable=SC2086
python benchmark_multimodal.py --cache-dir "$CACHE" --runs-root "$RUNS" --out-dir "$OUT" $THREAD_ARG \
    --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
    --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv
python plot_benchmark.py --bench-dir "$OUT" --runs-root "$RUNS"
echo ">> Done: $OUT/BENCHMARK.md"
