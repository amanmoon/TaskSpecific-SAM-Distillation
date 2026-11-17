#!/usr/bin/env bash
# SAM2 (fine-tuned teacher) -> small multi-modal U-Net (student), end to end.
#
#   0. prepare_multimodal_data.py   shared CT + MRI slice cache            (skipped if it exists)
#   1. check_teacher_outputs.py probe  pick the teacher's input normalisation (skipped if done)
#   2. export_teacher_masks.py      teacher soft masks for the train (+val) split
#   3. export_teacher_features.py   teacher encoder features               (only if FEATURES=1)
#   4. check_teacher_outputs.py report  QA report + previews
#   5. train_distilled_unet.py      student U-Net on CT + MRI
#   6. benchmark_multimodal.py      distilled student(s) vs. scratch U-Net (if trained) on the test split
#
# Usage:
#   bash run_distillation.sh
#   FEATURES=1 ITERS=60000 bash run_distillation.sh          # also feature distillation
#   MODEL_SIZE=small bash run_distillation.sh                 # 1.9 M-parameter student
# Every step resumes / skips finished work, so the script can simply be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/phase3_distillation"   # the scripts, ../data and runs/ are relative to phase3_distillation/

SIZE="${SIZE:-256}"
CACHE="${CACHE:-../data/multimodal_cache_${SIZE}}"
TEACHER="${TEACHER:-../phase2_finetune/checkpoints/sam2_ct_mri/best}"
SOURCE="${SOURCE:-raw}"                       # raw: teacher reads the NIfTI files; cache: upsampled cache slices
NORM="${NORM:-../data/teacher_norm.json}"
MASKS="${MASKS:-../data/teacher_masks_${SIZE}}"
FEATS="${FEATS:-../data/teacher_features_${SIZE}}"
FEATURES="${FEATURES:-0}"
MODEL_SIZE="${MODEL_SIZE:-base}"
ITERS="${ITERS:-40000}"
BATCH="${BATCH:-32}"
VAL_EVERY="${VAL_EVERY:-2000}"
WORKERS="${WORKERS:-6}"
TEACHER_BATCH="${TEACHER_BATCH:-8}"
RUNS="${RUNS:-runs/distill_${SIZE}}"
OUT="${OUT:-results/distill_${SIZE}}"
SCRATCH_RUN="${SCRATCH_RUN:-runs/multimodal_${SIZE}/unet}"   # scratch-trained U-Net for comparison, if present
PREP_ARGS="${PREP_ARGS:---test-frac 0.2 --val-frac 0.1 --ct-test-pool train_0001-train_0050 --mri-test-pool s0001-s0050}"

if [[ ! -d "$TEACHER" ]]; then echo "Teacher checkpoint $TEACHER not found"; exit 1; fi

if [[ ! -f "$CACHE/index.json" ]]; then
  echo ">> [0] Building cache $CACHE"
  # shellcheck disable=SC2086
  python prepare_multimodal_data.py --data-root ../data --size "$SIZE" --out "$CACHE" $PREP_ARGS
fi

if [[ "$SOURCE" == "raw" && ! -f "$NORM" ]]; then
  echo ">> [1] Probing teacher input normalisation -> $NORM"
  python check_teacher_outputs.py probe --cache-dir "$CACHE" --teacher "$TEACHER" --out "$NORM"
fi
NORM_ARG=""; [[ "$SOURCE" == "raw" ]] && NORM_ARG="--norm-config $NORM"

echo ">> [2] Teacher soft masks -> $MASKS"
# shellcheck disable=SC2086
python export_teacher_masks.py --cache-dir "$CACHE" --teacher "$TEACHER" --out "$MASKS" --source "$SOURCE" \
    $NORM_ARG --splits train val --batch-size "$TEACHER_BATCH"

FEAT_ARG=""
if [[ "$FEATURES" == "1" ]]; then
  echo ">> [3] Teacher encoder features -> $FEATS"
  # shellcheck disable=SC2086
  python export_teacher_features.py --cache-dir "$CACHE" --teacher "$TEACHER" --out "$FEATS" --source "$SOURCE" \
      $NORM_ARG --batch-size "$TEACHER_BATCH"
  FEAT_ARG="--teacher-features $FEATS"
fi

echo ">> [4] QA report"
# shellcheck disable=SC2086
python check_teacher_outputs.py report --cache-dir "$CACHE" --teacher-masks "$MASKS" $FEAT_ARG

NAME="unet_${MODEL_SIZE}_kd"; [[ "$FEATURES" == "1" ]] && NAME="${NAME}_feat"
if [[ -f "$RUNS/$NAME/train_summary.json" ]]; then
  echo ">> [5] $RUNS/$NAME already trained, skipping"
else
  echo ">> [5] Training student $RUNS/$NAME"
  # shellcheck disable=SC2086
  python train_distilled_unet.py --cache-dir "$CACHE" --teacher-masks "$MASKS" $FEAT_ARG --arch unet \
      --model-size "$MODEL_SIZE" --iters "$ITERS" --batch-size "$BATCH" --val-every "$VAL_EVERY" \
      --workers "$WORKERS" --resume --out-dir "$RUNS/$NAME"
fi

echo ">> [6] Benchmark"
BENCH_RUNS=("$RUNS"/*/)
[[ -f "$SCRATCH_RUN/best.pt" ]] && BENCH_RUNS+=("$SCRATCH_RUN")
python benchmark_multimodal.py --cache-dir "$CACHE" --runs "${BENCH_RUNS[@]}" --out-dir "$OUT" \
    --sam2-ct-csv ../phase1_benchmark/results/CT/sam2_results_seprate_box/benchmark_results.csv \
    --sam2-mri-csv ../phase1_benchmark/results/MRI/sam2_results_seprate_box/benchmark_results.csv
echo ">> Done: $OUT/BENCHMARK.md"
