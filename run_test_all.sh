#!/usr/bin/env bash
# Test every model on the Phase 3 test split and write one combined report.
#
#   1. prompt-free students (benchmark_multimodal.py, the report's protocol): the four students that
#      were only scored on validation (ResEnc U-Net, U-Net + transformer bottleneck, ConvNeXt U-Net,
#      Mobile U-Net stopped at 14 000 iterations) plus the already-tested U-Nets as references
#      (their earlier per-volume results are reused, not recomputed); per-plane table and paired
#      tests of every new student against the Phase 3 U-Net
#   2. click-prompted students (benchmark_click_models.py): unet_2click_kd, unet_2click_gt,
#      convnext_t_2click_gt - oracle click per kidney on every kidney slice, 3D Dice at native
#      resolution; centre and random clicks; distillation and architecture comparisons
#   3. SAM2 on the same full test split (phase2_finetune/): teacher with a box per kidney (earlier
#      teacher test covered 50 MRI scans), teacher with 1 point per kidney, zero-shot SAM2.1-L with a
#      box and with 1 point per kidney (both "still open" in the report; zero-shot downloads
#      facebook/sam2.1-hiera-large once)
#   4. report_test_all.py -> phase3_distillation/results/test_all_256/TEST_ALL.md
#
# Usage (from the repository root):
#   bash run_test_all.sh
#   SKIP_SAM2=1 bash run_test_all.sh          # students only (SAM2 needs ~10-20 min per run on an 8 GB GPU)
#   SAM2_ARGS="--axial-only" bash run_test_all.sh   # SAM2 on the axial volumes only (enough for table 2)
# Each step is restart-safe: finished per-run results are reused unless the checkpoint is newer.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
P3="$ROOT/phase3_distillation"
P2="$ROOT/phase2_finetune"
CACHE="$ROOT/data/multimodal_cache_256"
OUT="$P3/results/test_all_256"
SKIP_STUDENTS="${SKIP_STUDENTS:-0}"
SKIP_CLICK="${SKIP_CLICK:-0}"
SKIP_SAM2="${SKIP_SAM2:-0}"
SAM2_ARGS="${SAM2_ARGS:-}"
TEACHER="${TEACHER:-$P2/checkpoints/sam2_ct_mri/best}"
ZEROSHOT="${ZEROSHOT:-facebook/sam2.1-hiera-large}"
LOGDIR="$P3/logs/test_all_$(date +%Y-%m-%d_%H%M)"
mkdir -p "$OUT" "$LOGDIR"
echo "logs: $LOGDIR"

NEW_STUDENTS=(resenc_unet__logit_kd unet_mhsa__logit_kd convnext_unet__logit_kd mobile_unet__logit_kd)
REF_STUDENTS=(distill_256/unet_base_kd scratch_256/unet_scratch distill_256/unet__cwd distill_256/unet__hard_kd
              distill_256/unet__boundary_kd distill_256/unet__ds_kd)
CLICK_RUNS=(unet_2click_kd unet_2click_gt convnext_t_2click_gt)

cd "$P3"

# ---- 1. prompt-free students ----------------------------------------------------------------
if [ "$SKIP_STUDENTS" != "1" ]; then
  mkdir -p "$OUT/prompt_free/per_run"
  # reuse the per-volume test results computed for the report (same checkpoints, same protocol)
  for f in results/distill_256_methods/per_run/*.csv results/scratch_vs_distill_256/per_run/unet_scratch.csv; do
    [ -f "$f" ] && [ ! -f "$OUT/prompt_free/per_run/$(basename "$f")" ] && cp "$f" "$OUT/prompt_free/per_run/"
  done
  RUNS=()
  for r in "${REF_STUDENTS[@]}"; do [ -f "runs/$r/best.pt" ] && RUNS+=("runs/$r"); done
  for r in "${NEW_STUDENTS[@]}"; do
    if [ -f "runs/distill_256/$r/best.pt" ]; then RUNS+=("runs/distill_256/$r"); else echo "missing runs/distill_256/$r"; fi
  done
  echo "== 1. prompt-free students: ${#RUNS[@]} runs"
  python benchmark_multimodal.py --cache-dir "$CACHE" --runs "${RUNS[@]}" --out-dir "$OUT/prompt_free" \
    2>&1 | tee "$LOGDIR/prompt_free.log"
  python analyze_per_plane.py --results "$OUT/prompt_free" 2>&1 | tee -a "$LOGDIR/prompt_free.log"
  for r in "${NEW_STUDENTS[@]}"; do
    [ -f "runs/distill_256/$r/best.pt" ] && python compare_runs.py --results "$OUT/prompt_free" --a unet_base_kd --b "$r" \
      2>&1 | tee -a "$LOGDIR/prompt_free.log"
  done
fi

# ---- 2. click-prompted students -------------------------------------------------------------
if [ "$SKIP_CLICK" != "1" ]; then
  RUNS=()
  for r in "${CLICK_RUNS[@]}"; do
    if [ -f "runs_point/$r/best.pt" ]; then RUNS+=("runs_point/$r"); else echo "missing runs_point/$r"; fi
  done
  echo "== 2. click-prompted students: ${#RUNS[@]} runs"
  python benchmark_click_models.py --cache-dir "$CACHE" --runs "${RUNS[@]}" --clicks centre random \
    --variants default raw --out-dir "$OUT/click" \
    --compare unet_2click_gt:unet_2click_kd unet_2click_gt:convnext_t_2click_gt unet_2click_kd:convnext_t_2click_gt \
              convnext_t_2click_gt__raw:convnext_t_2click_gt unet_2click_kd:unet_2click_kd__random \
              convnext_t_2click_gt:convnext_t_2click_gt__random \
    2>&1 | tee "$LOGDIR/click.log"
fi

# ---- 3. SAM2 ------------------------------------------------------------------------------------
if [ "$SKIP_SAM2" != "1" ]; then
  cd "$P2"
  echo "== 3. SAM2 teacher ($TEACHER) and zero-shot ($ZEROSHOT)"
  for spec in "box|$TEACHER|sam2_teacher_box|" "point|$TEACHER|sam2_teacher_1point|" \
              "box|$ZEROSHOT|sam2_zeroshot_box|" "point|$ZEROSHOT|sam2_zeroshot_1point|--multimask"; do
    IFS='|' read -r kind ck name extra <<< "$spec"
    if [ -f "$OUT/$name/summary.json" ]; then echo "   $name: done, skipping (delete $OUT/$name to redo)"; continue; fi
    echo "   $name"
    if [ "$kind" = "box" ]; then
      # test_sam2.py has no --axial-only; with SAM2_ARGS=--axial-only pass the axial case ids instead
      CASE_ARGS=()
      if [[ " $SAM2_ARGS " == *" --axial-only "* ]]; then
        mapfile -t CASES < <(python -c "import json,sys; print('\n'.join(c['case_id'] for c in json.load(open(sys.argv[1]))['cases'] if c['split']=='test' and c['axis']==2))" "$CACHE/index.json")
        CASE_ARGS=(--cases "${CASES[@]}")
      fi
      # shellcheck disable=SC2086
      python test_sam2.py --checkpoint "$ck" --cache-dir "$CACHE" --out "$OUT/$name" "${CASE_ARGS[@]}" \
        ${SAM2_ARGS//--axial-only/} 2>&1 | tee "$LOGDIR/$name.log"
    else
      # shellcheck disable=SC2086
      python test_sam2_points.py --checkpoint "$ck" --cache-dir "$CACHE" --out "$OUT/$name" $extra $SAM2_ARGS \
        2>&1 | tee "$LOGDIR/$name.log"
    fi
  done
  cd "$P3"
fi

# ---- 4. combined report -------------------------------------------------------------------------
echo "== 4. report"
# runs whose training did not finish are tested from their best checkpoint so far; say so in the report
NOTES=()
for r in "${NEW_STUDENTS[@]/#/runs/distill_256/}" "${CLICK_RUNS[@]/#/runs_point/}"; do
  if [ -f "$r/best.pt" ] && [ ! -f "$r/train_summary.json" ]; then
    step=$(python -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True).get('step', '?'))" "$r/best.pt")
    NOTES+=(--note "\`$(basename "$r")\`: training did not finish (no train_summary.json); tested best.pt from step $step.")
  fi
done
python report_test_all.py --out "$OUT" --prompt-free "$OUT/prompt_free" --click "$OUT/click" \
  --sam2 "sam2_teacher_box=$OUT/sam2_teacher_box" "sam2_teacher_1point=$OUT/sam2_teacher_1point" \
         "sam2_zeroshot_box=$OUT/sam2_zeroshot_box" "sam2_zeroshot_1point=$OUT/sam2_zeroshot_1point" \
  --new "${NEW_STUDENTS[@]}" "${CLICK_RUNS[@]}" sam2_teacher_1point sam2_zeroshot_box sam2_zeroshot_1point \
  --compare unet_base_kd:resenc_unet__logit_kd unet_base_kd:unet_mhsa__logit_kd \
            unet_base_kd:convnext_unet__logit_kd unet_base_kd:mobile_unet__logit_kd \
            unet_scratch:unet_base_kd unet_base_kd:unet_2click_kd \
            unet_2click_gt:unet_2click_kd unet_2click_gt:convnext_t_2click_gt \
            sam2_teacher_1point:unet_2click_kd sam2_teacher_1point:convnext_t_2click_gt \
            sam2_teacher_box:sam2_teacher_1point sam2_zeroshot_1point:sam2_teacher_1point \
            sam2_zeroshot_box:sam2_teacher_box \
  "${NOTES[@]}" 2>&1 | tee "$LOGDIR/report.log"
echo "done: $OUT/TEST_ALL.md"
