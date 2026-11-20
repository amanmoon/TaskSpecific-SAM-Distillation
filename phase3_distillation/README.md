# Phase 3: Distilling SAM2 into small students

The fine-tuned SAM2.1-Hiera-L teacher from [Phase 2](../phase2_finetune/README.md) (217 M parameters)
is distilled into small segmentation networks. Every student is **one network for CT and MRI
together** (modality-balanced batches, no modality flag) and segments both kidneys.

Two kinds of student are trained:

| Kind | Input | Output | Scripts |
| :--- | :--- | :--- | :--- |
| **Prompt-free** | 2.5D stack of 3 slices (256 × 256), any acquisition plane | kidney mask of the slice, assembled into a 3D volume | `train_distilled_unet.py`, `distill_*.py`, `train_multimodal.py` |
| **Click-prompted** | one axial slice (v2: 3 slices) + one click per kidney (Gaussian heat map) | mask of the clicked kidney(s) | `distill_point_prompt.py`, `train_point_prompt_gt.py`, `train_point_prompt_large.py`, `train_point_prompt_v2.py` |

Run every command **from inside this folder**; default paths point to `../data/` and
`../phase2_finetune/`. The runner scripts in the repository root (`run_*.sh`) change into this
folder themselves.

---

## Folder layout

| Path | What it is |
| :--- | :--- |
| `distillation/` | KD library: SAM2 teacher wrapper (`teacher.py`), target building (`targets.py`), KD losses (`kd.py`), shared training loop (`trainer.py`) |
| `multimodal_seg/` | Data loading and augmentation, model registry (`models/`), losses, metrics, sliding inference; also used by `../demo.py` |
| `runs/` | Prompt-free runs: `distill_256/` (distilled students), `scratch_256/` (no-teacher baseline), `multimodal_pilot_128/` (CPU pilot) |
| `runs_point/` | Click-prompted runs: `unet_2click_kd/`, `unet_2click_gt/`, `convnext_t_2click_gt/`, `convnext_t_v2/` (after `run_point_v2.sh`), `convnext_t_v2_ct512/` (after `run_point_v2_ct512.sh`) |
| `results/` | Benchmarks (`BENCHMARK.md`, `leaderboard.csv`, `per_case.csv`, qualitative figures); `test_all_256/TEST_ALL.md` has every model on one test split |
| `logs/` | Training and test logs written by the runner scripts (git-ignored) |

Each run folder holds `config.json` (all arguments), `history.csv` (validation curve),
`train_summary.json` and, for tested runs, test metrics. The weights `best.pt` / `last.pt` are
git-ignored because of their size.

---

## Prompt-free pipeline

`bash ../run_distillation.sh` runs steps 0–5 end to end and resumes after an interruption. Step by step:

```bash
# 0. shared CT + MRI slice cache (patient-level splits, stratified by modality)
python prepare_multimodal_data.py --size 256 --out ../data/multimodal_cache_256 \
    --ct-test-pool train_0001-train_0050 --mri-test-pool s0001-s0050

# 1. pick the teacher's input normalisation
python check_teacher_outputs.py probe --cache-dir ../data/multimodal_cache_256 \
    --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best --out ../data/teacher_norm.json

# 2. teacher soft masks (logits) for the training split
python export_teacher_masks.py --cache-dir ../data/multimodal_cache_256 \
    --teacher ../phase2_finetune/checkpoints/sam2_ct_mri/best --out ../data/teacher_masks_256 \
    --norm-config ../data/teacher_norm.json
#    (optional) encoder features for feature-level KD: export_teacher_features.py

# 3. QA report of the teacher outputs
python check_teacher_outputs.py report --cache-dir ../data/multimodal_cache_256 \
    --teacher-masks ../data/teacher_masks_256

# 4. distil the student
python train_distilled_unet.py --cache-dir ../data/multimodal_cache_256 \
    --teacher-masks ../data/teacher_masks_256 --out-dir runs/distill_256/unet_base_kd \
    --iters 40000 --batch-size 32

# 5. benchmark on the test split (3D metrics at native resolution)
python benchmark_multimodal.py --cache-dir ../data/multimodal_cache_256 \
    --runs runs/distill_256/unet_base_kd --out-dir results/distill_256

# 6. paired comparison against the scratch U-Net (bootstrap CI + Wilcoxon)
python compare_runs.py --results results/scratch_vs_distill_256 --a unet_scratch --b unet_base_kd
```

### Distillation methods

All methods share `distillation/trainer.py` and differ only in the loss.
`bash ../run_distill_methods.sh` trains and benchmarks them on one student.

| Run suffix | Script | Idea |
| :--- | :--- | :--- |
| `logit_kd` / `unet_base_kd` | `distill_logit_kd.py`, `train_distilled_unet.py` | Pixel-wise KL on temperature-scaled logits + soft Dice to the teacher, plus GT loss |
| `ds_kd` | `distill_ds_kd.py` | Multi-scale KD with deep-supervision heads at 1/2, 1/4, 1/8 resolution |
| `boundary_kd` | `distill_boundary_kd.py` | KD re-weighted towards the kidney boundary and uncertain pixels |
| `hard_kd` | `distill_hard_mining_kd.py` | Pixel OHEM + re-sampling of slices the student gets wrong |
| `cwd` | `distill_cwd.py` | Channel-wise distillation (spatial softmax + KL) |
| `structured_kd` | `distill_structured_kd.py` | Pair-wise affinity KD against SAM2 image embeddings (needs exported features) |

### Student architectures

`bash ../run_distill_experiments.sh` trains the architecture sweep with logit KD.

| Run prefix | Model | Params (M) |
| :--- | :--- | ---: |
| `unet` | U-Net (base) | 7.8 |
| `resenc_unet` | ResEnc U-Net (nnU-Net style) | 15.6 |
| `unet_mhsa` | U-Net + transformer bottleneck | 11.3 |
| `convnext_unet` | ConvNeXt U-Net | 7.6 |
| `mobile_unet` | Mobile U-Net (inverted residuals) | 1.3 |

The earlier CPU pilot (`runs/multimodal_pilot_128/`, `bash ../run_multimodal_benchmark.sh pilot`)
compared U-Net, Attention U-Net, Residual U-Net, UNet++, DeepLabV3+, TransUNet and SegFormer
trained on ground truth only, plus CT-only and MRI-only U-Nets.

The no-teacher baseline (`runs/scratch_256/unet_scratch`) is trained by `bash ../run_scratch_unet.sh`
with exactly the same setup as `unet_base_kd` except the loss.

---

## Click-prompted students

One axial slice plus one click per kidney (up to two). The click is encoded as a Gaussian heat map
next to the image; clicking one kidney segments only that kidney.

| Run | Script | Training signal | Params (M) |
| :--- | :--- | :--- | ---: |
| `runs_point/unet_2click_kd` | `distill_point_prompt.py` | SAM2 teacher masks + ground truth | 7.8 |
| `runs_point/unet_2click_gt` | `train_point_prompt_gt.py` | ground truth only | 7.8 |
| `runs_point/convnext_t_2click_gt` | `train_point_prompt_large.py` | ground truth only, ImageNet ConvNeXt-Tiny encoder, MRI contrast augmentation, EMA | 32.2 |
| `runs_point/convnext_t_v2` | `train_point_prompt_v2.py` | as above + unbiased coverage targets (`make_soft_targets.py`), 2.5D input (3 slices), native 3D Dice model selection | 32.2 |
| `runs_point/convnext_t_v2_ct512` | `train_point_prompt_v2.py --crop 256` | v2, CT only, at native 512 px (trained on 256 px crops of the 512 px cache) | 32.2 |

Why v2 exists: the 256 px training masks are dilated by ~3 % and, on small MRI slices, shifted against
the image, which caps any model trained on them at CT 0.978 / MRI 0.977 Dice. Most CT errors are a
one-pixel band along the kidney boundary, and one 256 px grid pixel is 2 × 2 native CT pixels, so CT is
also trained at its native 512 px. The full analysis is in [`DIAGNOSIS_point_unet.md`](DIAGNOSIS_point_unet.md).
Result: CT Dice 0.963 → **0.973** on the test set (see Headline results).
`bash ../run_point_v2_ct512.sh` (CT, 512 px) and `bash ../run_point_v2.sh` (CT + MRI, 256 px) each run
cache / targets + training + test + benchmark.

```bash
# CT at 512 px: a cache with exactly the split of the 256 px one (~24 GB), then train on 256 px crops
python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
    --split-from ../data/multimodal_cache_256/index.json --workers 2
python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_512_ct --modalities CT --crop 256 \
    --out-dir runs_point/convnext_t_v2_ct512

# CT + MRI at 256 px
python make_soft_targets.py --cache-dir ../data/multimodal_cache_256 --check     # once
python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_256 \
    --out-dir runs_point/convnext_t_v2 --iters 40000 --batch-size 32

python train_point_prompt_large.py --cache-dir ../data/multimodal_cache_256 \
    --out-dir runs_point/convnext_t_2click_gt --iters 40000 --batch-size 32

# segment one axial slice from one click per kidney (voxel indices I J K)
python predict_point_prompt.py --run runs_point/convnext_t_2click_gt --modality MRI --input scan.nii.gz \
    --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png

# 3D test with oracle clicks on every kidney slice of the axial test volumes
python benchmark_click_models.py --help
```

---

## Testing and reports

| Script | What it does |
| :--- | :--- |
| `benchmark_multimodal.py` | Tests prompt-free runs: Dice, IoU, precision, recall, HD95, ASSD per volume, with and without keeping the two largest components |
| `analyze_per_plane.py` | Splits benchmark results by modality and slice plane (axial / coronal / sagittal) |
| `compare_runs.py` | Paired comparison of two runs on the same volumes (bootstrap CI, Wilcoxon) |
| `benchmark_click_models.py` | 3D test of the click students with centre or random oracle clicks |
| `report_test_all.py` | Combines prompt-free, click and SAM2 results into `results/test_all_256/TEST_ALL.md` |
| `plot_benchmark.py` | Dice bar charts and validation curves for a benchmark folder |
| `predict_nifti.py` | Runs a prompt-free run on any CT / MRI NIfTI file |

`bash ../run_test_all.sh` (from anywhere) tests every model on the same split and writes
[`results/test_all_256/TEST_ALL.md`](results/test_all_256/TEST_ALL.md).

### Headline results

| Model | Needs at inference | CT Dice | MRI Dice |
| :--- | :--- | ---: | ---: |
| Click U-Net v2, ConvNeXt-Tiny, CT at 512 px (`convnext_t_v2_ct512`) | 1 click per kidney | **0.973** | – (CT only) |
| Click U-Net, ConvNeXt-Tiny (`convnext_t_2click_gt`) | 1 click per kidney | 0.963 | 0.902 |
| Click U-Net, distilled (`unet_2click_kd`) | 1 click per kidney | 0.956 | 0.880 |
| ResEnc U-Net, logit KD (best prompt-free) | image only | 0.956 | 0.852 |
| U-Net, logit KD | image only | 0.953 | 0.850 |
| U-Net, scratch (no distillation) | image only | 0.951 | 0.846 |

71 CT and 94 MRI axially acquired test volumes, native resolution. `convnext_t_v2_ct512` vs
`convnext_t_2click_gt` on the same 71 CT volumes: Dice 0.9733 (95% CI 0.970–0.976) vs 0.9628,
+0.0105 (+0.0082 to +0.0126, Wilcoxon p < 0.0001, better on 53 / worse on 1); precision 0.951 → 0.971
at unchanged recall 0.977; HD95 1.92 → 1.70 mm; random clicks 0.9726
([`results/click_v2_ct512/BENCHMARK.md`](results/click_v2_ct512/BENCHMARK.md)). The full tables, per-plane
results and the caveats are in [`TEST_ALL.md`](results/test_all_256/TEST_ALL.md) and the
[main README](../README.md#test-results-all-models).
