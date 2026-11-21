# Phase 3: Distilling SAM2 into small students

The fine-tuned SAM2.1-Hiera-L teacher from [Phase 2](../phase2_finetune/README.md) (217 M parameters)
is distilled into small segmentation networks. Every student is **one network for CT and MRI
together** and segments both kidneys.

| Kind | Input | Output | Scripts |
| :--- | :--- | :--- | :--- |
| **Prompt-free** | 2.5D stack of 3 slices (256 × 256), any acquisition plane | kidney mask of the slice, assembled into a 3D volume | `train_distilled_unet.py`, `distill_*.py`, `train_multimodal.py` |
| **Click-prompted** | an axial slice (v2 / v3: with its neighbours) + one click per kidney; `v3_corr` also takes correction clicks | mask of the clicked kidney(s) | `train_point_prompt_v3.py` (latest), `train_point_prompt_v2.py`, `train_point_prompt_large.py`, `train_point_prompt_gt.py`, `distill_point_prompt.py` |

Run every command **from inside this folder**; default paths point to `../data/` and
`../phase2_finetune/`. The runner scripts in the repository root (`run_*.sh`) change into this folder
themselves. Test results of every model: [main README](../README.md#test-results).

---

## Folder layout

| Path | What it is |
| :--- | :--- |
| `distillation/` | KD library: SAM2 teacher wrapper (`teacher.py`), target building (`targets.py`), KD losses (`kd.py`), shared training loop (`trainer.py`) |
| `multimodal_seg/` | Data loading and augmentation, model registry (`models/`), losses, metrics, sliding inference; also used by `../demo.py` |
| `runs/` | Prompt-free runs: `distill_256/` (distilled students), `scratch_256/` (no-teacher baseline), `multimodal_pilot_128/` (CPU pilot) |
| `runs_point/` | Click-prompted runs (see [Click-prompted students](#click-prompted-students)) |
| `results/` | Benchmarks (tables, per-case CSVs, figures): prompt-free `distill_256/`, `distill_256_methods/`, `scratch_vs_distill_256/`; click `click_v2_256/`, `click_v2_ct512/`, `click_v3/RESULTS.md`; every model up to `convnext_t_2click_gt` in `test_all_256/TEST_ALL.md`; analyses `diagnosis_point_unet/`, `click_v3_cpu_check/` |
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

The no-teacher baseline (`runs/scratch_256/unet_scratch`) is trained by `bash ../run_scratch_unet.sh`
with exactly the same setup as `unet_base_kd` except the loss. The earlier CPU pilot
(`runs/multimodal_pilot_128/`, `bash ../run_multimodal_benchmark.sh pilot`) compared U-Net, Attention
U-Net, Residual U-Net, UNet++, DeepLabV3+, TransUNet and SegFormer trained on ground truth only, plus
CT-only and MRI-only U-Nets.

---

## Click-prompted students

The click is a Gaussian heat map next to the image; clicking one kidney segments only that kidney.
Test Dice on the 71 CT and 94 MRI axial test volumes, with one oracle click per kidney on every kidney
slice:

| Run (`runs_point/`) | Script | What it adds | Params (M) | CT Dice | MRI Dice |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `unet_2click_kd` | `distill_point_prompt.py` | U-Net trained on SAM2 teacher masks + ground truth | 7.8 | 0.956 | 0.880 |
| `unet_2click_gt` | `train_point_prompt_gt.py` | the same U-Net, ground truth only | 7.8 | 0.958 | 0.892 |
| `convnext_t_2click_gt` | `train_point_prompt_large.py` | ImageNet ConvNeXt-Tiny encoder, MRI contrast augmentation, EMA | 32.2 | 0.963 | 0.902 |
| `convnext_t_v2` | `train_point_prompt_v2.py` | unbiased coverage targets, 3 slices in, model selection on native 3D Dice | 32.2 | 0.965 | 0.906 |
| `convnext_t_v2_ct512` | `train_point_prompt_v2.py --crop 256` | CT only, read at its native 512 px | 32.2 | 0.973 | – |
| `v3_base` | `train_point_prompt_v3.py` | one model with CT at 512 px and MRI at 256 px | 32.2 | 0.971 | 0.906 |
| **`v3_corr`** | `train_point_prompt_v3.py --prompt corrective` | + positive / negative correction clicks | 32.3 | 0.972 | 0.903 |
| **`v3_corr`**, up to 3 correction clicks per slice | | | | **0.974** | **0.933** |

* **v2:** the 256 px training masks were 3 % too large, and the 256 px grid is too coarse for CT
  boundaries; see [`DIAGNOSIS_point_unet.md`](DIAGNOSIS_point_unet.md).
* **v3:** the other MRI experiments (more MRI patients, 5 slices, boundary loss, Swin-T encoder) did not
  improve one-click MRI; correction clicks did. See [`MRI_v3.md`](MRI_v3.md) and
  [`results/click_v3/RESULTS.md`](results/click_v3/RESULTS.md).
* **v3 options**, each behind a flag of `train_point_prompt_v3.py`: `--prompt corrective`;
  `--encoder` `convnext_tiny` / `convnext_small` / `convnext_base` / `swin_t` / `swin_s` / `swin_v2_t` /
  `resnet34` / `resnet50`; `--loss` `bce_dice` / `focal_dice` / `bce_dice_boundary` / `bce_lovasz`;
  `--deep-supervision`; `--context 2` (5 slices); `--train-planes axial coronal sagittal`; and an MRI
  cache of another size via `--mri-cache`.

```bash
# v3 experiment queue (builds the 512 px CT cache if needed), then results/click_v3/RESULTS.md
bash ../run_point_v3_experiments.sh                                   # base corr allplanes ctx2 boundary swin
EXPS="corr" bash ../run_point_v3_experiments.sh                       # one experiment

# one v3 run by hand
python train_point_prompt_v3.py --ct-cache ../data/multimodal_cache_512_ct --mri-cache ../data/multimodal_cache_256 \
    --prompt corrective --out-dir runs_point/v3_corr

# the 512 px CT cache, with exactly the split of the 256 px one (about 24 GB)
python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
    --split-from ../data/multimodal_cache_256/index.json --workers 2

# v2: bash ../run_point_v2.sh (CT + MRI at 256 px), bash ../run_point_v2_ct512.sh (CT at 512 px)

# segment one axial slice: --voxel I J K per kidney; for v3_corr add --voxel / --neg-voxel to correct
python predict_point_prompt.py --run runs_point/v3_corr --modality MRI --input scan.nii.gz \
    --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png

# 3D test with oracle clicks, HD95 / ASSD and paired tests (each run on its own grid)
python benchmark_click_models.py --cache-dir ../data/multimodal_cache_256 \
    --runs runs_point/convnext_t_v2 runs_point/v3_corr --out-dir results/click_v3_bench \
    --compare convnext_t_v2:v3_corr
```

---

## Testing and reports

| Script | What it does |
| :--- | :--- |
| `benchmark_multimodal.py` | Tests prompt-free runs: Dice, IoU, precision, recall, HD95, ASSD per volume, with and without keeping the two largest components |
| `analyze_per_plane.py` | Splits benchmark results by modality and slice plane (axial / coronal / sagittal) |
| `compare_runs.py` | Paired comparison of two runs on the same volumes (bootstrap CI, Wilcoxon) |
| `benchmark_click_models.py` | 3D test of the click students with centre or random oracle clicks |
| `summarize_click_runs.py` | One table of click runs, with Dice after 1–3 correction clicks (`results/click_v3/RESULTS.md`) |
| `ensemble_click_runs.py` | Averages finished click runs into one model and tests it |
| `report_test_all.py` | Combines prompt-free, click and SAM2 results into `results/test_all_256/TEST_ALL.md` |
| `plot_benchmark.py` | Dice bar charts and validation curves for a benchmark folder |
| `predict_nifti.py` | Runs a prompt-free run on any CT / MRI NIfTI file |

`bash ../run_test_all.sh` (from anywhere) tests the prompt-free students, the click students up to
`convnext_t_2click_gt` and SAM2 on the same split, and writes
[`results/test_all_256/TEST_ALL.md`](results/test_all_256/TEST_ALL.md). v2 and v3 runs test themselves
at the end of training (`test_metrics.json`, `test_per_case.csv`).
