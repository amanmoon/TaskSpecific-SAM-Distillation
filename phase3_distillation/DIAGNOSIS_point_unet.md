# Why the click U-Net stops at CT 0.963 / MRI 0.902, and what changes it

Model analysed: `runs_point/convnext_t_2click_gt` (best click run). Metric: Dice per test volume at
native resolution, oracle centre click per kidney on every kidney slice (`benchmark_click_models.py`),
71 CT + 94 MRI axial test volumes. Every number below was recomputed from the cache files; a CPU
re-run of the model reproduces the reported per-case Dice to within 0.0002.

**Short version.** CT errors are almost all a one-pixel band along the kidney boundary, and the
256 px grid is too coarse for that band: one grid pixel is 2 × 2 native CT pixels. The training
masks are also 3 % too large. Unbiased targets remove that bias but, on their own, add only ~0.001
Dice. The change that can take CT to about 0.98 is training and predicting CT at its native 512 px
(`run_point_v2_ct512.sh`). MRI is limited by its labels; 0.92–0.93 is a realistic aim, not 0.98.

## 1. With the current training masks no model can reach 98 %

Every model is trained against `<case>_msk.npy` on the 256 px grid and scored after mapping its output
back to native resolution. A model that reproduced those masks *perfectly* would score:

| | CT | MRI |
|---|---:|---:|
| Perfect model, current 256 px masks | **0.978** | **0.977** |
| Perfect model, coverage targets (`make_soft_targets.py`) | 0.993 | 0.992 |
| Perfect model, 512 px CT cache (native) | 1.000 | – |
| `convnext_t_2click_gt` | 0.963 | 0.902 |
| SAM2.1-L fine-tuned teacher, GT box (1024 px input) | 0.970 | 0.928 |

Per-case numbers: `results/diagnosis_point_unet/ceiling_per_case.csv`. The validation split gives the
same numbers (CT 0.979 / MRI 0.974).

Why the masks are wrong (`multimodal_seg.data.square_resize`):

1. **They are dilated.** The native mask is area-downsampled and thresholded with `>= 0.5`, so a grid
   pixel that is exactly half kidney counts as kidney. For CT (512 → 256, 2 × 2 blocks) that happens all
   along the boundary. The masks are **2.7 % (CT) / 3.1 % (MRI) larger** than the native ground truth.
   The model learned this faithfully: its predicted volumes are a median 3.1 % (CT) / 3.7 % (MRI) too
   large, and CT precision is 0.951 against recall 0.976.
2. **They are shifted on small MRI slices.** Slices ≤ 256 px are *up*-sampled with torch `nearest`,
   which picks `floor(dst · in / out)` and is up to one pixel off the bilinear (`align_corners=False`)
   grid used for the image. Example: `s1246` (250 × 175 px). The volume is exact (ratio 1.000), but the
   perfect-model Dice is only 0.908 because the mask is shifted against the image.

`make_soft_targets.py` writes, for every cached case, the fraction of each grid pixel covered by
kidney. It uses the native ground truth already in the cache (`*_gt.npz`) and exactly the image's
geometry. Trained with BCE + soft Dice on these fractional targets, a model learns calibrated
partial-volume probabilities, and the benchmark's bilinear + 0.5 threshold then gives unbiased
boundaries. §4 shows what that is worth in practice.

## 2. Where the rest of the error is

**CT** (gap to the ceiling: 0.015). The errors are a thin band along the whole boundary, not failures:
5 % of volumes are below 0.947 and the best is 0.978. Measured as distance to the ground-truth
boundary (`error_distance_test.csv`):

| CT test volumes, native resolution | share of wrong voxels |
|---|---:|
| touching the boundary (≤ 1 px) | **70 %** (49 % extra, 21 % missed) |
| ≤ 2 px | 84 % |
| > 5 px (hilum, vessels, adjacent organs) | 7 % |

Fixing only the 1-pixel band would give CT **0.989**. On its own 256 px grid the model reproduces its
training masks with Dice 0.971, balanced errors (117 k extra / 123 k missed pixels over all CT test
slices), and 78 % of its wrong pixels on the mask boundary (`grid_error_test.csv`). So the model is
accurate to about one grid pixel, and one grid pixel is 2 × 2 native CT pixels. The worst volumes add
errors at the renal hilum (sinus fat, vessels, a dilated pelvis), which the ground truth leaves out
and the model partly includes (`ct_errors.png`).

![CT errors](results/diagnosis_point_unet/ct_errors.png)

**MRI** (gap to the ceiling: 0.075). Only 35 % of the wrong voxels touch the boundary and 26 % are
more than 5 px away (fixing the 1-pixel band would give 0.945). The error is mostly specific cases,
many of them label problems:

| Pattern | Test cases (Dice) | Fixable by the model? |
|---|---|---|
| Very large (polycystic / hydronephrotic) kidneys: the model draws a normal-sized kidney inside | s0015 (0.74), s0644 (0.79): **31 % of all MRI error voxels** | partly: wider zoom augmentation, 2.5D context |
| Annotation convention: ground truth excludes the renal sinus / hilum, the model fills it | s1126 (0.72), s0241 (0.79), s0013 | no (the convention is not visible in the image) |
| Incomplete ground truth: one kidney only partly labelled on several slices | s1080 (0.84) | no |
| Kidney cut by the field of view: 2–9 slices of a pole | 14 volumes with < 10 kidney slices, mean 0.844 (rest: 0.912), e.g. s0429 (0.68), s1175, s0233 | a little |

![MRI failures 1](results/diagnosis_point_unet/mri_failures_1.png)
![MRI failures 2](results/diagnosis_point_unet/mri_failures_2.png)

Other training issues:

* **MRI over-fits.** Validation MRI Dice peaks at 10 k iterations (0.890) and falls to 0.881 by 40 k while
  the training loss keeps dropping (`runs_point/convnext_t_2click_gt/history.csv`). Only the 320
  axially acquired MRI training volumes are used; the 179 coronal / sagittal ones are skipped.
* **Model selection used another metric.** Selection is on per-slice Dice on the cache grid, where a
  20-pixel pole slice counts as much as a 2000-pixel mid slice. It is not the reported per-volume
  native Dice.
* **No 3D context.** The click models see one slice. The prompt-free U-Nets in this repo already use
  three (`--context 1`).
* **Pole pieces were not clicked in training.** Training clicked kidney pieces ≥ 16 px (`--min-area 16`)
  and dropped smaller pieces from the target, while the benchmark oracle clicks every piece ≥ 4 px.

## 3. Post-processing alone is not enough

Swept on the saved test probabilities (indicative only, because it was tuned on test):

| | CT | MRI |
|---|---:|---:|
| raw (threshold 0.5) | 0.9626 | 0.9017 |
| threshold 0.6 | 0.9649 | 0.9023 |
| z-smoothing (0.25 / 0.5 / 0.25 over clicked neighbours) | 0.9635 | 0.9033 |
| z-smoothing + threshold 0.6 | 0.9656 | 0.9029 |

At most +0.003 (`results/diagnosis_point_unet/postprocessing_sweep_test.csv`).

## 4. A check on CPU: the coverage targets remove the bias but barely move Dice

The same short fine-tune of `convnext_t_2click_gt` twice, once on the old masks and once on the
coverage targets: encoder frozen, 250 steps × 8 slices from 52 training volumes, 1-slice input.
Tested on 25 CT + 25 MRI test volumes (`poc_targets_test50.csv`):

| | CT Dice | CT volume ratio | MRI Dice | MRI volume ratio |
|---|---:|---:|---:|---:|
| `convnext_t_2click_gt` | 0.9623 | 1.027 | 0.9188 | 1.046 |
| same, threshold 0.6 | 0.9642 | | 0.9194 | |
| fine-tuned on the old masks | 0.9624 | 1.021 | 0.9185 | 1.037 |
| fine-tuned on coverage targets | 0.9633 | **0.997** | 0.9198 | **1.005** |

The targets do what they should: the volume bias is gone and CT precision equals recall (0.964 /
0.963, against 0.952 / 0.974 on the old masks). But Dice improves by only +0.001, no more than raising
the threshold. With an error band about one grid pixel wide, moving the boundary by half a pixel just
trades extra voxels for missed ones. This was a short decoder-only fine-tune, so a full training run
may gain somewhat more, but the targets are not the lever for 98 %.

**For CT the lever is the grid.** On a 512 px grid (native for all 361 AbdomenCT-1K volumes) there is
no resampling loss, and one grid pixel is one native pixel. Two bounds, from the grid-level error above:

* if the model keeps its current accuracy *in millimetres*, CT Dice ≈ **0.972** (its grid Dice today);
* if it keeps its accuracy *in pixels*, the boundary band halves and CT Dice ≈ **0.983** (the 22 % of
  errors away from the boundary stay).

So 0.98 is within reach for CT, but not guaranteed; the 512 px run decides. Training on 256 px crops
of the 512 px slices keeps the cost per step of the current runs.

## 5. What the new code does

`train_point_prompt_v2.py`:

| Change | Flag (default) | Addresses |
|---|---|---|
| Train on coverage targets (on a native-resolution cache the masks are exact and used directly) | `--targets soft` | §1: removes the +3 % bias |
| 2.5D input: slices z−1, z, z+1 in the encoder's RGB channels | `--context 1` | boundary flicker between slices, MRI |
| Validate with the benchmark's metric (per-volume native Dice), keep the best | always | model selection |
| Train on crops of a larger grid, test on whole slices | `--crop 256` with a 512 px cache | §4: CT boundary band |
| Pixel settings follow the grid size (512 px: click σ 10, side gap 16, smallest clicked piece 16 px) | automatic | same physical click and oracle on any grid |
| Wider zoom augmentation | `--aug-scale 1.35` (was 1.2) | enlarged and small kidneys |
| Click every piece ≥ 4 px (of a 256 px grid), as the oracle does | `--min-area` (was 16) | pole slices |
| Pick TTA / keep-clicked / z-smoothing on the **validation** split | automatic → `config.json "inference"` | inference |
| Optionally train on coronal / sagittal MRI too (val / test stay axial) | `--train-planes axial coronal sagittal` | MRI over-fitting |

Everything else matches `convnext_t_2click_gt`: ConvNeXt-Tiny ImageNet encoder, EMA, AdamW, cosine,
40 k × 32, MRI 60 % of batches, same contrast augmentation. Supporting changes:
`prepare_multimodal_data.py --split-from` builds a cache of another size with exactly the same
train / val / test split; `benchmark_click_models.py` tests each run on the cache of its own grid size
(`--extra-cache-dirs`) with the oracle's smallest clicked piece kept at the same physical size;
`benchmark_click_models.py`, `predict_point_prompt.py` and `demo.py` feed the context slices to 2.5D
runs and apply the chosen z-smoothing. Old runs behave exactly as before.

## 6. Run it

```bash
bash run_point_v2_ct512.sh   # CT at 512 px: cache (once, ~24 GB) + train on 256 px crops + test + benchmark vs the old run
bash run_point_v2.sh         # CT + MRI at 256 px: coverage targets (once) + train + test + benchmark vs the old run
```

Both resume where they stopped and write their logs to `phase3_distillation/logs/`. Suggested order:

1. `run_point_v2_ct512.sh`: the CT experiment. Training steps cost the same as the 256 px runs (≈ 3.5 h
   for 40 k steps on the GPU that trained `convnext_t_2click_gt`); validation and test run on whole
   512 px slices, so add roughly an hour. Building the 512 px cache reads every CT NIfTI once.
2. `run_point_v2.sh`: MRI (and CT at 256 px for comparison). A quicker first check (≈ 1 h):
   `EXTRA="--init-from runs_point/convnext_t_2click_gt" ITERS=10000 NAME=convnext_t_v2_ft bash run_point_v2.sh`.
3. `EXTRA="--train-planes axial coronal sagittal" NAME=convnext_t_v2_allplanes bash run_point_v2.sh`: more MRI patients.
4. If CT at 512 px stops just short of 0.98: `ENCODER=convnext_small NAME=convnext_s_v2_ct512 bash run_point_v2_ct512.sh`.

Step by step, from `phase3_distillation/`:

```bash
python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
    --split-from ../data/multimodal_cache_256/index.json --workers 2
python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_512_ct --modalities CT --crop 256 \
    --out-dir runs_point/convnext_t_v2_ct512
python make_soft_targets.py --cache-dir ../data/multimodal_cache_256 --check
python train_point_prompt_v2.py --cache-dir ../data/multimodal_cache_256 --out-dir runs_point/convnext_t_v2
```

## 7. What to expect

* **CT.** At 256 px, v2 should add little: the check in §4 puts the targets at about +0.001, and the
  2.5D input and model selection are untested, so expect roughly 0.965–0.97. At 512 px the estimate
  is 0.972–0.983. For reference, the KiTS19 winner scored 0.974 kidney Dice
  ([Heller et al.](https://www.frontiersin.org/articles/10.3389/fdgth.2021.797607/pdf)), although that
  task had no clicks and its kidney label includes tumours.
* **MRI.** 98 % is not realistic with TotalSegmentator-MRI labels. Roughly one in six of the 94 test
  volumes is limited by annotation convention, incomplete labels or a kidney cut by the field of
  view, and even the 217 M-parameter SAM2 teacher with a ground-truth box reaches 0.928. For comparison,
  MRSegmentator reports kidney Dice of 0.77 (left) / 0.88 (right) on the TotalSegmentator-MRI test
  data ([Häntze et al.](https://arxiv.org/pdf/2405.06463)). A realistic aim is 0.92–0.93.
  Report the subset with ≥ 10 kidney slices separately (current model: 0.912 there).
