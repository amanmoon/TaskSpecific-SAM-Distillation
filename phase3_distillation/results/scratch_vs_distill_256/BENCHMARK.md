# Multi-modal kidney segmentation benchmark (test split)

Cache: `data/multimodal_cache_256` · device: cuda · threshold 0.5

Each model is a **single network trained on CT and MRI together** and segments both kidneys at once (no prompts). Metrics are computed per 3D volume at native resolution, then averaged.

## Leaderboard (mean of CT and MRI Dice)

| # | Model | Family | Params (M) | GFLOPs/slice | CT Dice | MRI Dice | Mean Dice | CT HD95 (mm) | MRI HD95 (mm) | CT Dice +PP | MRI Dice +PP |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | U-Net (SAM2-distilled, logit KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.940 ± 0.123 | 0.784 ± 0.209 | **0.862** | 7.4 | 33.2 | 0.940 | 0.791 |
| 2 | U-Net (scratch, no distillation) | CNN, trained on ground truth only | 7.76 | 12.07 | 0.938 ± 0.125 | 0.771 ± 0.229 | **0.854** | 5.6 | 32.3 | 0.939 | 0.774 |

*+PP: keep the two largest 3D connected components. HD95 is averaged over cases with a non-empty prediction. `ref` = SAM2 oracle-prompted reference (not ranked).*

## CT test set (n = 72)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (SAM2-distilled, logit KD) | 0.940 | 0.91–0.96 | 0.963 | 0.901 | 0.941 | 0.945 | 7.4 | 1.61 | 0.11 |
| U-Net (scratch, no distillation) | 0.938 | 0.91–0.96 | 0.961 | 0.898 | 0.927 | 0.954 | 5.6 | 1.98 | 0.11 |

## MRI test set (n = 142)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (SAM2-distilled, logit KD) | 0.784 | 0.75–0.82 | 0.863 | 0.683 | 0.805 | 0.806 | 33.2 | 6.34 | 0.14 |
| U-Net (scratch, no distillation) | 0.771 | 0.73–0.81 | 0.861 | 0.671 | 0.810 | 0.787 | 32.3 | 7.76 | 0.14 |

*95% CI: percentile bootstrap over test cases. Overlapping intervals mean the ranking between those models is not resolved by this test set.*
