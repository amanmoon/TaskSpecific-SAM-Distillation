# Multi-modal kidney segmentation benchmark (test split)

Cache: `data/multimodal_cache_256` · device: cuda · threshold 0.5

Each model is a **single network trained on CT and MRI together** and segments both kidneys at once (no prompts). Metrics are computed per 3D volume at native resolution, then averaged.

## Leaderboard (mean of CT and MRI Dice)

| # | Model | Family | Params (M) | GFLOPs/slice | CT Dice | MRI Dice | Mean Dice | CT HD95 (mm) | MRI HD95 (mm) | CT Dice +PP | MRI Dice +PP |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | U-Net (SAM2-distilled, channel-wise KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.939 ± 0.122 | 0.793 ± 0.181 | **0.866** | 9.7 | 39.0 | 0.942 | 0.803 |
| 2 | U-Net (SAM2-distilled, hard-mining KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.942 ± 0.123 | 0.789 ± 0.212 | **0.865** | 5.2 | 25.7 | 0.942 | 0.790 |
| 3 | U-Net (SAM2-distilled, boundary-aware KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.941 ± 0.123 | 0.789 ± 0.200 | **0.865** | 5.8 | 42.4 | 0.942 | 0.791 |
| 4 | U-Net (SAM2-distilled, multi-scale DS-KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.941 ± 0.123 | 0.786 ± 0.194 | **0.863** | 6.4 | 27.4 | 0.941 | 0.791 |
| 5 | U-Net (SAM2-distilled, logit KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.940 ± 0.123 | 0.784 ± 0.209 | **0.862** | 7.4 | 33.2 | 0.940 | 0.791 |

*+PP: keep the two largest 3D connected components. HD95 is averaged over cases with a non-empty prediction. `ref` = SAM2 oracle-prompted reference (not ranked).*

## CT test set (n = 72)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (SAM2-distilled, hard-mining KD) | 0.942 | 0.91–0.96 | 0.965 | 0.905 | 0.947 | 0.941 | 5.2 | 1.88 | 0.14 |
| U-Net (SAM2-distilled, boundary-aware KD) | 0.941 | 0.91–0.96 | 0.964 | 0.903 | 0.943 | 0.943 | 5.8 | 1.75 | 0.14 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | 0.941 | 0.91–0.96 | 0.962 | 0.902 | 0.942 | 0.945 | 6.4 | 1.67 | 0.15 |
| U-Net (SAM2-distilled, logit KD) | 0.940 | 0.91–0.96 | 0.963 | 0.901 | 0.941 | 0.945 | 7.4 | 1.61 | 0.14 |
| U-Net (SAM2-distilled, channel-wise KD) | 0.939 | 0.91–0.96 | 0.961 | 0.899 | 0.947 | 0.947 | 9.7 | 2.15 | 0.14 |

## MRI test set (n = 142)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (SAM2-distilled, channel-wise KD) | 0.793 | 0.76–0.82 | 0.860 | 0.687 | 0.793 | 0.847 | 39.0 | 7.26 | 0.19 |
| U-Net (SAM2-distilled, hard-mining KD) | 0.789 | 0.75–0.82 | 0.870 | 0.690 | 0.827 | 0.798 | 25.7 | 5.47 | 0.19 |
| U-Net (SAM2-distilled, boundary-aware KD) | 0.789 | 0.76–0.82 | 0.869 | 0.687 | 0.806 | 0.817 | 42.4 | 8.32 | 0.19 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | 0.786 | 0.75–0.82 | 0.859 | 0.681 | 0.815 | 0.805 | 27.4 | 6.09 | 0.19 |
| U-Net (SAM2-distilled, logit KD) | 0.784 | 0.75–0.82 | 0.863 | 0.683 | 0.805 | 0.806 | 33.2 | 6.34 | 0.19 |

*95% CI: percentile bootstrap over test cases. Overlapping intervals mean the ranking between those models is not resolved by this test set.*
