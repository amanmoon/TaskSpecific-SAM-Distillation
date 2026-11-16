# Multi-modal kidney segmentation benchmark (test split)

Cache: `/home/amanmoon/Desktop/programming/TaskSpecific-SAM-Distillation/data/multimodal_cache_256` · device: cuda · threshold 0.5

Each model is a **single network trained on CT and MRI together** and segments both kidneys at once (no prompts). Metrics are computed per 3D volume at native resolution, then averaged.

## Leaderboard (mean of CT and MRI Dice)

| # | Model | Family | Params (M) | GFLOPs/slice | CT Dice | MRI Dice | Mean Dice | CT HD95 (mm) | MRI HD95 (mm) | CT Dice +PP | MRI Dice +PP |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ResEnc U-Net (nnU-Net style) (SAM2-distilled, logit KD) | CNN (residual, InstanceNorm), distilled from SAM2 | 15.56 | 20.93 | 0.946 ± 0.093 | 0.792 ± 0.202 | **0.869** | 5.0 | 23.7 | 0.946 | 0.794 |
| 2 | U-Net (SAM2-distilled, channel-wise KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.939 ± 0.122 | 0.793 ± 0.181 | **0.866** | 9.7 | 39.0 | 0.942 | 0.803 |
| 3 | ConvNeXt U-Net (SAM2-distilled, logit KD) | CNN (ConvNeXt, large kernel), distilled from SAM2 | 7.55 | 13.81 | 0.942 ± 0.115 | 0.790 ± 0.193 | **0.866** | 7.4 | 25.8 | 0.943 | 0.795 |
| 4 | U-Net (SAM2-distilled, hard-mining KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.942 ± 0.123 | 0.789 ± 0.212 | **0.865** | 5.2 | 25.7 | 0.942 | 0.790 |
| 5 | U-Net (SAM2-distilled, boundary-aware KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.941 ± 0.123 | 0.789 ± 0.200 | **0.865** | 5.8 | 42.4 | 0.942 | 0.791 |
| 6 | U-Net + transformer bottleneck (SAM2-distilled, logit KD) | CNN + self-attention bottleneck, distilled from SAM2 | 11.27 | 12.14 | 0.939 ± 0.122 | 0.790 ± 0.204 | **0.864** | 6.4 | 29.7 | 0.939 | 0.795 |
| 7 | U-Net (SAM2-distilled, multi-scale DS-KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.941 ± 0.123 | 0.786 ± 0.194 | **0.863** | 6.4 | 27.4 | 0.941 | 0.791 |
| 8 | U-Net (SAM2-distilled, logit KD) | CNN, distilled from SAM2 | 7.76 | 12.07 | 0.940 ± 0.123 | 0.784 ± 0.209 | **0.862** | 7.4 | 33.2 | 0.940 | 0.791 |
| 9 | U-Net (scratch, no distillation) | CNN, trained on ground truth only | 7.76 | 12.07 | 0.938 ± 0.125 | 0.771 ± 0.229 | **0.854** | 5.6 | 32.3 | 0.939 | 0.774 |
| 10 | Mobile U-Net (SAM2-distilled, logit KD) | CNN (inverted residual, mobile), distilled from SAM2 | 1.30 | 1.65 | 0.937 ± 0.110 | 0.714 ± 0.237 | **0.826** | 13.1 | 68.6 | 0.942 | 0.721 |

*+PP: keep the two largest 3D connected components. HD95 is averaged over cases with a non-empty prediction. `ref` = SAM2 oracle-prompted reference (not ranked).*

## CT test set (n = 72)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| ResEnc U-Net (nnU-Net style) (SAM2-distilled, logit KD) | 0.946 | 0.92–0.96 | 0.964 | 0.908 | 0.958 | 0.946 | 5.0 | 0.95 | 0.24 |
| ConvNeXt U-Net (SAM2-distilled, logit KD) | 0.942 | 0.91–0.96 | 0.964 | 0.904 | 0.953 | 0.941 | 7.4 | 1.46 | 0.44 |
| U-Net (SAM2-distilled, hard-mining KD) | 0.942 | 0.91–0.96 | 0.965 | 0.905 | 0.947 | 0.941 | 5.2 | 1.88 | 0.14 |
| U-Net (SAM2-distilled, boundary-aware KD) | 0.941 | 0.91–0.96 | 0.964 | 0.903 | 0.943 | 0.943 | 5.8 | 1.75 | 0.14 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | 0.941 | 0.91–0.96 | 0.962 | 0.902 | 0.942 | 0.945 | 6.4 | 1.67 | 0.15 |
| U-Net (SAM2-distilled, logit KD) | 0.940 | 0.91–0.96 | 0.963 | 0.901 | 0.941 | 0.945 | 7.4 | 1.61 | 0.14 |
| U-Net (SAM2-distilled, channel-wise KD) | 0.939 | 0.91–0.96 | 0.961 | 0.899 | 0.947 | 0.947 | 9.7 | 2.15 | 0.14 |
| U-Net + transformer bottleneck (SAM2-distilled, logit KD) | 0.939 | 0.91–0.96 | 0.963 | 0.899 | 0.947 | 0.940 | 6.4 | 1.38 | 0.17 |
| U-Net (scratch, no distillation) | 0.938 | 0.91–0.96 | 0.961 | 0.898 | 0.927 | 0.954 | 5.6 | 1.98 | 0.11 |
| Mobile U-Net (SAM2-distilled, logit KD) | 0.937 | 0.91–0.96 | 0.959 | 0.894 | 0.943 | 0.940 | 13.1 | 2.33 | 0.24 |

## MRI test set (n = 142)

| Model | Dice mean | 95% CI | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | s / volume |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (SAM2-distilled, channel-wise KD) | 0.793 | 0.76–0.82 | 0.860 | 0.687 | 0.793 | 0.847 | 39.0 | 7.26 | 0.19 |
| ResEnc U-Net (nnU-Net style) (SAM2-distilled, logit KD) | 0.792 | 0.76–0.82 | 0.876 | 0.693 | 0.802 | 0.822 | 23.7 | 5.96 | 0.35 |
| ConvNeXt U-Net (SAM2-distilled, logit KD) | 0.790 | 0.76–0.82 | 0.860 | 0.686 | 0.810 | 0.817 | 25.8 | 5.62 | 0.67 |
| U-Net + transformer bottleneck (SAM2-distilled, logit KD) | 0.790 | 0.76–0.82 | 0.865 | 0.689 | 0.820 | 0.811 | 29.7 | 5.86 | 0.23 |
| U-Net (SAM2-distilled, hard-mining KD) | 0.789 | 0.75–0.82 | 0.870 | 0.690 | 0.827 | 0.798 | 25.7 | 5.47 | 0.19 |
| U-Net (SAM2-distilled, boundary-aware KD) | 0.789 | 0.76–0.82 | 0.869 | 0.687 | 0.806 | 0.817 | 42.4 | 8.32 | 0.19 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | 0.786 | 0.75–0.82 | 0.859 | 0.681 | 0.815 | 0.805 | 27.4 | 6.09 | 0.19 |
| U-Net (SAM2-distilled, logit KD) | 0.784 | 0.75–0.82 | 0.863 | 0.683 | 0.805 | 0.806 | 33.2 | 6.34 | 0.19 |
| U-Net (scratch, no distillation) | 0.771 | 0.73–0.81 | 0.861 | 0.671 | 0.810 | 0.787 | 32.3 | 7.76 | 0.14 |
| Mobile U-Net (SAM2-distilled, logit KD) | 0.714 | 0.68–0.75 | 0.800 | 0.599 | 0.730 | 0.761 | 68.6 | 16.58 | 0.34 |

*95% CI: percentile bootstrap over test cases. Overlapping intervals mean the ranking between those models is not resolved by this test set.*
