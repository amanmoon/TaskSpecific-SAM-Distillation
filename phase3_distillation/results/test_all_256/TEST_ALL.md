# Test results: all models

Per test volume at native resolution (Dice, IoU, precision, recall); mean with 95% bootstrap CI over volumes. Prompt-free students segment whole volumes from the image alone. Click-prompted students and SAM2 get oracle prompts (from the ground truth) on every kidney slice and predict nothing elsewhere.

## 1. Prompt-free students, full test split

| Model | Run | Params (M) | CT Dice (95% CI) | MRI Dice (95% CI) | MRI axial | MRI coronal | MRI sagittal | MRI recall | MRI precision | MRI Dice < 0.5 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| ResEnc U-Net (nnU-Net style) (SAM2-distilled, logit KD) **(new)** | `resenc_unet__logit_kd` | 15.56 | 0.946 (0.923–0.963) (72) | 0.792 (0.759–0.824) (142) | 0.852 (94) | 0.715 (44) | 0.257 (4) | 0.822 | 0.802 | 10 |
| U-Net (SAM2-distilled, channel-wise KD) | `unet__cwd` | 7.76 | 0.939 (0.907–0.960) (72) | 0.793 (0.764–0.822) (142) | 0.843 (94) | 0.724 (44) | 0.385 (4) | 0.847 | 0.793 | 10 |
| ConvNeXt U-Net (SAM2-distilled, logit KD) **(new)** | `convnext_unet__logit_kd` | 7.55 | 0.942 (0.912–0.962) (72) | 0.790 (0.758–0.820) (142) | 0.845 (94) | 0.716 (44) | 0.308 (4) | 0.817 | 0.810 | 11 |
| U-Net (SAM2-distilled, hard-mining KD) | `unet__hard_kd` | 7.76 | 0.942 (0.910–0.963) (72) | 0.789 (0.754–0.822) (142) | 0.852 (94) | 0.696 (44) | 0.318 (4) | 0.798 | 0.827 | 14 |
| U-Net (SAM2-distilled, boundary-aware KD) | `unet__boundary_kd` | 7.76 | 0.941 (0.909–0.962) (72) | 0.789 (0.755–0.820) (142) | 0.850 (94) | 0.700 (44) | 0.314 (4) | 0.817 | 0.806 | 15 |
| U-Net + transformer bottleneck (SAM2-distilled, logit KD) **(new)** | `unet_mhsa__logit_kd` | 11.27 | 0.939 (0.907–0.960) (72) | 0.790 (0.755–0.822) (142) | 0.851 (94) | 0.701 (44) | 0.308 (4) | 0.811 | 0.820 | 14 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | `unet__ds_kd` | 7.76 | 0.941 (0.909–0.961) (72) | 0.786 (0.754–0.817) (142) | 0.841 (94) | 0.709 (44) | 0.335 (4) | 0.805 | 0.815 | 14 |
| U-Net (SAM2-distilled, logit KD) | `unet_base_kd` | 7.76 | 0.940 (0.908–0.961) (72) | 0.784 (0.749–0.817) (142) | 0.850 (94) | 0.689 (44) | 0.276 (4) | 0.806 | 0.805 | 18 |
| U-Net (scratch, no distillation) | `unet_scratch` | 7.76 | 0.938 (0.906–0.959) (72) | 0.771 (0.734–0.807) (142) | 0.846 (94) | 0.659 (44) | 0.256 (4) | 0.787 | 0.810 | 19 |
| Mobile U-Net (SAM2-distilled, logit KD) **(new)** | `mobile_unet__logit_kd` | 1.30 | 0.937 (0.909–0.957) (72) | 0.714 (0.675–0.752) (142) | 0.799 (94) | 0.585 (44) | 0.136 (4) | 0.761 | 0.730 | 22 |

## 2. All models on the same axial test volumes

71 CT and 94 MRI axially acquired test volumes that every listed model was tested on.

| Model | Run | Needs at inference | Params (M) | CT Dice (95% CI) | MRI Dice (95% CI) | MRI IoU | MRI precision | MRI recall | MRI Dice < 0.5 |
|---|---|---|---:|---|---|---:|---:|---:|---:|
| ResEnc U-Net (nnU-Net style) (SAM2-distilled, logit KD) **(new)** | `resenc_unet__logit_kd` | image only | 15.56 | 0.956 (0.942–0.964) | 0.852 (0.819–0.879) | 0.765 | 0.846 | 0.882 | 3 |
| U-Net (SAM2-distilled, hard-mining KD) | `unet__hard_kd` | image only | 7.76 | 0.955 (0.942–0.964) | 0.852 (0.816–0.882) | 0.767 | 0.870 | 0.863 | 5 |
| U-Net (SAM2-distilled, boundary-aware KD) | `unet__boundary_kd` | image only | 7.76 | 0.954 (0.940–0.963) | 0.850 (0.817–0.878) | 0.763 | 0.853 | 0.872 | 5 |
| U-Net (SAM2-distilled, logit KD) | `unet_base_kd` | image only | 7.76 | 0.953 (0.939–0.962) | 0.850 (0.819–0.876) | 0.761 | 0.852 | 0.872 | 5 |
| U-Net + transformer bottleneck (SAM2-distilled, logit KD) **(new)** | `unet_mhsa__logit_kd` | image only | 11.27 | 0.951 (0.937–0.961) | 0.851 (0.818–0.880) | 0.766 | 0.858 | 0.871 | 5 |
| ConvNeXt U-Net (SAM2-distilled, logit KD) **(new)** | `convnext_unet__logit_kd` | image only | 7.55 | 0.954 (0.940–0.963) | 0.845 (0.812–0.874) | 0.756 | 0.847 | 0.871 | 4 |
| U-Net (scratch, no distillation) | `unet_scratch` | image only | 7.76 | 0.951 (0.936–0.960) | 0.846 (0.814–0.872) | 0.754 | 0.850 | 0.874 | 5 |
| U-Net (SAM2-distilled, channel-wise KD) | `unet__cwd` | image only | 7.76 | 0.952 (0.938–0.961) | 0.843 (0.809–0.871) | 0.752 | 0.836 | 0.885 | 4 |
| U-Net (SAM2-distilled, multi-scale DS-KD) | `unet__ds_kd` | image only | 7.76 | 0.954 (0.940–0.962) | 0.841 (0.807–0.869) | 0.751 | 0.845 | 0.866 | 5 |
| Mobile U-Net (SAM2-distilled, logit KD) **(new)** | `mobile_unet__logit_kd` | image only | 1.30 | 0.949 (0.935–0.958) | 0.799 (0.763–0.832) | 0.691 | 0.773 | 0.867 | 6 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked **(new)** | `convnext_t_2click_gt` | 1 click per kidney | 32.24 | 0.963 (0.960–0.965) | 0.902 (0.889–0.913) | 0.826 | 0.884 | 0.928 | 0 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | 1 click per kidney | 32.24 | 0.963 (0.960–0.965) | 0.902 (0.889–0.913) | 0.826 | 0.884 | 0.927 | 0 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | 1 click per kidney | 32.24 | 0.962 (0.959–0.964) | 0.898 (0.885–0.910) | 0.820 | 0.875 | 0.931 | 0 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | 1 click per kidney | 32.24 | 0.961 (0.958–0.964) | 0.898 (0.884–0.910) | 0.820 | 0.875 | 0.931 | 0 |
| U-Net (click per kidney, GT only) **(new)** | `unet_2click_gt` | 1 click per kidney | 7.76 | 0.958 (0.946–0.965) | 0.892 (0.875–0.907) | 0.813 | 0.874 | 0.923 | 1 |
| U-Net (click per kidney, GT only), random clicks | `unet_2click_gt__random` | 1 click per kidney | 7.76 | 0.956 (0.943–0.964) | 0.882 (0.863–0.898) | 0.797 | 0.861 | 0.916 | 1 |
| U-Net (click per kidney, SAM2-distilled) **(new)** | `unet_2click_kd` | 1 click per kidney | 7.76 | 0.956 (0.943–0.964) | 0.880 (0.860–0.897) | 0.797 | 0.862 | 0.918 | 1 |
| U-Net (click per kidney, SAM2-distilled), random clicks | `unet_2click_kd__random` | 1 click per kidney | 7.76 | 0.954 (0.940–0.963) | 0.866 (0.843–0.886) | 0.778 | 0.850 | 0.906 | 3 |
| SAM2.1-L fine-tuned teacher, box per kidney | `sam2_teacher_box` | GT box per kidney component | 216.92 | 0.970 (0.968–0.972) | 0.928 (0.921–0.934) | 0.867 | 0.918 | 0.939 | 0 |
| SAM2.1-L fine-tuned teacher, 1 point per kidney **(new)** | `sam2_teacher_1point` | 1 GT point(s) per kidney | 216.92 | 0.956 (0.949–0.961) | 0.867 (0.849–0.883) | 0.775 | 0.902 | 0.849 | 1 |
| SAM2.1-L zero-shot, box per kidney **(new)** | `sam2_zeroshot_box` | GT box per kidney component | 216.92 | 0.948 (0.944–0.951) | 0.870 (0.861–0.878) | 0.772 | 0.785 | 0.980 | 0 |
| SAM2.1-L zero-shot, 1 point per kidney **(new)** | `sam2_zeroshot_1point` | 1 GT point(s) per kidney (best of 3 masks) | 216.92 | 0.892 (0.868–0.913) | 0.425 (0.364–0.483) | 0.321 | 0.329 | 0.968 | 54 |

## 3. Paired comparisons (diff = B − A, on the volumes both were tested on)

| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |
|---|---|---|---:|---:|---:|---|---:|---:|
| `unet_base_kd` | `resenc_unet__logit_kd` | CT | 72 | 0.9400 | 0.9464 | +0.0064 (+0.0012 to +0.0153) | 0.0001 | 15 / 5 |
| `unet_base_kd` | `resenc_unet__logit_kd` | MRI | 142 | 0.7840 | 0.7925 | +0.0085 (-0.0079 to +0.0259) | 0.0053 | 69 / 37 |
| `unet_base_kd` | `unet_mhsa__logit_kd` | CT | 72 | 0.9400 | 0.9385 | -0.0015 (-0.0049 to +0.0012) | 0.5408 | 7 / 8 |
| `unet_base_kd` | `unet_mhsa__logit_kd` | MRI | 142 | 0.7840 | 0.7895 | +0.0055 (-0.0033 to +0.0150) | 0.0413 | 61 / 39 |
| `unet_base_kd` | `convnext_unet__logit_kd` | CT | 72 | 0.9400 | 0.9419 | +0.0019 (-0.0006 to +0.0050) | 0.0030 | 15 / 9 |
| `unet_base_kd` | `convnext_unet__logit_kd` | MRI | 142 | 0.7840 | 0.7901 | +0.0060 (-0.0074 to +0.0198) | 0.3032 | 63 / 48 |
| `unet_base_kd` | `mobile_unet__logit_kd` | CT | 72 | 0.9400 | 0.9373 | -0.0027 (-0.0071 to +0.0020) | 0.0100 | 7 / 19 |
| `unet_base_kd` | `mobile_unet__logit_kd` | MRI | 142 | 0.7840 | 0.7141 | -0.0699 (-0.0903 to -0.0507) | 0.0000 | 21 / 112 |
| `unet_scratch` | `unet_base_kd` | CT | 72 | 0.9378 | 0.9400 | +0.0022 (+0.0006 to +0.0038) | 0.0027 | 17 / 8 |
| `unet_scratch` | `unet_base_kd` | MRI | 142 | 0.7711 | 0.7840 | +0.0129 (+0.0002 to +0.0270) | 0.3767 | 56 / 51 |
| `unet_base_kd` | `unet_2click_kd` | CT | 71 | 0.9532 | 0.9563 | +0.0031 (+0.0009 to +0.0057) | 0.0350 | 16 / 7 |
| `unet_base_kd` | `unet_2click_kd` | MRI | 94 | 0.8502 | 0.8801 | +0.0299 (+0.0141 to +0.0496) | 0.0039 | 45 / 28 |
| `unet_2click_gt` | `unet_2click_kd` | CT | 71 | 0.9578 | 0.9563 | -0.0016 (-0.0037 to +0.0000) | 0.4061 | 5 / 11 |
| `unet_2click_gt` | `unet_2click_kd` | MRI | 94 | 0.8922 | 0.8801 | -0.0121 (-0.0218 to -0.0024) | 0.0003 | 18 / 48 |
| `unet_2click_gt` | `convnext_t_2click_gt` | CT | 71 | 0.9578 | 0.9628 | +0.0050 (-0.0008 to +0.0159) | 0.3160 | 1 / 2 |
| `unet_2click_gt` | `convnext_t_2click_gt` | MRI | 94 | 0.8922 | 0.9020 | +0.0098 (+0.0002 to +0.0218) | 0.0552 | 37 / 23 |
| `sam2_teacher_1point` | `unet_2click_kd` | CT | 71 | 0.9556 | 0.9563 | +0.0007 (-0.0119 to +0.0091) | 0.3474 | 23 / 16 |
| `sam2_teacher_1point` | `unet_2click_kd` | MRI | 94 | 0.8670 | 0.8801 | +0.0131 (+0.0009 to +0.0247) | 0.0001 | 52 / 22 |
| `sam2_teacher_1point` | `convnext_t_2click_gt` | CT | 71 | 0.9556 | 0.9628 | +0.0072 (+0.0026 to +0.0124) | 0.1086 | 25 / 20 |
| `sam2_teacher_1point` | `convnext_t_2click_gt` | MRI | 94 | 0.8670 | 0.9020 | +0.0350 (+0.0246 to +0.0458) | 0.0000 | 73 / 6 |
| `sam2_teacher_box` | `sam2_teacher_1point` | CT | 72 | 0.9699 | 0.9538 | -0.0161 (-0.0227 to -0.0104) | 0.0000 | 1 / 41 |
| `sam2_teacher_box` | `sam2_teacher_1point` | MRI | 142 | 0.9131 | 0.8146 | -0.0985 (-0.1177 to -0.0809) | 0.0000 | 0 / 138 |
| `sam2_zeroshot_1point` | `sam2_teacher_1point` | CT | 72 | 0.8922 | 0.9538 | +0.0616 (+0.0424 to +0.0833) | 0.0000 | 65 / 1 |
| `sam2_zeroshot_1point` | `sam2_teacher_1point` | MRI | 142 | 0.4019 | 0.8146 | +0.4127 (+0.3699 to +0.4555) | 0.0000 | 135 / 5 |
| `sam2_zeroshot_box` | `sam2_teacher_box` | CT | 72 | 0.9475 | 0.9699 | +0.0223 (+0.0194 to +0.0253) | 0.0000 | 64 / 1 |
| `sam2_zeroshot_box` | `sam2_teacher_box` | MRI | 142 | 0.8627 | 0.9131 | +0.0504 (+0.0450 to +0.0556) | 0.0000 | 129 / 4 |

## Notes

* Prompted rows (click students, SAM2) are scored only where the ground truth has kidney; prompt-free students must also find the kidney slices, so table 2 favours the prompted rows.
* Click students are trained and tested on axially acquired volumes only.
* Every model is a single training run (seed 42); differences of ~0.002 Dice are within run-to-run noise (report, Phase 4 repeat run).
* `mobile_unet__logit_kd`: training did not finish (no train_summary.json); tested best.pt from step 14000.
