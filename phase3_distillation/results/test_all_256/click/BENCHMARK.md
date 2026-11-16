# Click-prompted models: 3D test (oracle click per kidney on every kidney slice)

Split `test`, axial volumes only; Dice per volume at native resolution; 95% bootstrap CI over volumes. Click position: centre, random.

| Model | Run | Modality | n | Dice (95% CI) | Median | IoU | Precision | Recall | HD95 (mm) | Dice < 0.5 | s / volume |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| U-Net (click per kidney, SAM2-distilled) | `unet_2click_kd` | CT | 71 | 0.9563 (0.943–0.964) | 0.9639 | 0.9197 | 0.9610 | 0.9556 | 2.84 | 0 | 0.14 |
| U-Net (click per kidney, SAM2-distilled) | `unet_2click_kd` | MRI | 94 | 0.8801 (0.860–0.897) | 0.9171 | 0.7966 | 0.8616 | 0.9176 | 6.75 | 1 | 0.10 |
| U-Net (click per kidney, SAM2-distilled), random clicks | `unet_2click_kd__random` | CT | 71 | 0.9543 (0.940–0.963) | 0.9626 | 0.9165 | 0.9593 | 0.9540 | 3.38 | 1 | 0.14 |
| U-Net (click per kidney, SAM2-distilled), random clicks | `unet_2click_kd__random` | MRI | 94 | 0.8664 (0.843–0.886) | 0.9136 | 0.7777 | 0.8499 | 0.9063 | 7.45 | 3 | 0.11 |
| U-Net (click per kidney, GT only) | `unet_2click_gt` | CT | 71 | 0.9578 (0.946–0.965) | 0.9647 | 0.9218 | 0.9516 | 0.9671 | 2.76 | 0 | 0.13 |
| U-Net (click per kidney, GT only) | `unet_2click_gt` | MRI | 94 | 0.8922 (0.875–0.907) | 0.9215 | 0.8133 | 0.8739 | 0.9226 | 5.98 | 1 | 0.10 |
| U-Net (click per kidney, GT only), random clicks | `unet_2click_gt__random` | CT | 71 | 0.9561 (0.943–0.964) | 0.9646 | 0.9191 | 0.9500 | 0.9661 | 3.06 | 0 | 0.14 |
| U-Net (click per kidney, GT only), random clicks | `unet_2click_gt__random` | MRI | 94 | 0.8816 (0.863–0.898) | 0.9163 | 0.7975 | 0.8609 | 0.9164 | 6.71 | 1 | 0.11 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | CT | 71 | 0.9628 (0.960–0.965) | 0.9642 | 0.9285 | 0.9505 | 0.9761 | 1.92 | 0 | 0.57 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | MRI | 94 | 0.9020 (0.889–0.913) | 0.9153 | 0.8264 | 0.8844 | 0.9278 | 5.00 | 0 | 0.41 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | CT | 71 | 0.9614 (0.958–0.964) | 0.9638 | 0.9259 | 0.9486 | 0.9752 | 2.31 | 0 | 0.58 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | MRI | 94 | 0.8977 (0.884–0.910) | 0.9155 | 0.8199 | 0.8749 | 0.9307 | 5.63 | 0 | 0.42 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | CT | 71 | 0.9626 (0.960–0.965) | 0.9637 | 0.9281 | 0.9493 | 0.9769 | 1.90 | 0 | 0.18 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | MRI | 94 | 0.9017 (0.889–0.913) | 0.9163 | 0.8261 | 0.8843 | 0.9269 | 5.05 | 0 | 0.13 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | CT | 71 | 0.9616 (0.959–0.964) | 0.9632 | 0.9263 | 0.9476 | 0.9767 | 2.23 | 0 | 0.19 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | MRI | 94 | 0.8981 (0.885–0.910) | 0.9142 | 0.8204 | 0.8746 | 0.9310 | 5.75 | 0 | 0.14 |

## Paired comparisons (diff = B - A, same volumes)

| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |
|---|---|---|---:|---:|---:|---|---:|---:|
| `unet_2click_gt` | `unet_2click_kd` | CT | 71 | 0.9578 | 0.9563 | -0.0016 (-0.0037 to +0.0000) | 0.4061 | 5 / 11 |
| `unet_2click_gt` | `unet_2click_kd` | MRI | 94 | 0.8922 | 0.8801 | -0.0121 (-0.0218 to -0.0024) | 0.0003 | 18 / 48 |
| `unet_2click_gt` | `convnext_t_2click_gt` | CT | 71 | 0.9578 | 0.9628 | +0.0050 (-0.0008 to +0.0159) | 0.3160 | 1 / 2 |
| `unet_2click_gt` | `convnext_t_2click_gt` | MRI | 94 | 0.8922 | 0.9020 | +0.0098 (+0.0002 to +0.0218) | 0.0552 | 37 / 23 |
| `unet_2click_kd` | `convnext_t_2click_gt` | CT | 71 | 0.9563 | 0.9628 | +0.0065 (-0.0005 to +0.0196) | 0.6222 | 13 / 8 |
| `unet_2click_kd` | `convnext_t_2click_gt` | MRI | 94 | 0.8801 | 0.9020 | +0.0218 (+0.0128 to +0.0340) | 0.0000 | 58 / 8 |
| `convnext_t_2click_gt__raw` | `convnext_t_2click_gt` | CT | 71 | 0.9626 | 0.9628 | +0.0002 (-0.0001 to +0.0005) | 0.0006 | 0 / 1 |
| `convnext_t_2click_gt__raw` | `convnext_t_2click_gt` | MRI | 94 | 0.9017 | 0.9020 | +0.0002 (-0.0011 to +0.0017) | 0.7159 | 5 / 10 |
| `unet_2click_kd` | `unet_2click_kd__random` | CT | 71 | 0.9563 | 0.9543 | -0.0020 (-0.0031 to -0.0011) | 0.0000 | 0 / 7 |
| `unet_2click_kd` | `unet_2click_kd__random` | MRI | 94 | 0.8801 | 0.8664 | -0.0138 (-0.0197 to -0.0087) | 0.0000 | 2 / 45 |
| `convnext_t_2click_gt` | `convnext_t_2click_gt__random` | CT | 71 | 0.9628 | 0.9614 | -0.0014 (-0.0033 to -0.0003) | 0.0000 | 0 / 3 |
| `convnext_t_2click_gt` | `convnext_t_2click_gt__random` | MRI | 94 | 0.9020 | 0.8977 | -0.0042 (-0.0068 to -0.0017) | 0.0000 | 6 / 24 |
