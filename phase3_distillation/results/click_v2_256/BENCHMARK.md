# Click-prompted models: 3D test (oracle click per kidney on every kidney slice)

Split `test`, axial volumes only; Dice per volume at native resolution; 95% bootstrap CI over volumes. Click position: centre, random.

| Model | Run | Modality | n | Dice (95% CI) | Median | IoU | Precision | Recall | HD95 (mm) | Dice < 0.5 | s / volume |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | CT | 71 | 0.9628 (0.960–0.965) | 0.9642 | 0.9285 | 0.9505 | 0.9761 | 1.92 | 0 | 0.59 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | MRI | 94 | 0.9020 (0.889–0.913) | 0.9153 | 0.8264 | 0.8844 | 0.9278 | 5.00 | 0 | 0.42 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | CT | 71 | 0.9614 (0.958–0.964) | 0.9638 | 0.9259 | 0.9486 | 0.9752 | 2.31 | 0 | 0.58 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | MRI | 94 | 0.8977 (0.884–0.910) | 0.9155 | 0.8199 | 0.8749 | 0.9307 | 5.63 | 0 | 0.43 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | CT | 71 | 0.9626 (0.960–0.965) | 0.9637 | 0.9281 | 0.9493 | 0.9769 | 1.90 | 0 | 0.18 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | MRI | 94 | 0.9017 (0.889–0.913) | 0.9163 | 0.8261 | 0.8843 | 0.9269 | 5.05 | 0 | 0.13 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | CT | 71 | 0.9616 (0.959–0.964) | 0.9632 | 0.9263 | 0.9476 | 0.9767 | 2.23 | 0 | 0.19 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | MRI | 94 | 0.8981 (0.885–0.910) | 0.9142 | 0.8204 | 0.8746 | 0.9310 | 5.75 | 0 | 0.14 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) +TTA +z-smoothing | `convnext_t_v2` | CT | 71 | 0.9653 (0.962–0.968) | 0.9680 | 0.9331 | 0.9619 | 0.9695 | 2.00 | 0 | 0.41 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) +TTA +z-smoothing | `convnext_t_v2` | MRI | 94 | 0.9064 (0.893–0.917) | 0.9267 | 0.8342 | 0.9094 | 0.9108 | 4.67 | 0 | 0.30 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) +TTA +z-smoothing, random clicks | `convnext_t_v2__random` | CT | 71 | 0.9651 (0.962–0.967) | 0.9679 | 0.9328 | 0.9607 | 0.9703 | 2.06 | 0 | 0.43 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) +TTA +z-smoothing, random clicks | `convnext_t_v2__random` | MRI | 94 | 0.9053 (0.891–0.918) | 0.9277 | 0.8335 | 0.9031 | 0.9157 | 4.77 | 0 | 0.31 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) | `convnext_t_v2__raw` | CT | 71 | 0.9644 (0.962–0.967) | 0.9670 | 0.9315 | 0.9620 | 0.9677 | 1.79 | 0 | 0.18 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets) | `convnext_t_v2__raw` | MRI | 94 | 0.9041 (0.890–0.916) | 0.9233 | 0.8309 | 0.9060 | 0.9095 | 4.77 | 0 | 0.14 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets), random clicks | `convnext_t_v2__raw__random` | CT | 71 | 0.9639 (0.961–0.966) | 0.9666 | 0.9305 | 0.9609 | 0.9676 | 1.96 | 0 | 0.20 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets), random clicks | `convnext_t_v2__raw__random` | MRI | 94 | 0.9034 (0.889–0.915) | 0.9260 | 0.8301 | 0.8990 | 0.9153 | 4.99 | 0 | 0.15 |

## Paired comparisons (diff = B - A, same volumes)

| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |
|---|---|---|---:|---:|---:|---|---:|---:|
| `convnext_t_2click_gt` | `convnext_t_v2` | CT | 71 | 0.9628 | 0.9653 | +0.0025 (+0.0015 to +0.0033) | 0.0000 | 20 / 2 |
| `convnext_t_2click_gt` | `convnext_t_v2` | MRI | 94 | 0.9020 | 0.9064 | +0.0044 (-0.0008 to +0.0093) | 0.0000 | 52 / 14 |
