# Click-prompted models: 3D test (oracle click per kidney on every kidney slice)

Split `test`, axial volumes only; Dice per volume at native resolution; 95% bootstrap CI over volumes. Click position: centre, random.

| Model | Run | Modality | n | Dice (95% CI) | Median | IoU | Precision | Recall | HD95 (mm) | Dice < 0.5 | s / volume |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | CT | 71 | 0.9628 (0.960–0.965) | 0.9642 | 0.9285 | 0.9505 | 0.9761 | 1.92 | 0 | 0.58 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked | `convnext_t_2click_gt` | MRI | 94 | 0.9020 (0.889–0.913) | 0.9153 | 0.8264 | 0.8844 | 0.9278 | 5.00 | 0 | 0.42 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | CT | 71 | 0.9614 (0.958–0.964) | 0.9638 | 0.9259 | 0.9486 | 0.9752 | 2.31 | 0 | 0.58 |
| Click U-Net (convnext_tiny, ImageNet) +TTA +keep-clicked, random clicks | `convnext_t_2click_gt__random` | MRI | 94 | 0.8977 (0.884–0.910) | 0.9155 | 0.8199 | 0.8749 | 0.9307 | 5.63 | 0 | 0.42 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | CT | 71 | 0.9626 (0.960–0.965) | 0.9637 | 0.9281 | 0.9493 | 0.9769 | 1.90 | 0 | 0.18 |
| Click U-Net (convnext_tiny, ImageNet) | `convnext_t_2click_gt__raw` | MRI | 94 | 0.9017 (0.889–0.913) | 0.9163 | 0.8261 | 0.8843 | 0.9269 | 5.05 | 0 | 0.13 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | CT | 71 | 0.9616 (0.959–0.964) | 0.9632 | 0.9263 | 0.9476 | 0.9767 | 2.23 | 0 | 0.19 |
| Click U-Net (convnext_tiny, ImageNet), random clicks | `convnext_t_2click_gt__raw__random` | MRI | 94 | 0.8981 (0.885–0.910) | 0.9142 | 0.8204 | 0.8746 | 0.9310 | 5.75 | 0 | 0.14 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets, 512 px, CT only) | `convnext_t_v2_ct512` | CT | 71 | 0.9733 (0.970–0.976) | 0.9771 | 0.9483 | 0.9705 | 0.9767 | 1.70 | 0 | 0.74 |
| Click U-Net v2 (convnext_tiny, 2.5D ±1, soft targets, 512 px, CT only), random clicks | `convnext_t_v2_ct512__random` | CT | 71 | 0.9726 (0.969–0.975) | 0.9764 | 0.9469 | 0.9692 | 0.9767 | 1.99 | 0 | 0.78 |

## Paired comparisons (diff = B - A, same volumes)

| A | B | Modality | n | A Dice | B Dice | diff (95% CI) | Wilcoxon p | better / worse |
|---|---|---|---:|---:|---:|---|---:|---:|
| `convnext_t_2click_gt` | `convnext_t_v2_ct512` | CT | 71 | 0.9628 | 0.9733 | +0.0105 (+0.0082 to +0.0126) | 0.0000 | 53 / 1 |
