# Click models: CT and MRI test results

Test split, axial volumes, Dice per volume at native resolution; one oracle click per kidney at its centre on every kidney slice (benchmark_click_models.py protocol). Inference setting chosen on validation. Sorted by MRI Dice.

| Run | Setup | Params (M) | CT Dice | MRI Dice | MRI, random clicks | Best step | Train min |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `convnext_t_v2` | convnext_tiny, 3 slices, 256 px | 32.2 | 0.9653 | 0.9064 | 0.9052 | 20000 | 197.89 |
| `v3_base` | convnext_tiny, 3 slices, CT 512 / MRI 256 | 32.2 | 0.9715 | 0.9059 | 0.9011 | 12000 | 125.83 |
| `v3_boundary` | convnext_tiny, 3 slices, CT 512 / MRI 256, bce_dice_boundary | 32.2 | 0.9716 | 0.9034 | 0.9009 | 12000 | 127.24 |
| `v3_ctx2` | convnext_tiny, 5 slices, CT 512 / MRI 256 | 32.2 | 0.9717 | 0.9033 | 0.8994 | 16000 | 130.33 |
| `v3_corr` | convnext_tiny, 3 slices, CT 512 / MRI 256, correction clicks (≤ 3) | 32.3 | 0.9716 | 0.9033 | 0.8991 | 16000 | 248.89 |
| `v3_allplanes` | convnext_tiny, 3 slices, CT 512 / MRI 256, MRI all planes | 32.2 | 0.9716 | 0.9030 | 0.9002 | 18000 | 127.49 |
| `v3_swin` | swin_t, 3 slices, CT 512 / MRI 256 | 31.9 | 0.9724 | 0.9012 | 0.8998 | 22000 | 148.96 |
| `convnext_t_v2_ct512` | convnext_tiny, 3 slices, 512 px, CT only | 32.2 | 0.9733 | – | – | 14000 | 212.56 |

## With correction clicks

Dice after k oracle correction clicks per kidney slice (each at the centre of the biggest remaining error, positive or negative), and the clicks per volume that took.

| Run | Modality | 1 click / kidney | +1 per slice | +2 per slice | +3 per slice |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `v3_corr` | CT | 0.9716 (81 clicks) | 0.9742 (86) | 0.9744 (86) | 0.9745 (87) |
| `v3_corr` | MRI | 0.9033 (58 clicks) | 0.9188 (77) | 0.9278 (90) | 0.9327 (99) |
