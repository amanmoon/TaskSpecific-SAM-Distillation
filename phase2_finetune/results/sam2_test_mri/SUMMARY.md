# SAM2 test results

Checkpoint: `checkpoints/sam2_ct_mri/best` (216.92M params)  
Split: `test` | prompts: GT box per kidney | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MRI (all) | 50 | 0.9132 | 0.9265 | 0.8428 | 0.9011 | 0.9293 | 4.1569 | 0.9696 | 0.9038 |
| MRI (axial) | 32 | 0.9156 | 0.9318 | 0.8468 | 0.9152 | 0.9187 | 3.6265 | 0.9276 | 0.9098 |
| MRI (coronal) | 15 | 0.9091 | 0.9181 | 0.8363 | 0.8742 | 0.9513 | 5.0954 | 1.0444 | 0.8947 |
| MRI (sagittal) | 3 | 0.9080 | 0.9105 | 0.8328 | 0.8846 | 0.9328 | 5.1223 | 1.0430 | 0.8857 |
| ALL | 50 | 0.9132 | 0.9265 | 0.8428 | 0.9011 | 0.9293 | 4.1569 | 0.9696 | 0.9038 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| MRI | s0224 | coronal | 0.8118 | 6.00 | 7 |
| MRI | s0017 | axial | 0.8272 | 6.90 | 29 |
| MRI | s0040 | axial | 0.8330 | 3.91 | 4 |
| MRI | s0013 | axial | 0.8333 | 3.84 | 5 |
| MRI | s0092 | coronal | 0.8406 | 7.97 | 6 |
| MRI | s0233 | axial | 0.8428 | 2.38 | 4 |
| MRI | s0011 | coronal | 0.8556 | 8.73 | 19 |
| MRI | s0241 | axial | 0.8607 | 4.96 | 36 |
| MRI | s0179 | sagittal | 0.8708 | 5.35 | 17 |
| MRI | s0228 | axial | 0.8751 | 3.50 | 43 |
