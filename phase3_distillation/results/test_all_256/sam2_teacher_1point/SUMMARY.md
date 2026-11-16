# SAM2 test results (point prompts)

Checkpoint: `/home/amanmoon/Desktop/programming/TaskSpecific-SAM-Distillation/phase2_finetune/checkpoints/sam2_ct_mri/best` (216.92M params)  
Split: `test` | prompts: 1 GT point(s) per kidney | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT (all) | 72 | 0.9538 | 0.9650 | 0.9132 | 0.9755 | 0.9346 | 3.2848 | 0.7154 | 0.9480 |
| MRI (all) | 142 | 0.8146 | 0.8658 | 0.7081 | 0.8356 | 0.8312 | 13.9984 | 3.5362 | 0.7931 |
| MRI (axial) | 94 | 0.8670 | 0.8913 | 0.7745 | 0.9018 | 0.8490 | 6.3456 | 1.6434 | 0.8407 |
| MRI (coronal) | 44 | 0.7208 | 0.7526 | 0.5884 | 0.7082 | 0.8049 | 28.7366 | 7.0586 | 0.7072 |
| MRI (sagittal) | 4 | 0.6144 | 0.6421 | 0.4637 | 0.6801 | 0.7013 | 31.7178 | 9.2707 | 0.6189 |
| ALL | 214 | 0.8614 | 0.9128 | 0.7771 | 0.8827 | 0.8660 | 10.3938 | 2.5871 | 0.8452 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| MRI | s0889 | coronal | 0.3706 | 57.39 | 9 |
| MRI | s0814 | coronal | 0.3724 | 57.01 | 12 |
| MRI | s1267 | sagittal | 0.3788 | 74.15 | 27 |
| MRI | s0429 | axial | 0.4212 | 17.58 | 2 |
| MRI | s0842 | coronal | 0.4239 | 56.52 | 11 |
| MRI | s0839 | coronal | 0.4757 | 43.52 | 16 |
| MRI | s0352 | coronal | 0.5277 | 25.00 | 2 |
| MRI | s1012 | coronal | 0.5309 | 200.24 | 14 |
| MRI | s0331 | coronal | 0.5369 | 32.87 | 108 |
| MRI | s0038 | sagittal | 0.5425 | 16.63 | 41 |
