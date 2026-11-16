# SAM2 test results

Checkpoint: `/home/amanmoon/Desktop/programming/TaskSpecific-SAM-Distillation/phase2_finetune/checkpoints/sam2_ct_mri/best` (216.92M params)  
Split: `test` | prompts: GT box per kidney | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT (all) | 72 | 0.9699 | 0.9730 | 0.9417 | 0.9712 | 0.9690 | 1.8103 | 0.4123 | 0.9672 |
| MRI (all) | 142 | 0.9131 | 0.9286 | 0.8432 | 0.8897 | 0.9426 | 3.9809 | 0.9484 | 0.9025 |
| MRI (axial) | 94 | 0.9278 | 0.9364 | 0.8670 | 0.9183 | 0.9394 | 2.9764 | 0.7611 | 0.9198 |
| MRI (coronal) | 44 | 0.8858 | 0.8927 | 0.7985 | 0.8350 | 0.9501 | 5.8406 | 1.2680 | 0.8709 |
| MRI (sagittal) | 4 | 0.8682 | 0.8907 | 0.7743 | 0.8191 | 0.9346 | 7.1318 | 1.8340 | 0.8453 |
| ALL | 214 | 0.9322 | 0.9459 | 0.8763 | 0.9171 | 0.9515 | 3.2506 | 0.7680 | 0.9243 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| MRI | s1267 | sagittal | 0.7490 | 13.16 | 28 |
| MRI | s0889 | coronal | 0.7720 | 9.21 | 10 |
| MRI | s0845 | coronal | 0.7805 | 11.65 | 14 |
| MRI | s0797 | coronal | 0.7916 | 9.20 | 13 |
| MRI | s0429 | axial | 0.8072 | 3.52 | 2 |
| MRI | s0224 | coronal | 0.8118 | 6.00 | 7 |
| MRI | s0814 | coronal | 0.8193 | 7.04 | 12 |
| MRI | s0017 | axial | 0.8272 | 6.90 | 29 |
| MRI | s1186 | coronal | 0.8310 | 4.91 | 30 |
| MRI | s1075 | coronal | 0.8313 | 7.95 | 10 |
