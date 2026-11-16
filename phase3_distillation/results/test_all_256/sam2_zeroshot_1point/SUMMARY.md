# SAM2 test results (point prompts)

Checkpoint: `facebook/sam2.1-hiera-large` (216.92M params)  
Split: `test` | prompts: 1 GT point(s) per kidney (best of 3 masks) | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT (all) | 72 | 0.8922 | 0.9339 | 0.8176 | 0.8571 | 0.9450 | 26.8442 | 7.7784 | 0.9145 |
| MRI (all) | 142 | 0.4019 | 0.3208 | 0.2987 | 0.3059 | 0.9637 | 135.7125 | 54.3670 | 0.5735 |
| MRI (axial) | 94 | 0.4250 | 0.3372 | 0.3208 | 0.3287 | 0.9680 | 87.3293 | 37.5422 | 0.5957 |
| MRI (coronal) | 44 | 0.3630 | 0.3052 | 0.2585 | 0.2638 | 0.9573 | 227.0757 | 84.4968 | 0.5322 |
| MRI (sagittal) | 4 | 0.2853 | 0.1342 | 0.2228 | 0.2325 | 0.9335 | 267.7210 | 118.3200 | 0.5045 |
| ALL | 214 | 0.5668 | 0.6177 | 0.4733 | 0.4913 | 0.9574 | 99.0839 | 38.6923 | 0.6882 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| MRI | s1175 | axial | 0.0100 | 111.86 | 2 |
| MRI | s0466 | axial | 0.0158 | 210.43 | 2 |
| MRI | s0478 | axial | 0.0187 | 209.74 | 3 |
| MRI | s0979 | axial | 0.0188 | 168.39 | 7 |
| MRI | s0429 | axial | 0.0214 | 169.70 | 2 |
| MRI | s1012 | coronal | 0.0229 | 806.46 | 14 |
| MRI | s0517 | axial | 0.0244 | 195.26 | 7 |
| MRI | s1267 | sagittal | 0.0264 | 495.46 | 27 |
| MRI | s0013 | axial | 0.0510 | 130.28 | 5 |
| MRI | s1112 | axial | 0.0537 | 124.19 | 45 |
