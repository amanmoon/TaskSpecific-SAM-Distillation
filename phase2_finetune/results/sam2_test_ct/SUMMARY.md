# SAM2 test results

Checkpoint: `checkpoints/sam2_ct_mri/best` (216.92M params)  
Split: `test` | prompts: GT box per kidney | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT (all) | 50 | 0.9699 | 0.9724 | 0.9417 | 0.9704 | 0.9698 | 1.7514 | 0.3966 | 0.9668 |
| ALL | 50 | 0.9699 | 0.9724 | 0.9417 | 0.9704 | 0.9698 | 1.7514 | 0.3966 | 0.9668 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| CT | train_0042 | axial | 0.9460 | 2.66 | 46 |
| CT | train_0048 | axial | 0.9496 | 2.50 | 42 |
| CT | train_0016 | axial | 0.9535 | 7.64 | 50 |
| CT | train_0047 | axial | 0.9551 | 4.61 | 55 |
| CT | train_0045 | axial | 0.9565 | 1.93 | 20 |
| CT | train_0040 | axial | 0.9566 | 1.75 | 29 |
| CT | train_0050 | axial | 0.9569 | 3.95 | 48 |
| CT | train_0049 | axial | 0.9589 | 1.82 | 21 |
| CT | train_0018 | axial | 0.9620 | 2.04 | 45 |
| CT | train_0031 | axial | 0.9636 | 1.53 | 43 |
