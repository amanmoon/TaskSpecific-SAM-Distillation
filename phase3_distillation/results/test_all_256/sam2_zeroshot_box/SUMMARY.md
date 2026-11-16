# SAM2 test results

Checkpoint: `facebook/sam2.1-hiera-large` (216.92M params)  
Split: `test` | prompts: GT box per kidney | normalisation: CT window [-125.0, 225.0] | MRI percentile [0.5, 99.5]  
Post-processing (keep 2 largest components): False

| Group | Cases | Dice | Dice median | IoU | Precision | Recall | HD95 (mm) | ASSD (mm) | Slice Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT (all) | 72 | 0.9475 | 0.9495 | 0.9006 | 0.9264 | 0.9707 | 4.3697 | 0.9311 | 0.9419 |
| MRI (all) | 142 | 0.8627 | 0.8689 | 0.7620 | 0.7755 | 0.9792 | 6.6391 | 1.7315 | 0.8505 |
| MRI (axial) | 94 | 0.8699 | 0.8753 | 0.7719 | 0.7845 | 0.9804 | 5.9359 | 1.6413 | 0.8597 |
| MRI (coronal) | 44 | 0.8478 | 0.8598 | 0.7407 | 0.7550 | 0.9780 | 7.8538 | 1.8765 | 0.8322 |
| MRI (sagittal) | 4 | 0.8585 | 0.9031 | 0.7618 | 0.7877 | 0.9653 | 9.8015 | 2.2557 | 0.8374 |
| ALL | 214 | 0.8913 | 0.8982 | 0.8086 | 0.8262 | 0.9763 | 5.8756 | 1.4622 | 0.8813 |

## Lowest Dice

| Modality | Case | Plane | Dice | HD95 (mm) | Prompted slices |
|---|---|---|---:|---:|---:|
| MRI | s0429 | axial | 0.6987 | 5.36 | 2 |
| MRI | s1267 | sagittal | 0.7077 | 14.77 | 28 |
| MRI | s0845 | coronal | 0.7175 | 12.57 | 14 |
| MRI | s0814 | coronal | 0.7251 | 9.48 | 12 |
| MRI | s0797 | coronal | 0.7254 | 11.42 | 13 |
| MRI | s0040 | axial | 0.7297 | 9.62 | 4 |
| MRI | s1012 | coronal | 0.7505 | 11.59 | 14 |
| MRI | s0889 | coronal | 0.7602 | 10.91 | 10 |
| MRI | s0224 | coronal | 0.7622 | 7.70 | 7 |
| MRI | s1126 | axial | 0.7675 | 9.71 | 39 |
