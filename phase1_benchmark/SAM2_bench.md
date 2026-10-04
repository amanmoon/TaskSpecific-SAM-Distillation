# SAM2 Benchmark on MRI and CT Scans

This repository contains benchmarking results for the **SAM2** (`facebook/sam2.1-hiera-large`) model on 3D abdominal medical imaging datasets across **MRI** (Kidney segmentation dataset) and **CT** (AbdomenCT-1K Subtask 1 dataset).

---

## 1. MRI Scan Benchmark Results (50 Cases)

Evaluation was performed on 50 MRI scans targeting kidney segmentation under various prompting strategies (bounding box vs. point prompts, and joint vs. separate organ prompting).

| Experiment / Strategy | Prompt Type | Prompt Config | Cases | Mean Dice | Median Dice | Std Dice | Mean IoU | Median IoU | Left Kidney Mean Dice | Right Kidney Mean Dice | Raw Results Folder |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Separate Bounding Box** | Bounding Box | GT Box per Kidney | 50 | **0.9176** | **0.9119** | 0.0695 | **0.8550** | **0.8381** | 0.9217 | 0.9199 | [`results/MRI/sam2_results_seprate_box`](results/MRI/sam2_results_seprate_box) |
| **Oracle Bounding Box** | Bounding Box | GT Oracle Box | 50 | 0.8106 | 0.8241 | 0.1741 | 0.7152 | 0.7008 | — | — | [`results/MRI/sam2_results_oracle_box`](results/MRI/sam2_results_oracle_box) |
| **Separate Point Prompt (1 Point)** | Point Prompt | 1 GT Point per Kidney | 50 | 0.5747 | 0.4835 | 0.3519 | 0.4960 | 0.3191 | 0.6090 | 0.6062 | [`results/MRI/sam2_results_seprate_point`](results/MRI/sam2_results_seprate_point) |
| **Separate Point Prompt (3 Points)** | Point Prompt | 3 GT Points per Kidney | 50 | 0.5680 | 0.6097 | 0.3801 | 0.5004 | 0.4385 | 0.5949 | 0.5953 | [`results/MRI/sam2_results_seprate_point_3`](results/MRI/sam2_results_seprate_point_3) |
| **Oracle Single Point** | Point Prompt | GT Oracle Point | 50 | 0.4312 | 0.1654 | 0.4092 | 0.3845 | 0.0902 | — | — | [`results/MRI/sam2_results_oracle_point`](results/MRI/sam2_results_oracle_point) |
| **Joint Point Prompt** | Point Prompt | 1 Point (Both Kidneys) | 50 | 0.3808 | 0.1230 | 0.4149 | 0.3442 | 0.0655 | — | — | [`results/MRI/sam2_results_point`](results/MRI/sam2_results_point) |
| **Joint Bounding Box** | Bounding Box | 1 Box (Both Kidneys) | 50 | 0.3721 | 0.1333 | 0.4240 | 0.3402 | 0.0714 | — | — | [`results/MRI/sam2_results_box`](results/MRI/sam2_results_box) |

> **Notes on MRI Experiments:**
> - **Separate Prompting**: Prompting left and right kidneys separately yields dramatically superior performance (Mean Dice 0.9176 with boxes, 0.5747 with 1 point, 0.5680 with 3 points) compared to joint prompting.
> - Empty ground truth slices/cases (`gt_voxels == 0`) are noted in `benchmark_results.csv`.

---

### MRI Visual Examples

Below are example slices from the separate-box experiment displayed side-by-side:

<table>
  <tr>
    <td align="center">
      <img src="results/images/MRI/seprate_box/mri.png" alt="MRI Slice" width="350" />
      <br/>
      <strong>MRI Slice</strong>
    </td>
    <td align="center">
      <img src="results/images/MRI/seprate_box/ground_truth.png" alt="Ground Truth" width="350" />
      <br/>
      <strong>Ground Truth</strong>
    </td>
    <td align="center">
      <img src="results/images/MRI/seprate_box/predicted.png" alt="Predicted Mask" width="350" />
      <br/>
      <strong>SAM2 Prediction</strong>
    </td>
  </tr>
</table>

## 2. CT Scan Benchmark Results (50 Cases)

Evaluation was performed on 50 abdominal CT cases from the AbdomenCT-1K Subtask 1 dataset.

| Experiment / Strategy | Prompt Type | Num Points | Cases | Mean Dice | Median Dice | Std Dice | Mean IoU | Median IoU | Raw Results Folder |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Separate Box + Points** | Box & Points | 3 pts / slice | 50 | **0.9487** | **0.9509** | 0.0131 | **0.9027** | **0.9063** | [`results/CT/sam2_results_seprate_box_and_point_3`](results/CT/sam2_results_seprate_box_and_point_3) |
| **Separate Bounding Box** | Bounding Box | 0 | 50 | 0.9462 | 0.9476 | 0.0137 | 0.8983 | 0.9003 | [`results/CT/sam2_results_seprate_box`](results/CT/sam2_results_seprate_box) |
| **Separate Point Prompt** | Point Prompt | 1 pt / slice | 50 | 0.8290 | 0.8806 | 0.1225 | 0.7251 | 0.7867 | [`results/CT/sam2_results_seprate_point_1`](results/CT/sam2_results_seprate_point_1) |
| **Oracle Point Prompt (Box n5)** | Point Prompt | 1 pt / slice | 50 | 0.5683 | 0.5531 | 0.0671 | 0.4000 | 0.3823 | [`results/CT/results_oracle_box_n5`](results/CT/results_oracle_box_n5) |
| **Oracle Point Prompt (Point n5)** | Point Prompt | 1 pt / slice | 50 | 0.5683 | 0.5531 | 0.0671 | 0.4000 | 0.3823 | [`results/CT/results_oracle_point_n5`](results/CT/results_oracle_point_n5) |

### CT Visual Examples

Below are example slices from the separate box + point CT experiment displayed side-by-side:

<table>
  <tr>
    <td align="center">
      <img src="results/images/CT/seprate_box_and_point/mri.png" alt="CT Slice" width="350" />
      <br/>
      <strong>CT Slice</strong>
    </td>
    <td align="center">
      <img src="results/images/CT/seprate_box_and_point/ground_truth.png" alt="Ground Truth" width="350" />
      <br/>
      <strong>Ground Truth</strong>
    </td>
    <td align="center">
      <img src="results/images/CT/seprate_box_and_point/predicted.png" alt="Predicted Mask" width="350" />
      <br/>
      <strong>SAM2 Prediction</strong>
    </td>
  </tr>
</table>

> **Notes on CT Experiments:**
> - Ground-truth derived prompts (`prompt_source: gt`) were used across all CT benchmark runs.
> - Per-case and per-slice metrics are available in `benchmark_results.csv` and `per_slice_results.csv` in each results directory.

---

## 3. Key Observations & Comparison

1. **Bounding Box vs. Point Prompts**: Bounding box prompts significantly outperform single-point prompts across both MRI (Dice **0.9176** vs **0.5747**) and CT (Dice **0.9462** vs **0.8290**). Bounding boxes provide explicit spatial boundaries that reduce false positives in 3D volumes.
2. **Hybrid Box + Point Prompts**: Combining bounding boxes with 3 positive points yields the highest overall segmentation accuracy on CT scans (Mean Dice **0.9487**, Mean IoU **0.9027**).
3. **Separate vs. Joint Prompting**: In MRI, prompting left and right kidneys individually (`seprate`) prevents spatial confusion between bilateral organs, increasing Mean Dice from **0.3721** (Joint Box) to **0.9176** (Separate Box).

---

## 4. Evaluation Protocol & Raw Output Files

- **Predictions**: SAM2 predictions were generated slice-by-slice and compiled into 3D NIfTI volumes per case.
- **Metrics**: 3D Volume Dice Coefficient and 3D IoU / Jaccard Index computed against ground-truth segmentations.
- **Per-case details**:
  - MRI per-case CSVs: [`results/MRI/`](results/MRI/)
  - CT per-case CSVs: [`results/CT/`](results/CT/)
