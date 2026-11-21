# Phase 1: Zero-shot SAM2 benchmark

Zero-shot `facebook/sam2.1-hiera-large` on 50 CT cases (AbdomenCT-1K Subtask 1) and 50 MRI cases
(TotalSegmentator-MRI). Each volume is segmented slice by slice along the axial plane, with prompts
taken from the ground truth, and the slices are put back together into a 3D mask for 3D Dice and IoU.

## Results

| Modality | Prompt | Mean Dice | Median Dice | Mean IoU |
| :--- | :--- | ---: | ---: | ---: |
| CT | box + 3 points per kidney | **0.9487** | **0.9509** | **0.9027** |
| CT | box per kidney | 0.9462 | 0.9476 | 0.8983 |
| CT | 1 point per kidney | 0.8290 | 0.8806 | 0.7251 |
| MRI | box per kidney | **0.9176** | **0.9119** | **0.8550** |
| MRI | 1 point per kidney | 0.5747 | 0.4835 | 0.4960 |
| MRI | 3 points per kidney | 0.5680 | 0.6097 | 0.5004 |
| MRI | one box around both kidneys | 0.3721 | 0.1333 | 0.3402 |

* **Prompt each kidney separately.** One box around both kidneys fails on MRI (0.3721 against 0.9176).
* **Boxes beat points**, most of all on MRI (0.9176 against 0.5747): the box bounds the kidney and keeps
  the mask off neighbouring tissue. More points do not help on MRI.
* **Box + points** is best on CT (0.9487), only just above the box alone.

Phase 2 fine-tunes SAM2 with a separate prompt per kidney, and the box-per-kidney results here are
the zero-shot SAM2 reference in the Phase 3 tests. All runs, including the oracle-prompt ones, and
Dice per kidney: [`SAM2_bench.md`](SAM2_bench.md).

| MRI slice | Ground truth | SAM2, box per kidney |
| :---: | :---: | :---: |
| <img src="results/images/MRI/seprate_box/mri.png" width="220"/> | <img src="results/images/MRI/seprate_box/ground_truth.png" width="220"/> | <img src="results/images/MRI/seprate_box/predicted.png" width="220"/> |

| CT slice | Ground truth | SAM2, box + points per kidney |
| :---: | :---: | :---: |
| <img src="results/images/CT/seprate_box_and_point/mri.png" width="220"/> | <img src="results/images/CT/seprate_box_and_point/ground_truth.png" width="220"/> | <img src="results/images/CT/seprate_box_and_point/predicted.png" width="220"/> |

## Files

| File | What it does |
|---|---|
| `benchmark_CT.py` | CT benchmark: slices each volume, prompts SAM2 per kidney, scores 3D Dice / IoU |
| `benchmark_MRI.py` | Same for MRI |
| `unzip.py` | One-off data step: decompresses the TotalSegmentator-MRI `.nii.gz` files in `../data/MRI/` |
| `SAM2_bench.md` | Detailed benchmark report |
| `results/CT/`, `results/MRI/` | Per-case CSVs for every prompt strategy |
| `results/images/` | The figures above |

## Run

From inside this folder:

```bash
python benchmark_CT.py --n 50 --prompt-type box --output results/CT/sam2_results_seprate_box
python benchmark_MRI.py --data-dir ../data/MRI/TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300 \
    --n 50 --prompt-type box --output results/MRI/sam2_results_seprate_box
```

`--model-id ../phase2_finetune/checkpoints/sam2_ct_mri/best` runs the same benchmark on the
fine-tuned model from Phase 2.
