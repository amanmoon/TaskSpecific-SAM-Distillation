# Phase 1: Zero-shot SAM2 benchmark

Zero-shot `facebook/sam2.1-hiera-large` on 50 CT cases (AbdomenCT-1K Subtask 1) and 50 MRI cases
(TotalSegmentator-MRI), with box, point, joint and separate per-kidney prompts. The full results
table is in [`SAM2_bench.md`](SAM2_bench.md).

| File | What it does |
|---|---|
| `benchmark_CT.py` | CT benchmark: slices each volume, prompts SAM2 per kidney, scores 3D Dice / IoU |
| `benchmark_MRI.py` | Same for MRI |
| `unzip.py` | One-off data step: decompresses the TotalSegmentator-MRI `.nii.gz` files in `../data/MRI/` |
| `SAM2_bench.md` | Detailed benchmark report |
| `results/CT/`, `results/MRI/` | Per-case CSVs for every prompt strategy |
| `results/images/` | Qualitative figures used in the READMEs |

Run from inside this folder:

```bash
python benchmark_CT.py --n 50 --prompt-type box --output results/CT/sam2_results_seprate_box
python benchmark_MRI.py --data-dir ../data/MRI/TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300 \
    --n 50 --prompt-type box --output results/MRI/sam2_results_seprate_box
```

`--model-id ../phase2_finetune/checkpoints/sam2_ct_mri/best` runs the same benchmark on the
fine-tuned model from Phase 2. The separate-box CSVs are also the SAM2 reference column in the
Phase 3 benchmarks.
