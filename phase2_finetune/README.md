# Phase 2: Fine-tuning SAM2 (the teacher)

SAM2.1-Hiera-L fine-tuned on CT + MRI kidney slices with a separate prompt per kidney (the
prompt setup that won Phase 1; `--prompt mixed`, boxes and points). The image encoder is frozen;
the prompt encoder and mask decoder are trained (4 epochs, validation Dice 0.920 in
`checkpoints/sam2_ct_mri/train_log.csv`). This model is the teacher that Phase 3 distils.

## Test results

On the Phase 3 test split, Dice per volume at native resolution, with prompts from the ground truth
on every kidney slice:

| Model | Prompt | Test volumes | CT Dice | MRI Dice |
| :--- | :--- | :--- | ---: | ---: |
| Fine-tuned teacher | box per kidney | all 72 CT / 142 MRI | **0.970** | **0.913** |
| Zero-shot SAM2.1-L | box per kidney | all 72 CT / 142 MRI | 0.948 | 0.863 |
| Fine-tuned teacher | box per kidney | 71 CT / 94 MRI axial | **0.970** | **0.928** |
| Fine-tuned teacher | 1 point per kidney | 71 CT / 94 MRI axial | 0.956 | 0.867 |

Fine-tuning adds 0.022 CT and 0.050 MRI Dice with boxes. Phase 2 held out only the first 50 cases of
each dataset, so 22 CT and 107 MRI of the 214 Phase 3 test volumes were in its training data. How the
teacher compares with the students: [main README](../README.md#results).

## Files

| File / folder | What it is |
|---|---|
| `finetune_sam.py` | Fine-tunes SAM2 (or SAM3) on `../data/prepared` |
| `test_sam2.py` | Evaluates SAM2 (fine-tuned, or zero-shot with `--checkpoint facebook/sam2.1-hiera-large`) on the held-out test cases used for the Phase 3 students, with a GT box per kidney |
| `test_sam2_points.py` | The same test with GT point prompts per kidney (the 1-point baselines in the [combined test](../phase3_distillation/README.md#combined-test-of-every-model)) |
| `checkpoints/sam2_ct_mri/` | Fine-tuned teacher: `best/` (used by Phase 3), `last/`, `train_args.json`, `train_log.csv` |
| `results/sam2_test_ct/`, `results/sam2_test_mri/` | Test results: `SUMMARY.md`, `per_case.csv`, previews |

The teacher weights (`best/model.safetensors`, `last/model.safetensors`, about 870 MB each) are
git-ignored; only their `config.json`, `processor_config.json` and the training arguments and log
are tracked. Copy the weights into `checkpoints/sam2_ct_mri/best/` (or re-run the fine-tuning) before
running Phase 3 or the tests.

## Run

From inside this folder:

```bash
python finetune_sam.py --arch sam2 --modalities CT MRI --output checkpoints/sam2_ct_mri
python test_sam2.py --checkpoint checkpoints/sam2_ct_mri/best --modalities CT --out results/sam2_test_ct
```

`test_sam2.py` uses the slice cache in `../data/multimodal_cache_256` and the shared code in
`../phase3_distillation/` (it adds that folder to its import path).

Note: `finetune_sam.py` imports `sam_data_utils` and reads `../data/prepared`, which were made by
`prepare_data.py`. Neither `sam_data_utils.py` nor `prepare_data.py` is in this project, so
re-running the fine-tuning needs those two files back.
