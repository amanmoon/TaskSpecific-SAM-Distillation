# Task-Specific Distillation of SAM2 for CT + MRI Kidney Segmentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Teacher](https://img.shields.io/badge/Teacher-SAM2.1--Hiera--Large-blue.svg)](https://huggingface.co/facebook/sam2.1-hiera-large)
[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange.svg)](requirements.txt)
[![Course](https://img.shields.io/badge/IIT_Bombay-IE_643-8a2be2.svg)](#authors)

We take **SAM2.1-Hiera-Large** (217 M parameters), fine-tune it on CT and MRI kidney scans, and distil
it into compact students that segment both kidneys on **CT and MRI with a single network**.

There are two kinds of student:

- **Prompt-free students** segment a whole volume from the image alone (1.3–15.6 M parameters).
- **Click-prompted students** segment an axial slice from one click per kidney. The latest version also
  takes positive and negative correction clicks.

All models are scored on the same held-out test split.

<p align="center">
  <img src="phase3_distillation/results/distill_256_methods/qualitative_MRI.png" width="85%" alt="Prompt-free students on MRI test slices"/>
</p>

### Headline result

**Click U-Net v3 with correction clicks** (`phase3_distillation/runs_point/v3_corr`, 32 M parameters,
about 7× smaller than SAM2), one network for CT and MRI:

| Prompt | CT Dice | MRI Dice |
| :--- | ---: | ---: |
| 1 click per kidney | 0.972 | 0.903 |
| 1 click per kidney + up to 3 correction clicks per slice | **0.974** | **0.933** |
| *Fine-tuned SAM2 teacher with a ground-truth box per kidney* | *0.970* | *0.928* |

---

## Contents

- [Project overview](#project-overview)
- [Results](#results)
- [Getting started](#getting-started)
- [Running the code](#running-the-code)
- [Click-prompted students](#click-prompted-students)
- [Live demo](#live-demo)
- [Repository structure](#repository-structure)
- [Authors](#authors) · [Acknowledgements](#acknowledgements) · [License](#license)

---

## Project overview

| Phase | Folder | What it does |
| :--- | :--- | :--- |
| 1. Zero-shot benchmark | [`phase1_benchmark/`](phase1_benchmark/README.md) | SAM2.1-Hiera-L on 50 CT and 50 MRI cases with box and point prompts |
| 2. Teacher fine-tuning | [`phase2_finetune/`](phase2_finetune/README.md) | SAM2.1-Hiera-L fine-tuned on CT + MRI with a prompt per kidney (test Dice 0.970 CT, 0.913 MRI with a box per kidney) |
| 3. Prompt-free students | [`phase3_distillation/`](phase3_distillation/README.md) | 2.5D students distilled with five KD losses and five architectures, compared with a no-teacher baseline |
| 3b. Click-prompted students | [`phase3_distillation/`](phase3_distillation/README.md#click-prompted-students) | From distilled click U-Nets to Click U-Net v3: one CT + MRI model with correction clicks |
| 4. Evaluation | [`phase3_distillation/`](phase3_distillation/README.md#testing-and-reports) | Zero-shot SAM2, fine-tuned teacher, scratch and distilled students on one test split |
| 5. Demo and report | [`demo.py`](demo.py), [`report/`](report/) | Browser demo for every model; final report, presentation, poster, novelty report |

Not done: zero-shot CT ↔ MRI transfer.

### Datasets

| Modality | Dataset | Labels used |
| :--- | :--- | :--- |
| CT | [AbdomenCT-1K](https://github.com/MIC-DKFZ/AbdomenCT-1K), Subtask 1 | kidney |
| MRI | TotalSegmentator-MRI v300 ([TotalSegmentator](https://github.com/wasserth/TotalSegmentator), [Zenodo](https://zenodo.org/records/22688334)) | left and right kidney |

The datasets are **not** in this repository. Download them yourself under their own licences and put
them in `data/` as shown in [Getting started](#2-get-the-data).

---

## Results

Every model was tested on the Phase 3 test split: 72 CT and 142 MRI volumes, split per patient with
seed 42, scored per volume at native resolution. The click students only work on axial slices, so the
table below uses the **71 CT and 94 MRI axial volumes** that every model was tested on.

Prompted models (click students and SAM2) get an oracle prompt taken from the ground truth on every
kidney slice and are scored there. Prompt-free students also have to find the kidney slices themselves.

| Model | Needs at inference | Params (M) | CT Dice | MRI Dice | MRI HD95 (mm) | MRI Dice < 0.5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Click U-Net v3, correction clicks** (`v3_corr`) | 1 click per kidney + up to 3 correction clicks per slice | 32.3 | **0.974** | **0.933** | – | 0 |
| **Click U-Net v3, correction clicks** (`v3_corr`) | 1 click per kidney | 32.3 | 0.972 | 0.903 | – | 0 |
| Click U-Net v3 (`v3_base`) | 1 click per kidney | 32.2 | 0.971 | 0.906 | – | 0 |
| Click U-Net v2, CT at 512 px (`convnext_t_v2_ct512`, CT only) | 1 click per kidney | 32.2 | 0.973 | – | – | – |
| Click U-Net v2 (`convnext_t_v2`) | 1 click per kidney | 32.2 | 0.965 | 0.906 | 4.7 | 0 |
| SAM2.1-L fine-tuned teacher | GT box per kidney | 216.9 | 0.970 | 0.928 | 3.0 | 0 |
| Click U-Net, ConvNeXt-Tiny (`convnext_t_2click_gt`) | 1 click per kidney | 32.2 | 0.963 | 0.902 | 5.0 | 0 |
| Click U-Net, ground truth (`unet_2click_gt`) | 1 click per kidney | 7.8 | 0.958 | 0.892 | 6.0 | 1 |
| Click U-Net, distilled (`unet_2click_kd`) | 1 click per kidney | 7.8 | 0.956 | 0.880 | 6.8 | 1 |
| SAM2.1-L zero-shot | GT box per kidney | 216.9 | 0.948 | 0.870 | 5.9 | 0 |
| SAM2.1-L fine-tuned teacher | 1 point per kidney | 216.9 | 0.956 | 0.867 | 6.3 | 1 |
| ResEnc U-Net, logit KD (best prompt-free) | image only | 15.6 | 0.956 | 0.852 | 15.1 | 3 |
| U-Net, logit KD | image only | 7.8 | 0.953 | 0.850 | 25.0 | 5 |
| U-Net, scratch (no distillation) | image only | 7.8 | 0.951 | 0.846 | 20.4 | 5 |
| Mobile U-Net, logit KD (stopped at 14 000 of 40 000 iterations) | image only | 1.3 | 0.949 | 0.799 | 56.9 | 6 |
| SAM2.1-L zero-shot | 1 point per kidney (best of 3 masks) | 216.9 | 0.892 | 0.425 | 87.3 | 54 |

The v3 runs were scored by their own end-of-training test. It uses the same protocol and volumes as
`benchmark_click_models.py` (and reproduces its Dice values exactly) but does not compute HD95.

**4-way comparison** on the full test split (all slice planes, 72 CT and 142 MRI volumes):

| Model | Prompt | CT Dice | MRI Dice |
| :--- | :--- | ---: | ---: |
| Zero-shot SAM2.1-L | GT box per kidney | 0.948 | 0.863 |
| Fine-tuned SAM2.1-L teacher | GT box per kidney | 0.970 | 0.913 |
| Student from scratch (U-Net, 7.8 M) | image only | 0.938 | 0.771 |
| Distilled student (ResEnc U-Net, 15.6 M) | image only | 0.946 | 0.792 |

Coronal and sagittal MRI are still the weak spot of the prompt-free students.

### Findings

1. **Correction clicks are what lift MRI.** With up to three correction clicks per slice, `v3_corr` raises
   MRI from 0.906 (`v3_base`) to 0.933 (+0.027, 95% CI +0.019 to +0.035, better on 89 of 94 volumes) and
   CT from 0.971 to 0.974. This costs about 41 extra clicks per MRI volume (1.2 per kidney slice) and 6
   per CT volume. MRI then lands slightly above the SAM2 teacher with a GT box (0.928; the prompts
   differ and this was not tested for significance).
2. **One model for CT and MRI costs little.** `v3_base` reads CT at its native 512 px and MRI at 256 px.
   It scores CT 0.971 (0.002 below the CT-only 512 px model, p = 0.0002) and MRI 0.906 (the same mean as v2).
3. **With one click, nothing else helped MRI.** More MRI patients (all acquisition planes), 5 input slices,
   a boundary loss, a Swin-T encoder and training with correction clicks all scored MRI 0.901–0.903,
   against 0.906 for `v3_base`. None of these differences is significant. One-click MRI is limited by
   its labels: enlarged kidneys drawn too small, the renal sinus left out of some labels, and kidneys
   cut off by the field of view ([`MRI_v3.md`](phase3_distillation/MRI_v3.md)).
4. **Native resolution is what helped CT.** Most CT errors were a one-pixel band along the boundary,
   and the 256 px grid halves the 512 px CT slices. Reading CT at 512 px took CT from 0.963 to 0.973
   (+0.0105, better on 53 of 71 volumes; [`DIAGNOSIS_point_unet.md`](phase3_distillation/DIAGNOSIS_point_unet.md)).
5. **One click per kidney is worth about 0.05 MRI Dice** over the best prompt-free student.
6. **For click models, ground truth beats distillation.** The distilled click U-Net is 0.012 MRI Dice below
   the same U-Net trained on ground truth (p = 0.0003). An ImageNet ConvNeXt-Tiny encoder adds about
   0.010 MRI Dice (p = 0.055).
7. **Every click student beats the SAM2 teacher given the same single point per kidney** on MRI
   (ConvNeXt: +0.035, better on 73 of 94 volumes). The teacher was trained with boxes or three points.
8. **Fine-tuning SAM2** adds 0.022 CT and 0.050 MRI Dice with boxes. With one point, zero-shot SAM2 fails
   on MRI (90 of 142 volumes below 0.5).
9. **Among prompt-free architectures**, only ResEnc's CT gain over the U-Net (+0.006) is significant on test.

### Caveats

- Phase 2 held out only the first 50 cases of each dataset, so the SAM2 teacher was fine-tuned on 22 CT
  and 107 MRI of the 214 Phase 3 test volumes. The students never saw any test volume. On the volumes
  the teacher never saw, the ranking above still holds.
- The ConvNeXt, v2 and v3 click models were designed after the test results of the earlier click
  models were known.
- In the test, correction clicks are placed by an oracle at the centre of the largest remaining error
  on each slice.
- Every model is a single run (seed 42); differences of about 0.002 Dice are noise.

Full tables and paired tests (bootstrap CI + Wilcoxon):
[`TEST_ALL.md`](phase3_distillation/results/test_all_256/TEST_ALL.md) (every model up to
`convnext_t_2click_gt`), [`click_v2_ct512`](phase3_distillation/results/click_v2_ct512/BENCHMARK.md) and
[`click_v2_256`](phase3_distillation/results/click_v2_256/BENCHMARK.md) (v2), and
[`click_v3/RESULTS.md`](phase3_distillation/results/click_v3/RESULTS.md) (v3).

### Phase 1: zero-shot SAM2

On 50 CT and 50 MRI cases, zero-shot SAM2.1-L works best with a separate box per kidney (CT 0.946,
MRI 0.918 Dice; box + 3 points: CT 0.949). One point per kidney fails on MRI (0.575), and so does a
single box around both kidneys (MRI 0.372). Table, figures and per-case results:
[`phase1_benchmark/README.md`](phase1_benchmark/README.md).

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/amanmoon/TaskSpecific-SAM-Distillation.git
cd TaskSpecific-SAM-Distillation

python3.14 -m venv myevn          # any name works; myevn/, myenv/, venv/ and .venv/ are git-ignored
source myevn/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact environment used for every run: Python 3.14, PyTorch 2.14, Linux
x86_64 with an NVIDIA GPU and CUDA 13. For CPU-only machines or another CUDA version, install
`torch`, `torchvision` and `torchaudio` for your platform first
([pytorch.org](https://pytorch.org/get-started/locally/)), then the rest of the file.

### 2. Get the data

```text
data/
├── CT/AbdomenCT-1K/              # Subtask1/, Subtask2/, TestImage/ as downloaded
└── MRI/TotalsegmentatorMRI_dataset_v300/Totalsegmentator_dataset_v300/
```

`phase1_benchmark/unzip.py` decompresses the TotalSegmentator-MRI `.nii.gz` files after download.
The slice caches, teacher masks and normalisation file under `data/` are built by the Phase 3 scripts.

### 3. Model weights

**Weights are not included in the repository** because of their size (the SAM2 teacher is about 870 MB
per checkpoint, the click students about 130 MB each). Every run folder keeps its `config.json` with the
exact training arguments, so you can either:

- **retrain** a run with the commands in the phase READMEs, or
- **copy existing weights** into the same folders:
  `phase2_finetune/checkpoints/sam2_ct_mri/best/model.safetensors` for the teacher and
  `phase3_distillation/runs*/<run>/best.pt` for the students.

The zero-shot base model `facebook/sam2.1-hiera-large` is downloaded from Hugging Face on first use.

---

## Running the code

Each phase's scripts are run **from inside that phase's folder**. Their default paths point to
`../data/` and to the outputs of the other phases. Each phase folder has a README with its commands:

- [Phase 1: zero-shot SAM2 benchmark](phase1_benchmark/README.md)
- [Phase 2: fine-tuning the SAM2 teacher](phase2_finetune/README.md)
- [Phase 3: prompt-free and click-prompted students, and the combined test](phase3_distillation/README.md)

Every script documents its options with `python <script> --help`.

A typical end-to-end order is:

1. Fine-tune the teacher (Phase 2) or copy its weights.
2. Build the shared CT + MRI slice cache with `prepare_multimodal_data.py` (Phase 3, step 0).
3. Export the teacher's soft masks and distil the prompt-free students (Phase 3, steps 1–6).
4. Build coverage targets and train the click students (`make_soft_targets.py`, `train_point_prompt_v3.py`).
5. Test everything on the shared test split ([Testing and reports](phase3_distillation/README.md#testing-and-reports)).

---

## Click-prompted students

A click student segments **one axial slice** (v2 and v3 also read its neighbouring slices) from **one
click per kidney**. The click is given to the network as a Gaussian heat map next to the image, and
clicking one kidney segments only that kidney. `v3_corr` also takes **correction clicks**: a positive
click where kidney is missing, a negative click where the prediction is not kidney.

| Script (`phase3_distillation/`) | What it does |
| :--- | :--- |
| `train_point_prompt_v3.py` | Click U-Net v3: one CT + MRI model (CT at 512 px, MRI at 256 px), optional correction clicks, choice of encoder, loss and inputs |
| `make_soft_targets.py` | Unbiased kidney-coverage training targets for a slice cache (needed once per cache by v2 / v3) |
| `predict_point_prompt.py` | Runs a click model on a NIfTI file: `--voxel I J K` per kidney, `--neg-voxel` for negative clicks |
| `benchmark_click_models.py` | 3D test with oracle clicks (centre or random pixel of each kidney) on the axial test volumes |
| `summarize_click_runs.py`, `ensemble_click_runs.py` | Results table of click runs; averaging of finished runs into one model |

The earlier click students (`distill_point_prompt.py`, `train_point_prompt_gt.py`,
`train_point_prompt_large.py`, `train_point_prompt_v2.py`) are described in the
[Phase 3 README](phase3_distillation/README.md#click-prompted-students).

```bash
cd phase3_distillation

# 512 px CT cache with exactly the split of the 256 px cache (about 24 GB), then coverage targets
python prepare_multimodal_data.py --size 512 --modalities CT --out ../data/multimodal_cache_512_ct \
    --split-from ../data/multimodal_cache_256/index.json --workers 2
python make_soft_targets.py --cache-dir ../data/multimodal_cache_256
python make_soft_targets.py --cache-dir ../data/multimodal_cache_512_ct

# one CT + MRI model with correction clicks (about 4 h on one GPU)
python train_point_prompt_v3.py --ct-cache ../data/multimodal_cache_512_ct --mri-cache ../data/multimodal_cache_256 \
    --prompt corrective --iters 24000 --out-dir runs_point/v3_corr

# segment one axial slice: one --voxel per kidney (voxel indices I J K of the input file);
# add --voxel / --neg-voxel on the same slice to correct the result
python predict_point_prompt.py --run runs_point/v3_corr --modality MRI --input scan.nii.gz \
    --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png
```

---

## Live demo

A small web app runs every model of the project on a CT or MRI NIfTI and shows the predictions next to
the scan. All panels share one slice position, so scrolling any of them (or the slider) moves every
prediction with it.

```bash
# from the project root, in the environment you trained with
python demo.py
# then open http://127.0.0.1:7860
```

The server uses only Python's standard library. The inference code is the project's own
(`phase3_distillation/multimodal_seg`, and `distillation/teacher.py` for SAM2), with exactly the
preprocessing used in the tests.

<details>
<summary><b>Demo features</b></summary>

* **Load a scan**: drag a `.nii` / `.nii.gz` onto the page, or pick a held-out test case. Test cases
  load with their ground truth, so every panel shows Dice and HD95 live, and **Ground truth** at the top
  of the model list shows it as its own panel. An uploaded scan that is one of the dataset's images
  (the same file, even renamed, or a dataset file name such as `train_0040_0000.nii.gz`) gets its
  ground truth from `data/` automatically (`--no-auto-gt` turns this off). "Add a ground-truth mask"
  accepts any mask on the same grid.
* **Models**: every model whose weights are found is listed, teachers first (the console names any
  checkpoint it skips).
  * Teachers (SAM2.1 Hiera-L), each with a box prompt and a one-point prompt per kidney: the fine-tuned
    teacher (`phase2_finetune/checkpoints/sam2_ct_mri/best`), the zero-shot base model
    `facebook/sam2.1-hiera-large` (listed when it is in the Hugging Face cache, or with
    `--sam2-base <folder>`), and, if present, the leak-free v2 point-only teacher and v2 baseline from the
    novelty report (`sam2_v2_point1_share/.../checkpoints/`, not part of this repository).
  * Students: the click-prompted runs in `phase3_distillation/runs_point/`, the prompt-free runs in
    `phase3_distillation/runs/` (distilled and the no-teacher baseline) and the 128 px CPU pilot.

  Filter the list by prompt (box / point / no prompt) and training type (fine-tuned, zero-shot,
  distilled, ground truth only), group it by role or by prompt and training type, or search (press
  **/**). **Sort by** Average, CT or MRI ranks the list by test Dice. Each row shows its prompt,
  training, size and test Dice; **i** opens its details. Tick several models to compare them side by
  side; each runs once per scan and is cached.
* **Point and box prompts**: point models take a click in the middle of each kidney on an axial slice;
  box models take a box dragged around each kidney (Alt + drag pans). Click a marker or a box's × to
  remove it, or press C to clear the slice. Models with correction clicks take more: click where kidney
  is missing, **Shift + click** where the prediction is not kidney. With a ground truth loaded, "Prompt
  every kidney slice from the ground truth" runs each model's test protocol and the panels show 3D Dice.
* **Scroll**: mouse wheel over any panel, arrow keys, the slider, or the strip above it, which plots the
  predicted kidney area per slice for every model. Space plays through the stack.
* **Planes**: axial / coronal / sagittal (keys 1, 2, 3).
* **Display**: threshold, keep the two largest components, fill / outline / probability / error map,
  overlay opacity.
* **Download**: the arrow on a model panel saves its mask as `.nii.gz` in the scan's original
  orientation and header.

</details>

```bash
python demo.py --host 0.0.0.0 --port 7860   # let other machines on your network open it
python demo.py --device cpu                  # or cuda:1, mps
python demo.py --amp bf16                    # faster students on GPU (SAM2 already runs in bf16 on CUDA)
python demo.py --tta                         # flip test-time augmentation for prompt-free models
python demo.py --click-raw                   # click models without TTA / keep-clicked extras (~3x faster)
python demo.py --no-sam2                     # students only (no transformers or SAM2 weights needed)
python demo.py --sam-batch 4                 # SAM2 slices per forward pass (default 2, for 8 GB GPUs)
python demo.py --max-display-voxels 40000000 # browser memory cap; bigger scans are shown downsampled
```

Very large scans are shown downsampled in the browser. Inference, Dice, volume and the downloaded mask
always use the full-resolution grid.

---

## Repository structure

```text
├── demo.py, demo_static/        # live CT / MRI segmentation viewer
├── requirements.txt             # pinned environment (Python 3.14, PyTorch 2.14, CUDA 13)
├── LICENSE, CITATION.cff
├── report/                      # final report and final presentation (PDF)
├── NeuralSyntax_IE643_*.pdf     # course poster and novelty assessment report
├── data/                        # datasets and caches (git-ignored)
│   ├── CT/, MRI/                #   AbdomenCT-1K and TotalSegmentator-MRI
│   ├── multimodal_cache_256/    #   CT + MRI slice cache at 256 px
│   ├── multimodal_cache_512_ct/ #   CT slice cache at native 512 px (v2 / v3 click models)
│   └── teacher_masks_256/, teacher_norm.json   # SAM2 teacher outputs for distillation
├── phase1_benchmark/            # Phase 1: zero-shot SAM2 benchmark
├── phase2_finetune/             # Phase 2: fine-tuning the SAM2 teacher
└── phase3_distillation/         # Phase 3: students and the combined test
    ├── distillation/, multimodal_seg/   # KD library; data, models, metrics, inference
    ├── train_distilled_unet.py, distill_*.py, train_multimodal.py   # prompt-free students
    ├── distill_point_prompt.py, train_point_prompt_*.py, make_soft_targets.py   # click students
    ├── predict_nifti.py, predict_point_prompt.py   # inference on a NIfTI (prompt-free / click)
    ├── benchmark_*.py, summarize_click_runs.py, ensemble_click_runs.py, report_test_all.py, ...
    ├── DIAGNOSIS_point_unet.md, MRI_v3.md   # click-model analyses
    ├── runs/, runs_point/       #   prompt-free and click runs (config, history, test metrics)
    ├── results/                 #   benchmarks and the combined test report
    └── logs/                    #   training / test logs (git-ignored)
```

### What is (and isn't) in git

| Tracked | Not tracked (see [`.gitignore`](.gitignore)) |
| :--- | :--- |
| All code, READMEs, the report, poster and presentation | `data/` (datasets, slice caches, teacher masks) |
| Per-run `config.json`, `history.csv`, `train_summary.json`, test metrics | Model weights: `*.pt`, `*.safetensors` (up to 870 MB each) |
| Benchmark tables (`*.md`, `*.csv`) and figures (`*.png`) | Training / test logs, archives (`*.zip`), virtual environments |

---

## Authors

**Team NeuralSyntax**, course project for *IE 643: Deep Learning – Theory and Practice*
(IIT Bombay, Aug–Nov 2026):

- Aman Moon (22B1216)
- Dheeraj Mishra (25M1066)

Write-ups: [final report and final presentation](report/),
[poster](NeuralSyntax_IE643_CourseProject_Poster.pdf) and
[novelty assessment report](NeuralSyntax_IE643_NoveltyAssessment_report.pdf).

If you use this code, please cite it with the metadata in [`CITATION.cff`](CITATION.cff)
(GitHub shows a "Cite this repository" button for it).

## Acknowledgements

- [SAM 2](https://github.com/facebookresearch/sam2) by Meta AI, used through the Hugging Face
  [`transformers`](https://github.com/huggingface/transformers) implementation and the
  [`facebook/sam2.1-hiera-large`](https://huggingface.co/facebook/sam2.1-hiera-large) checkpoint
  (Apache-2.0).
- [AbdomenCT-1K](https://github.com/MIC-DKFZ/AbdomenCT-1K) and
  [TotalSegmentator-MRI](https://github.com/wasserth/TotalSegmentator) for the CT and MRI data.
- ImageNet encoder weights (ConvNeXt, Swin, ResNet) from `torchvision`.

## License

The code in this repository is released under the [MIT License](LICENSE). The SAM2 weights and the
datasets are **not** covered by it and keep their own licences; check them before redistributing
weights or derived data.
