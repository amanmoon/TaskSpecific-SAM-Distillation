# Task-Specific Distillation of SAM2 for Cross-Modality Medical Segmentation

[![Status](https://img.shields.io/badge/Project_Status-Testing_Complete-green.svg)](#project-status)
[![Base Model](https://img.shields.io/badge/Teacher_Model-SAM2.1--Hiera--Large-blue.svg)](https://huggingface.co/facebook/sam2.1-hiera-large)
[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange.svg)](requirements.txt)

> **Project Overview:** Distill a fine-tuned **SAM2 (Segment Anything Model 2)** foundation model into a compact, lightweight student architecture for cross-modality (CT & MRI) kidney segmentation without requiring full retraining for each modality.
>
> Two kinds of student are trained: **prompt-free** students that segment a whole volume from the image alone, and **click-prompted** students that take one axial slice plus one click per kidney.
> All models are tested on the same held-out test split; see [Test results](#test-results-all-models).

---

## Project Status

- [x] **Phase 1: Foundation Model Benchmarking** ([`phase1_benchmark/`](phase1_benchmark/)) — Evaluated zero-shot SAM2 (`facebook/sam2.1-hiera-large`) across CT and MRI datasets with various prompt strategies.
- [x] **Phase 2: Teacher Fine-Tuning** ([`phase2_finetune/`](phase2_finetune/)) — SAM2.1 Hiera-L fine-tuned on CT + MRI (test Dice 0.970 CT, 0.913 MRI with a box per kidney).
- [x] **Phase 3: Student Distillation** ([`phase3_distillation/`](phase3_distillation/README.md)) — Prompt-free 2.5D students distilled with several KD methods and architectures.
- [x] **Click-prompted students** ([`phase3_distillation/`](phase3_distillation/README.md#click-prompted-students)) — One axial slice + one click per kidney; distilled and ground-truth-trained U-Nets and a ConvNeXt-Tiny U-Net.
- [x] **Phase 4: 4-Way Evaluation** — Zero-shot SAM2, fine-tuned teacher, scratch and distilled students on one test split ([`run_test_all.sh`](run_test_all.sh)).
- [ ] **Cross-Modality Transfer** — CT $\leftrightarrow$ MRI zero-shot transfer not run yet.
- [x] **Phase 5: Interactive Interface & Report** — Live demo ([`demo.py`](demo.py)) and final report ([`report/`](report/)).

---

## Datasets & Preprocessing

The project utilizes two 3D abdominal imaging modalities targeting kidney segmentation:

1. **CT Modality:** [AbdomenCT-1K](https://github.com/MIC-DKFZ/AbdomenCT-1K) (Subtask 1, kidney label).
2. **MRI Modality:** TotalSegmentator-MRI dataset v300 (left/right kidney labels), from the [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) project.

Neither dataset is in this repository; place them under `data/CT/` and `data/MRI/` as shown in
[Repository Structure](#repository-structure).

### Preprocessing & Slicing Protocol
- **3D to 2D Slicing:** 3D volumes processed slice-by-slice along axial planes; aggregated into 3D NIfTI predictions for volumetric metrics.
- **Prompt Strategies Evaluated:**
  - *Separate Bounding Box*: Independent GT bounding boxes per organ (Left/Right Kidney).
  - *Point Prompts*: 1 or 3 positive foreground points per slice.
  - *Joint Prompting*: Single combined box/point covering both kidneys simultaneously.
  - *Hybrid Box + Points*: Bounding box combined with foreground point prompts.

---

## Phase 1 Results: Zero-Shot SAM2 Benchmark

Zero-shot evaluation was performed using `facebook/sam2.1-hiera-large` on 50 MRI and 50 CT cases.

### Benchmark Performance Summary

| Modality | Strategy | Prompt Type | Mean Dice ↑ | Median Dice ↑ | Mean IoU ↑ | Best Configuration |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **CT** | Separate Box + Points | Box & 3 Pts/slice | **0.9487** | **0.9509** | **0.9027** | Combined Box + 3 Positive Points |
| **CT** | Separate Bounding Box | GT Box per organ | 0.9462 | 0.9476 | 0.8983 | Separate Bounding Boxes |
| **CT** | Separate Point Prompt | 1 Pt/slice | 0.8290 | 0.8806 | 0.7251 | Single Point per organ |
| **MRI** | Separate Bounding Box | GT Box per organ | **0.9176** | **0.9119** | **0.8550** | Separate Bounding Boxes |
| **MRI** | Separate Point (1 Pt) | 1 Pt per organ | 0.5747 | 0.4835 | 0.4960 | Single Point per organ |
| **MRI** | Joint Bounding Box | 1 Box (Both kidneys) | 0.3721 | 0.1333 | 0.3402 | Combined multi-organ box |

### Key Observations
1. **Separate Organ Prompting**: Prompting left and right kidneys separately dramatically outperforms joint prompting (MRI Mean Dice: **0.9176** vs **0.3721**).
2. **Box vs. Point Prompts**: Bounding box prompts offer explicit spatial bounds, reducing false positives compared to sparse point prompts.

### Qualitative Visualization

#### MRI Slice Benchmark (Separate Box)
| MRI Image | Ground Truth | SAM2 Prediction |
| :---: | :---: | :---: |
| <img src="phase1_benchmark/results/images/MRI/seprate_box/mri.png" width="220"/> | <img src="phase1_benchmark/results/images/MRI/seprate_box/ground_truth.png" width="220"/> | <img src="phase1_benchmark/results/images/MRI/seprate_box/predicted.png" width="220"/> |

#### CT Slice Benchmark (Separate Box + Points)
| CT Image | Ground Truth | SAM2 Prediction |
| :---: | :---: | :---: |
| <img src="phase1_benchmark/results/images/CT/seprate_box_and_point/mri.png" width="220"/> | <img src="phase1_benchmark/results/images/CT/seprate_box_and_point/ground_truth.png" width="220"/> | <img src="phase1_benchmark/results/images/CT/seprate_box_and_point/predicted.png" width="220"/> |

Detailed benchmarking breakdown and individual per-case results can be found in [`phase1_benchmark/SAM2_bench.md`](phase1_benchmark/SAM2_bench.md).

---

## Test results (all models)

Every model was tested on the Phase 3 test split (72 CT and 142 MRI volumes, split per case with seed 42),
per volume at native resolution. The table uses the **71 CT and 94 MRI axial volumes** that every model
was tested on, because the click students are axial-only. Prompted models (click students and SAM2) get
an oracle prompt from the ground truth on every kidney slice and are only scored there; prompt-free
students must also find the kidney slices.

| Model | Needs at inference | Params (M) | CT Dice | MRI Dice | MRI HD95 (mm) | MRI Dice < 0.5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SAM2.1-L fine-tuned teacher | GT box per kidney | 216.9 | **0.970** | **0.928** | 3.0 | 0 |
| **Click U-Net, ConvNeXt-Tiny** (`convnext_t_2click_gt`) | 1 click per kidney | 32.2 | 0.963 | 0.902 | 5.0 | 0 |
| Click U-Net, ground truth (`unet_2click_gt`) | 1 click per kidney | 7.8 | 0.958 | 0.892 | 6.0 | 1 |
| Click U-Net, distilled (`unet_2click_kd`) | 1 click per kidney | 7.8 | 0.956 | 0.880 | 6.8 | 1 |
| SAM2.1-L zero-shot | GT box per kidney | 216.9 | 0.948 | 0.870 | 5.9 | 0 |
| SAM2.1-L fine-tuned teacher | 1 point per kidney | 216.9 | 0.956 | 0.867 | 6.3 | 1 |
| ResEnc U-Net, logit KD (best prompt-free) | image only | 15.6 | 0.956 | 0.852 | 15.1 | 3 |
| U-Net, logit KD (Phase 3) | image only | 7.8 | 0.953 | 0.850 | 25.0 | 5 |
| U-Net, scratch (no distillation) | image only | 7.8 | 0.951 | 0.846 | 20.4 | 5 |
| Mobile U-Net, logit KD (stopped at 14 000 of 40 000 iterations) | image only | 1.3 | 0.949 | 0.799 | 56.9 | 6 |
| SAM2.1-L zero-shot | 1 point per kidney (best of 3 masks) | 216.9 | 0.892 | 0.425 | 87.3 | 54 |

On the full test split (all slice planes), the best prompt-free student is the ResEnc U-Net (CT 0.946,
MRI 0.792); coronal and sagittal MRI remain its weak spot. SAM2 with a box per kidney scores 0.970 / 0.913
fine-tuned and 0.948 / 0.863 zero-shot.

**Findings**

1. **One click per kidney is worth about 0.05 MRI Dice** over the best prompt-free student.
2. **Click models: ground truth beats distillation.** The distilled click U-Net is 0.012 MRI Dice below the same U-Net trained on ground truth (p = 0.0003); CT is unchanged.
3. **The ConvNeXt-Tiny click U-Net** adds about 0.010 MRI Dice over the U-Net (p = 0.055), has no failed MRI volume and loses only 0.004 MRI Dice when the click is off-centre (U-Net: 0.011).
4. **All click students beat the SAM2 teacher given the same one point per kidney** on MRI (ConvNeXt: +0.035, better on 73 of 94 volumes); the teacher was trained with boxes or three points.
5. **Fine-tuning SAM2** adds 0.022 CT and 0.050 MRI Dice with boxes. With one point, zero-shot SAM2 fails on MRI (90 of 142 volumes below 0.5).
6. **Phase 4 architectures** (ResEnc, transformer bottleneck, ConvNeXt U-Net) beat the Phase 3 U-Net on validation, but on test only ResEnc's CT gain (+0.006) is significant.

**Caveats.** Phase 2 held out only the first 50 cases of each dataset, so the SAM2 teacher was fine-tuned
on 22 CT and 107 MRI of the 214 Phase 3 test volumes; the students never saw any test volume, and on the
volumes the teacher never saw the ranking above holds. The ConvNeXt click model's design was chosen after
the earlier click models' test results were known. Every model is a single run (seed 42); differences of
about 0.002 Dice are noise.

Full tables, per-plane results and paired tests (bootstrap CI + Wilcoxon):
[`phase3_distillation/results/test_all_256/TEST_ALL.md`](phase3_distillation/results/test_all_256/TEST_ALL.md).

```bash
bash run_test_all.sh                              # prompt-free, click and SAM2 tests + combined report
SKIP_SAM2=1 bash run_test_all.sh                  # students only
SAM2_ARGS="--axial-only" bash run_test_all.sh     # SAM2 on axial volumes only
```

Finished runs are reused unless their checkpoint is newer; logs go to `phase3_distillation/logs/test_all_<date>/`.

---

## Click-prompted students (one click per kidney)

A click student segments **one axial slice** of a CT or MRI volume from **one click per kidney** (up to
two clicks) and returns the mask of the clicked kidneys. The click is encoded as a Gaussian heat map
next to the image (2 input channels, 256 × 256 grid); clicking one kidney segments only that kidney.

| Script (`phase3_distillation/`) | What it does |
| :--- | :--- |
| `distill_point_prompt.py` | U-Net distilled from the SAM2 teacher masks (`data/teacher_masks_256`) plus ground truth |
| `train_point_prompt_gt.py` | The same U-Net and click simulation, ground truth only |
| `train_point_prompt_large.py` | ImageNet-pretrained encoder U-Net (ConvNeXt-Tiny by default), ground truth only, MRI contrast augmentation, EMA, click re-injection in the decoder |
| `predict_point_prompt.py` | Runs any click run on a NIfTI file with `--voxel I J K` clicks (one per kidney, same axial slice) |
| `benchmark_click_models.py` | 3D test with oracle clicks (centre or random pixel of each kidney) on the axial test volumes |

```bash
cd phase3_distillation

# train (40 000 iterations each; 79, 115 and 199 GPU-minutes in our runs)
python distill_point_prompt.py --cache-dir ../data/multimodal_cache_256 \
    --teacher-masks ../data/teacher_masks_256 --out-dir runs_point/unet_2click_kd --iters 40000 --batch-size 32
python train_point_prompt_gt.py --cache-dir ../data/multimodal_cache_256 \
    --out-dir runs_point/unet_2click_gt --iters 40000 --batch-size 32
python train_point_prompt_large.py --cache-dir ../data/multimodal_cache_256 \
    --out-dir runs_point/convnext_t_2click_gt --iters 40000 --batch-size 32

# segment one axial slice from one click per kidney (voxel indices I J K of the input file)
python predict_point_prompt.py --run runs_point/convnext_t_2click_gt --modality MRI --input scan.nii.gz \
    --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png
```

The ConvNeXt run enables flip TTA and keep-clicked-components by default. They change MRI Dice by less
than 0.001 and triple inference time; add `--no-tta --no-keep-clicked-components` to skip them.
The ConvNeXt model peaked on MRI validation at 10 000 of its 40 000 iterations, so a shorter schedule
should give the same result for about a quarter of the training time.

---

## 4-Way Model Comparison & Roadmap

To establish distillation efficacy, four model variants will be compared using 3D Volume **Dice Coefficient** and **IoU (Jaccard Index)**:

```mermaid
graph TD
    A[Pretrained SAM2] -->|1. Zero-Shot Baseline| B(Zero-Shot SAM2 Benchmark ✅)
    A -->|2. Task Fine-Tuning| C(Fine-Tuned Teacher Model ✅)
    C -->|3. Knowledge Distillation| D(Distilled Lightweight Student ✅)
    E[Scratch Architecture] -->|4. Direct Training| F(Student Trained From Scratch ✅)
```

All four are tested on the same split (full test split, all slice planes: 72 CT, 142 MRI volumes);
details in [Test results](#test-results-all-models).

1. **Zero-Shot SAM2 Foundation Model** *(box per kidney: CT 0.948, MRI 0.863)*
2. **Fine-Tuned SAM2 Teacher** *(box per kidney: CT 0.970, MRI 0.913)*
3. **Lightweight Student (Scratch)** *(U-Net, 7.8 M: CT 0.938, MRI 0.771)*
4. **Lightweight Student (Distilled)** *(best: ResEnc U-Net, 15.6 M: CT 0.946, MRI 0.792)*

### Cross-Modality Generalization Evaluation (not run yet)
- **CT $\rightarrow$ MRI Transfer**: Train/distill on CT, evaluate zero-shot performance on MRI.
- **MRI $\rightarrow$ CT Transfer**: Train/distill on MRI, evaluate zero-shot performance on CT.

---

## Deliverables

- [x] **Preprocessed Dataset**: Multi-modal CT & MRI dataset splits for kidney segmentation.
- [x] **Fine-Tuned Teacher**: Fine-tuned SAM2 weights & training pipeline.
- [x] **Compact Student Models**: Prompt-free and click-prompted students with their distillation and training scripts.
- [ ] **Experimental Results**: 4-way performance table done; cross-modality transfer analysis still open.
- [x] **Interactive Testing UI**: [`demo.py`](demo.py) runs the prompt-free and click-prompted students on uploaded CT/MRI scans.
- [x] **Stage-Wise Technical Report**: Final report and presentation in [`report/`](report/).

---

## Repository Structure

The code and outputs are grouped by project phase. The shared datasets stay in `data/` at the root.

```text
├── demo.py                      # live CT/MRI segmentation viewer (see "Live demo" below)
├── demo_static/index.html       # the demo's web page
├── requirements.txt             # pinned environment (Python 3.14, PyTorch 2.14, CUDA 13)
├── .gitignore                   # keeps data/, venvs, weights, archives and logs out of git
├── run_test_all.sh              # test every model on the Phase 3 test split (see "Test results")
├── run_distillation.sh, run_distill_experiments.sh, run_distill_methods.sh,
│   run_scratch_unet.sh, run_multimodal_benchmark.sh   # Phase 3 training / benchmark runners
├── report/                      # final project report + presentation (PDF)
├── data/                        # shared inputs (git-ignored)
│   ├── CT/                      #   AbdomenCT-1K kidney CT dataset
│   ├── MRI/                     #   TotalSegmentator-MRI kidney dataset
│   ├── multimodal_cache_256/    #   CT+MRI slice cache (phase 3, also used by phase 2 testing)
│   ├── teacher_masks_256/       #   SAM2 teacher soft masks (phase 3)
│   └── teacher_norm.json        #   teacher input normalisation (phase 3)
│
├── phase1_benchmark/            # Phase 1: zero-shot SAM2 benchmark
│   ├── README.md                #   what each file does + commands
│   ├── benchmark_CT.py          #   CT benchmark (AbdomenCT-1K)
│   ├── benchmark_MRI.py         #   MRI benchmark (TotalSegmentator-MRI)
│   ├── unzip.py                 #   one-off: decompress the MRI .nii.gz files
│   ├── SAM2_bench.md            #   detailed benchmark report
│   └── results/                 #   CT/, MRI/ per-case CSVs, images/ qualitative figures
│
├── phase2_finetune/             # Phase 2: fine-tuning SAM2 as the teacher
│   ├── README.md                #   what each file does + commands
│   ├── finetune_sam.py          #   fine-tune SAM2 (or SAM3) on CT + MRI
│   ├── test_sam2.py             #   evaluate SAM2 (fine-tuned or zero-shot) with a GT box per kidney
│   ├── test_sam2_points.py      #   the same with GT points per kidney (1-point baselines)
│   ├── checkpoints/sam2_ct_mri/ #   fine-tuned teacher configs + training log (weights git-ignored)
│   └── results/                 #   sam2_test_ct/, sam2_test_mri/ test results
│
└── phase3_distillation/         # Phase 3: distilling SAM2 into small students
    ├── README.md                #   pipeline, KD methods, click students, commands
    ├── distillation/            #   KD library (teacher wrapper, targets, losses, trainer)
    ├── multimodal_seg/          #   data, models, metrics, inference (also used by demo.py)
    ├── prepare_multimodal_data.py, check_teacher_outputs.py, export_teacher_*.py
    ├── train_distilled_unet.py, distill_*.py, train_multimodal.py   # prompt-free students
    ├── distill_point_prompt.py, train_point_prompt_gt.py, train_point_prompt_large.py  # click students
    ├── predict_nifti.py, predict_point_prompt.py   # inference on a NIfTI (prompt-free / click)
    ├── benchmark_multimodal.py, benchmark_click_models.py, analyze_per_plane.py,
    │   compare_runs.py, report_test_all.py, plot_benchmark.py   # testing and reports
    ├── runs/                    #   prompt-free students (distill_256/, scratch_256/, multimodal_pilot_128/)
    ├── runs_point/              #   click students (unet_2click_kd/, unet_2click_gt/, convnext_t_2click_gt/)
    ├── results/                 #   benchmarks; test_all_256/ = every model on the test split (TEST_ALL.md)
    └── logs/                    #   training / test logs (git-ignored)
```

### What is (and isn't) in git

| Tracked | Not tracked (see [`.gitignore`](.gitignore)) |
| :--- | :--- |
| All code, runner scripts, READMEs, the report | `data/` (datasets, slice caches, teacher masks) |
| Per-run `config.json`, `history.csv`, `train_summary.json`, test metrics | Model weights: `*.pt`, `*.safetensors` (up to 870 MB each) |
| Benchmark tables (`*.md`, `*.csv`) and figures (`*.png`) | Training / test logs, archives (`*.zip`), virtual environments |

To run inference, the demo or the test scripts, either retrain the runs (every run folder's
`config.json` holds its exact arguments) or copy the weights into the same folders:
`phase2_finetune/checkpoints/sam2_ct_mri/best/model.safetensors` for the teacher,
`phase3_distillation/runs*/<group>/<run>/best.pt` for the students.

## Running the code

```bash
python3.14 -m venv myevn          # any name works; myevn/ and myenv/ are git-ignored
source myevn/bin/activate
pip install -r requirements.txt
```

Each phase's scripts are run **from inside that phase's folder**; their default paths point to
`../data/` and to the other phases' outputs. For example:

```bash
(cd phase1_benchmark    && python benchmark_CT.py --n 50 --prompt-type box --output results/CT/sam2_results_seprate_box)
(cd phase2_finetune     && python test_sam2.py --checkpoint checkpoints/sam2_ct_mri/best --out results/sam2_test)
(cd phase3_distillation && python train_point_prompt_large.py --cache-dir ../data/multimodal_cache_256 \
    --out-dir runs_point/convnext_t_2click_gt)
bash run_test_all.sh   # from the repository root: test every model
```

Each phase folder has a README with its commands ([Phase 1](phase1_benchmark/README.md),
[Phase 2](phase2_finetune/README.md), [Phase 3](phase3_distillation/README.md)), and every script
documents its options in its header (`python <script> --help`).

## Live demo

A small web app that runs the trained models on a CT or MRI NIfTI and shows the predictions
next to the scan. All panels share one slice position, so scrolling any of them (or the slider)
moves every prediction with it.

```bash
# from the project root, in the environment you trained with (torch, nibabel, numpy, scipy)
python demo.py
# then open http://127.0.0.1:7860
```

No extra packages are needed: the server is Python's standard library and the inference code is
`phase3_distillation/multimodal_seg` with exactly the preprocessing of `predict_nifti.py` (HU
window / MRI percentile clip, acquisition-plane slicing, centre-pad + resize, 2.5D context).

What you can do:

* **Load a scan**: drag a `.nii` / `.nii.gz` onto the page, or pick a held-out test case. The test
  cases come from `data/multimodal_cache_*/index.json` (split = test) and load with their ground
  truth, so every panel shows Dice and HD95 live.
* **Pick models**: every `phase3_distillation/runs/<group>/<run>/` with `config.json` + `best.pt`
  is listed, with its test Dice from `phase3_distillation/results/*/leaderboard.csv` when one
  exists. Tick several to compare them side by side; each runs once per scan and is cached.
* **Click-prompted models**: every `phase3_distillation/runs_point/<run>/` is listed in its own
  group. Tick one, then click the middle of each kidney on an axial slice (up to two clicks per
  slice); every ticked click model segments that slice. Click a marker to remove it, or press C to
  clear the slice. With a ground truth loaded, "Click every kidney slice from the ground truth"
  places one oracle click per kidney on every kidney slice, as in the test protocol, and the panels
  show 3D Dice. With hand-placed clicks, Dice covers only the clicked slices.
* **Scroll**: mouse wheel over any panel, arrow keys, the slider, or click/drag on the strip above
  the slider. The strip plots predicted kidney area per slice for every model (ground truth as the
  shaded area), so you can see where the models disagree and jump there. Space plays through the
  stack.
* **Planes**: axial / coronal / sagittal (keys 1, 2, 3). The dot marks the plane the models
  segment in; the other two are reslices of the 3D prediction.
* **Display**: threshold (instant preview while dragging, scores update on release), keep the two
  largest components, fill / outline / probability heat map / error map (correct, extra, missed)
  against the ground truth, overlay opacity.
* **Ground truth for your own scan**: "Add a ground-truth mask" accepts a NIfTI on the same grid.
  AbdomenCT-1K-style multi-label CT masks use label 2; anything else uses label > 0.
* **Download**: the arrow on a model panel saves its mask as `.nii.gz` in the scan's original
  orientation and header, with the current threshold and post-processing.

Options:

```bash
python demo.py --host 0.0.0.0 --port 7860   # let other machines on your network open it
python demo.py --device cpu                  # or cuda:1, mps
python demo.py --amp bf16                    # faster on GPU (default matches predict_nifti.py)
python demo.py --tta                         # flip test-time augmentation
python demo.py --click-raw                   # click models without their TTA / keep-clicked extras (~3x faster)
python demo.py --max-display-voxels 40000000 # browser memory cap; bigger scans are shown downsampled
```

Very large scans (for example 512 × 512 × 1000 CT) are shown downsampled in the browser to stay
responsive; inference, Dice, volume and the downloaded mask always use the full-resolution grid.

To share the demo outside your network, run it with `--host 0.0.0.0` behind a tunnel such as
`cloudflared tunnel --url http://localhost:7860` or `ngrok http 7860`.
