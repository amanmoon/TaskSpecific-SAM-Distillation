# Task-Specific Distillation of SAM2 for Cross-Modality Medical Segmentation

[![Status](https://img.shields.io/badge/Project_Status-Testing_Complete-green.svg)](#project-status)
[![Base Model](https://img.shields.io/badge/Teacher_Model-SAM2.1--Hiera--Large-blue.svg)](https://huggingface.co/facebook/sam2.1-hiera-large)
[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange.svg)](requirements.txt)

> **Project overview:** Distil a fine-tuned **SAM2 (Segment Anything Model 2)** foundation model into
> compact students that segment the kidneys on both CT and MRI with one network.
>
> Two kinds of student are trained: **prompt-free** students that segment a whole volume from the image
> alone, and **click-prompted** students that segment an axial slice from one click per kidney (the
> latest also take correction clicks). All models are tested on the same held-out split; see
> [Test results](#test-results).

**Best model:** Click U-Net v3 with correction clicks (`phase3_distillation/runs_point/v3_corr`,
32 M parameters), one network for CT and MRI. With one click per kidney it scores CT **0.972** /
MRI **0.903** Dice; with up to three correction clicks per slice, CT **0.974** / MRI **0.933**.

---

## Project status

- [x] **Phase 1: Zero-shot SAM2 benchmark** ([`phase1_benchmark/`](phase1_benchmark/README.md)): SAM2.1-Hiera-L on 50 CT and 50 MRI cases with box and point prompts.
- [x] **Phase 2: Teacher fine-tuning** ([`phase2_finetune/`](phase2_finetune/README.md)): SAM2.1-Hiera-L fine-tuned on CT + MRI (test Dice 0.970 CT, 0.913 MRI with a box per kidney).
- [x] **Phase 3: Prompt-free students** ([`phase3_distillation/`](phase3_distillation/README.md)): 2.5D students distilled with several KD methods and architectures.
- [x] **Click-prompted students** ([`phase3_distillation/`](phase3_distillation/README.md#click-prompted-students)): from distilled U-Nets to Click U-Net v3, one CT + MRI model with correction clicks.
- [x] **Phase 4: 4-way evaluation**: zero-shot SAM2, fine-tuned teacher, scratch and distilled students on one test split ([`run_test_all.sh`](run_test_all.sh)).
- [ ] **Cross-modality transfer**: CT ↔ MRI zero-shot transfer not run.
- [x] **Phase 5: Live demo and report**: [`demo.py`](demo.py) and the final report and presentation in [`report/`](report/).

## Datasets

1. **CT:** [AbdomenCT-1K](https://github.com/MIC-DKFZ/AbdomenCT-1K) (Subtask 1, kidney label).
2. **MRI:** TotalSegmentator-MRI v300 (left / right kidney labels), from the
   [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) project.

Neither dataset is in this repository; place them under `data/CT/` and `data/MRI/` as shown in
[Repository structure](#repository-structure).

---

## Test results

Every model was tested on the Phase 3 test split (72 CT and 142 MRI volumes, split per case with
seed 42), per volume at native resolution. The table uses the **71 CT and 94 MRI axial volumes** that
every model was tested on, because the click students are axial-only. Prompted models (click students
and SAM2) get an oracle prompt from the ground truth on every kidney slice and are scored there;
prompt-free students must also find the kidney slices.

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
| U-Net, logit KD (Phase 3) | image only | 7.8 | 0.953 | 0.850 | 25.0 | 5 |
| U-Net, scratch (no distillation) | image only | 7.8 | 0.951 | 0.846 | 20.4 | 5 |
| Mobile U-Net, logit KD (stopped at 14 000 of 40 000 iterations) | image only | 1.3 | 0.949 | 0.799 | 56.9 | 6 |
| SAM2.1-L zero-shot | 1 point per kidney (best of 3 masks) | 216.9 | 0.892 | 0.425 | 87.3 | 54 |

v3 runs were scored by their own test, which uses the protocol and volumes of
`benchmark_click_models.py` (it reproduces those Dice values exactly) but does not compute HD95.

**4-way comparison** on the full test split (all slice planes, 72 CT and 142 MRI volumes):

| Model | Prompt | CT Dice | MRI Dice |
| :--- | :--- | ---: | ---: |
| Zero-shot SAM2.1-L | GT box per kidney | 0.948 | 0.863 |
| Fine-tuned SAM2.1-L teacher | GT box per kidney | 0.970 | 0.913 |
| Student from scratch (U-Net, 7.8 M) | image only | 0.938 | 0.771 |
| Distilled student (ResEnc U-Net, 15.6 M) | image only | 0.946 | 0.792 |

Coronal and sagittal MRI remain the prompt-free students' weak spot.

**Findings**

1. **Correction clicks are what lift MRI.** With up to three correction clicks per slice, `v3_corr` raises
   MRI from 0.906 (`v3_base`) to 0.933 (+0.027, 95% CI +0.019 to +0.035, better on 89 of 94 volumes) and
   CT from 0.971 to 0.974. That costs about 41 extra clicks per MRI volume (1.2 per kidney slice) and 6
   per CT volume. MRI then lands slightly above the SAM2 teacher with a GT box (0.928; different prompts,
   not tested for significance).
2. **One model for CT and MRI costs little.** `v3_base` reads CT at its native 512 px and MRI at 256 px:
   CT 0.971 (0.002 below the CT-only 512 px model, p = 0.0002) and MRI 0.906 (the same mean as v2).
3. **With one click, nothing else helped MRI.** More MRI patients (all acquisition planes), 5 input slices,
   a boundary loss, a Swin-T encoder and training with correction clicks all scored MRI 0.901–0.903
   against 0.906 for `v3_base`; none of the differences is significant. One-click MRI is limited by its
   labels: enlarged kidneys drawn too small, the renal sinus left out of some labels, kidneys cut by
   the field of view ([`MRI_v3.md`](phase3_distillation/MRI_v3.md)).
4. **Native resolution is what helped CT.** Most CT errors were a one-pixel band along the boundary,
   and the 256 px grid halves the 512 px CT slices. Reading CT at 512 px took CT from 0.963 to 0.973
   (+0.0105, better on 53 of 71 volumes; [`DIAGNOSIS_point_unet.md`](phase3_distillation/DIAGNOSIS_point_unet.md)).
5. **One click per kidney is worth about 0.05 MRI Dice** over the best prompt-free student.
6. **For click models, ground truth beats distillation.** The distilled click U-Net is 0.012 MRI Dice below
   the same U-Net trained on ground truth (p = 0.0003). An ImageNet ConvNeXt-Tiny encoder adds about
   0.010 MRI Dice (p = 0.055).
7. **All click students beat the SAM2 teacher given the same one point per kidney** on MRI (ConvNeXt
   +0.035, better on 73 of 94 volumes); the teacher was trained with boxes or three points.
8. **Fine-tuning SAM2** adds 0.022 CT and 0.050 MRI Dice with boxes. With one point, zero-shot SAM2 fails
   on MRI (90 of 142 volumes below 0.5).
9. **Among prompt-free architectures**, only ResEnc's CT gain over the U-Net (+0.006) is significant on test.

**Caveats.** Phase 2 held out only the first 50 cases of each dataset, so the SAM2 teacher was
fine-tuned on 22 CT and 107 MRI of the 214 Phase 3 test volumes; the students never saw any test
volume, and on the volumes the teacher never saw the ranking above holds. The ConvNeXt, v2 and v3
click models were designed after the earlier click models' test results were known. Correction clicks
in the test are placed by an oracle at the centre of the biggest remaining error on each slice. Every
model is a single run (seed 42); differences of about 0.002 Dice are noise.

Full tables and paired tests (bootstrap CI + Wilcoxon):
[`TEST_ALL.md`](phase3_distillation/results/test_all_256/TEST_ALL.md) (all models up to
`convnext_t_2click_gt`), [`click_v2_ct512`](phase3_distillation/results/click_v2_ct512/BENCHMARK.md) and
[`click_v2_256`](phase3_distillation/results/click_v2_256/BENCHMARK.md) (v2), and
[`click_v3/RESULTS.md`](phase3_distillation/results/click_v3/RESULTS.md) (v3).

```bash
bash run_test_all.sh                              # prompt-free, click and SAM2 tests + combined report
SKIP_SAM2=1 bash run_test_all.sh                  # students only
SAM2_ARGS="--axial-only" bash run_test_all.sh     # SAM2 on axial volumes only
```

Finished runs are reused unless their checkpoint is newer; logs go to `phase3_distillation/logs/test_all_<date>/`.

### Phase 1: zero-shot SAM2

On 50 CT and 50 MRI cases, zero-shot SAM2.1-L works best with a separate box per kidney (CT 0.946,
MRI 0.918 Dice; box + 3 points: CT 0.949). One point per kidney fails on MRI (0.575), and so does one
box around both kidneys (MRI 0.372). Table, figures and per-case results:
[`phase1_benchmark/README.md`](phase1_benchmark/README.md).

---

## Click-prompted students

A click student segments **one axial slice** (v2 and v3 also read its neighbours) from **one click per
kidney**, given as a Gaussian heat map next to the image; clicking one kidney segments only that kidney.
`v3_corr` also takes **correction clicks**: a positive click where kidney is missing, a negative one where
the prediction is not kidney.

| Script (`phase3_distillation/`) | What it does |
| :--- | :--- |
| `train_point_prompt_v3.py` | Click U-Net v3: one CT + MRI model (CT at 512 px, MRI at 256 px), optional correction clicks, choice of encoder, loss and inputs |
| `../run_point_v3_experiments.sh` | Trains the v3 experiments one after another and writes `results/click_v3/RESULTS.md` |
| `predict_point_prompt.py` | Runs a click model on a NIfTI file: `--voxel I J K` per kidney, `--neg-voxel` for negative clicks |
| `benchmark_click_models.py` | 3D test with oracle clicks (centre or random pixel of each kidney) on the axial test volumes |
| `summarize_click_runs.py`, `ensemble_click_runs.py` | Results table of click runs; averaging of finished runs into one model |

The earlier click students (`distill_point_prompt.py`, `train_point_prompt_gt.py`,
`train_point_prompt_large.py`, `train_point_prompt_v2.py`) are described in the
[Phase 3 README](phase3_distillation/README.md#click-prompted-students).

```bash
cd phase3_distillation

# one CT + MRI model with correction clicks (about 4.6 h on one GPU); the experiment queue builds
# the 512 px CT cache it needs: bash ../run_point_v3_experiments.sh
python train_point_prompt_v3.py --ct-cache ../data/multimodal_cache_512_ct --mri-cache ../data/multimodal_cache_256 \
    --prompt corrective --out-dir runs_point/v3_corr

# segment one axial slice: one --voxel per kidney (voxel indices I J K of the input file);
# add --voxel / --neg-voxel on the same slice to correct the result
python predict_point_prompt.py --run runs_point/v3_corr --modality MRI --input scan.nii.gz \
    --voxel 120 150 40 --voxel 200 150 40 --output kidneys.nii.gz --png kidneys.png
```

---

## Running the code

```bash
python3.14 -m venv myevn          # any name works; myevn/ and myenv/ are git-ignored
source myevn/bin/activate
pip install -r requirements.txt
```

Each phase's scripts are run **from inside that phase's folder**; their default paths point to
`../data/` and to the other phases' outputs. Each phase folder has a README with its commands
([Phase 1](phase1_benchmark/README.md), [Phase 2](phase2_finetune/README.md),
[Phase 3](phase3_distillation/README.md)), and every script documents its options
(`python <script> --help`).

## Live demo

A small web app that runs the trained models on a CT or MRI NIfTI and shows the predictions next to
the scan. All panels share one slice position, so scrolling any of them (or the slider) moves every
prediction with it.

```bash
# from the project root, in the environment you trained with (torch, nibabel, numpy, scipy)
python demo.py
# then open http://127.0.0.1:7860
```

No extra packages are needed: the server is Python's standard library, and the inference code is
`phase3_distillation/multimodal_seg` with exactly the preprocessing used in training.

* **Load a scan**: drag a `.nii` / `.nii.gz` onto the page, or pick a held-out test case. Test cases
  load with their ground truth, so every panel shows Dice and HD95 live. An uploaded scan that is one
  of the dataset's images (the same file, even renamed, or a dataset file name such as
  `train_0040_0000.nii.gz`) gets its ground truth from `data/` automatically (`--no-auto-gt` turns
  this off); "Add a ground-truth mask" accepts any mask on the same grid.
* **Prompt-free models**: every `phase3_distillation/runs/<group>/<run>/` with `config.json` + `best.pt`
  is listed. Tick several to compare them side by side; each runs once per scan and is cached.
* **Click-prompted models**: every `phase3_distillation/runs_point/<run>/` is listed in its own group.
  Click the middle of each kidney on an axial slice; every ticked click model segments that slice.
  Click a marker to remove it, or press C to clear the slice. Models with correction clicks take more:
  click where kidney is missing, **Shift + click** where the prediction is not kidney (red marker).
  With a ground truth loaded, "Click every kidney slice from the ground truth" places one oracle click
  per kidney on every kidney slice, as in the test, and the panels show 3D Dice.
* **Scroll**: mouse wheel over any panel, arrow keys, the slider, or the strip above it, which plots the
  predicted kidney area per slice for every model (ground truth shaded). Space plays through the stack.
* **Planes**: axial / coronal / sagittal (keys 1, 2, 3); the dot marks the plane the models segment in.
* **Display**: threshold, keep the two largest components, fill / outline / probability / error map
  (correct, extra, missed), overlay opacity.
* **Download**: the arrow on a model panel saves its mask as `.nii.gz` in the scan's original
  orientation and header.

```bash
python demo.py --host 0.0.0.0 --port 7860   # let other machines on your network open it
python demo.py --device cpu                  # or cuda:1, mps
python demo.py --amp bf16                    # faster on GPU
python demo.py --tta                         # flip test-time augmentation for prompt-free models
python demo.py --click-raw                   # click models without their TTA / keep-clicked extras (~3x faster)
python demo.py --max-display-voxels 40000000 # browser memory cap; bigger scans are shown downsampled
```

Very large scans are shown downsampled in the browser; inference, Dice, volume and the downloaded mask
always use the full-resolution grid. To share the demo outside your network, put it behind a tunnel
such as `cloudflared tunnel --url http://localhost:7860` or `ngrok http 7860`.

---

## Repository structure

```text
├── demo.py, demo_static/        # live CT / MRI segmentation viewer
├── requirements.txt             # pinned environment (Python 3.14, PyTorch 2.14, CUDA 13)
├── run_test_all.sh              # test every model on the Phase 3 test split
├── run_point_v3_experiments.sh  # Click U-Net v3 experiments + results table
├── run_point_v2.sh, run_point_v2_ct512.sh   # Click U-Net v2 (256 px CT + MRI / 512 px CT)
├── run_distillation.sh, run_distill_experiments.sh, run_distill_methods.sh,
│   run_scratch_unet.sh, run_multimodal_benchmark.sh   # prompt-free training / benchmark runners
├── report/                      # final report and presentation (PDF)
├── data/                        # datasets and caches (git-ignored)
│   ├── CT/, MRI/                #   AbdomenCT-1K and TotalSegmentator-MRI
│   ├── multimodal_cache_256/    #   CT + MRI slice cache at 256 px
│   ├── multimodal_cache_512_ct/ #   CT slice cache at native 512 px (v2 / v3 click models)
│   └── teacher_masks_256/, teacher_norm.json   # SAM2 teacher outputs for distillation
├── phase1_benchmark/            # Phase 1: zero-shot SAM2 benchmark
├── phase2_finetune/             # Phase 2: fine-tuning the SAM2 teacher
└── phase3_distillation/         # Phase 3: students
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
| All code, runner scripts, READMEs, the report | `data/` (datasets, slice caches, teacher masks) |
| Per-run `config.json`, `history.csv`, `train_summary.json`, test metrics | Model weights: `*.pt`, `*.safetensors` (up to 870 MB each) |
| Benchmark tables (`*.md`, `*.csv`) and figures (`*.png`) | Training / test logs, archives (`*.zip`), virtual environments |

To run inference, the demo or the tests, either retrain the runs (every run folder's `config.json`
holds its exact arguments) or copy the weights into the same folders:
`phase2_finetune/checkpoints/sam2_ct_mri/best/model.safetensors` for the teacher,
`phase3_distillation/runs*/.../best.pt` for the students.
