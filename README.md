# Task-Specific Distillation of SAM2 for Cross-Modality Medical Segmentation

[![Status](https://img.shields.io/badge/Project_Status-In_Progress_(Benchmarking_Done)-orange.svg)](#project-status)
[![Base Model](https://img.shields.io/badge/Teacher_Model-SAM2.1--Hiera--Large-blue.svg)](https://huggingface.co/facebook/sam2.1-hiera-large)

> **Project Overview:** Distill a fine-tuned **SAM2 (Segment Anything Model 2)** foundation model into a compact, lightweight student architecture for cross-modality (CT & MRI) kidney segmentation without requiring full retraining for each modality.

---

## Project Status

- [x] **Phase 1: Foundation Model Benchmarking** — Evaluated zero-shot SAM2 (`facebook/sam2.1-hiera-large`) across CT and MRI datasets with various prompt strategies.
- [ ] **Phase 2: Teacher Fine-Tuning** — Fine-tune SAM2 for multi-modal kidney segmentation.
- [ ] **Phase 3: Student Distillation** — Train a lightweight student model via knowledge distillation.
- [ ] **Phase 4: 4-Way Evaluation & Cross-Modality Transfer** — Compare models and evaluate CT $\leftrightarrow$ MRI zero-shot transfer.
- [ ] **Phase 5: Interactive Interface & Report** — Deploy test interface and finalize stage-wise report.

---

## Datasets & Preprocessing

The project utilizes two 3D abdominal imaging modalities targeting kidney segmentation:

1. **CT Modality:** [AbdomenCT-1K](https://github.com/MIC-DKFZ/AbdomenCT-1K).
2. **MRI Modality:** Multi-Modal Kidney MRI Dataset.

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
| <img src="results/images/MRI/seprate_box/mri.png" width="220"/> | <img src="results/images/MRI/seprate_box/ground_truth.png" width="220"/> | <img src="results/images/MRI/seprate_box/predicted.png" width="220"/> |

#### CT Slice Benchmark (Separate Box + Points)
| CT Image | Ground Truth | SAM2 Prediction |
| :---: | :---: | :---: |
| <img src="results/images/CT/seprate_box_and_point/mri.png" width="220"/> | <img src="results/images/CT/seprate_box_and_point/ground_truth.png" width="220"/> | <img src="results/images/CT/seprate_box_and_point/predicted.png" width="220"/> |

Detailed benchmarking breakdown and individual per-case results can be found in [`SAM2_bench.md`](file:///home/amanmoon/Desktop/programming/TaskSpecific-SAM-Distillation/SAM2_bench.md).

---

## Target 4-Way Model Comparison & Roadmap

To establish distillation efficacy, four model variants will be compared using 3D Volume **Dice Coefficient** and **IoU (Jaccard Index)**:

```mermaid
graph TD
    A[Pretrained SAM2] -->|1. Zero-Shot Baseline| B(Zero-Shot SAM2 Benchmark ✅)
    A -->|2. Task Fine-Tuning| C(Fine-Tuned Teacher Model ⏳)
    C -->|3. Knowledge Distillation| D(Distilled Lightweight Student ⏳)
    E[Scratch Architecture] -->|4. Direct Training| F(Student Trained From Scratch ⏳)
```

1. **Zero-Shot SAM2 Foundation Model** *(Baseline completed)*
2. **Fine-Tuned SAM2 Teacher** *(Fine-tuned on CT + MRI kidney datasets)*
3. **Lightweight Student (Scratch)** *(Trained directly without distillation)*
4. **Lightweight Student (Distilled)** *(Trained via feature & logit distillation from Teacher)*

### Cross-Modality Generalization Evaluation
- **CT $\rightarrow$ MRI Transfer**: Train/distill on CT, evaluate zero-shot performance on MRI.
- **MRI $\rightarrow$ CT Transfer**: Train/distill on MRI, evaluate zero-shot performance on CT.

---

## Planned Deliverables

1. **Preprocessed Dataset**: Multi-modal CT & MRI dataset splits for kidney segmentation.
2. **Fine-Tuned Teacher**: Fine-tuned SAM2 weights & training pipeline.
3. **Compact Student Model**: Lightweight segmentation student model and distillation scripts.
4. **Experimental Results**: Complete 4-way performance table & cross-modality transfer trade-off analysis.
5. **Interactive Testing UI**: User interface to upload CT/MRI scans and run real-time inference.
6. **Stage-Wise Technical Report**: Comprehensive documentation of methodology, dataset curation, experiments, and UI design.

---

## Repository Structure

```text
├── data/
│   ├── CT/                  # AbdomenCT-1K kidney CT dataset
│   └── MRI/                 # Kidney MRI dataset
├── results/
│   ├── CT/                  # Zero-shot CT benchmark CSVs & predictions
│   ├── MRI/                 # Zero-shot MRI benchmark CSVs & predictions
│   └── images/              # Visual qualitative outputs
├── benchmark_CT.py          # CT zero-shot SAM2 benchmarking script
├── benchmark_MRI.py          # MRI zero-shot SAM2 benchmarking script
├── SAM2_bench.md            # Detailed benchmark metrics report
└── README.md                # Project documentation
```
