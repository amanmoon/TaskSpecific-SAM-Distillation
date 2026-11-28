# Click U-Net v3: one CT + MRI model, and what moves MRI

`train_point_prompt_v3.py` trains **one** click model for CT and MRI. It reads CT at its native 512 px
(the change that took CT from 0.963 to 0.973 in v2) and MRI at 256 px, with 256 px training windows so
every batch mixes both. Every other change sits behind a flag. We trained six variants, each changing one thing compared with `v3_base`, for 24 000 steps each with the
same split and seed. All are tested on the 71 CT and 94 MRI axial test volumes with the benchmark
protocol: one oracle click per kidney piece at its centre on every kidney slice, and Dice per volume
at native resolution.

**Result.** One model now does both modalities with no loss on MRI and 0.002 on CT. With one click per
kidney, no change in data, input, loss or encoder improved MRI. Correction clicks did: `v3_corr` reaches
**MRI 0.933** and **CT 0.974** with up to three correction clicks per slice.

## 1. One click per kidney

| Run | Change vs `v3_base` | CT Dice | MRI Dice | MRI vs `v3_base` (95% CI) | Wilcoxon p | Best step |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `v3_base` | one model: CT at 512 px, MRI at 256 px, 3 slices, ConvNeXt-Tiny | 0.9715 | **0.9059** | – | – | 12 000 |
| `v3_corr` | trained with correction clicks (scored here without any) | 0.9716 | 0.9033 | −0.0027 (−0.0082 to +0.0016) | 0.55 | 16 000 |
| `v3_allplanes` | + 179 MRI volumes acquired coronally / sagittally | 0.9716 | 0.9030 | −0.0030 (−0.0079 to +0.0010) | 0.21 | 18 000 |
| `v3_ctx2` | 5 slices in instead of 3 | 0.9717 | 0.9033 | −0.0027 (−0.0079 to +0.0017) | 0.55 | 16 000 |
| `v3_boundary` | + boundary loss (weighs errors far from the true border) | 0.9716 | 0.9034 | −0.0025 (−0.0050 to −0.0005) | 0.44 | 12 000 |
| `v3_swin` | Swin-T encoder (transformer) instead of ConvNeXt-Tiny | **0.9724** | 0.9012 | −0.0047 (−0.0114 to +0.0009) | 0.44 | 22 000 |
| `convnext_t_v2` | reference: v2, CT + MRI at 256 px | 0.9653 | 0.9064 | +0.0004 (−0.0045 to +0.0042) | 0.004 | 20 000 |
| `convnext_t_v2_ct512` | reference: v2, CT only at 512 px | 0.9733 | – | – | – | 14 000 |

* **CT.** Every v3 variant scores 0.9715–0.9724. Reading CT at 512 px inside one CT + MRI model costs
  0.0018 against the CT-only model (better on 20 / worse on 51, p = 0.0002), and gains 0.0062 over v2 at
  256 px.
* **MRI.** `v3_base` has the same mean MRI Dice as v2 at 256 px; v2 is slightly ahead on 62 of 94
  volumes (p = 0.004) and behind on the rest, so sharing one model with CT costs MRI almost nothing.
* **MRI experiments.** Validation MRI peaked at 0.911–0.914 for every variant (`history.csv`) and test MRI is
  0.901–0.906. None of the changes is significantly better than `v3_base`; the boundary loss is slightly
  worse by its bootstrap interval. More MRI patients, more slices, a loss that weighs big misses and a
  transformer encoder do not fix what limits one-click MRI (§3).

## 2. Correction clicks

`v3_corr` is trained with simulated corrections. After the first click per kidney, the model is run, a
click goes to the middle of its biggest mistake (positive in missed kidney, negative in a false one),
and this repeats up to three times. In the test an oracle does the same on every kidney slice that
still has an error of at least 3 × 3 px (on a 256 px grid).

| `v3_corr` | 1 click per kidney | + 1 correction per slice | + 2 | + 3 |
| :--- | ---: | ---: | ---: | ---: |
| MRI Dice | 0.903 | 0.919 | 0.928 | **0.933** |
| MRI clicks per volume | 58 | 77 | 90 | 99 |
| CT Dice | 0.972 | 0.974 | 0.974 | **0.974** |
| CT clicks per volume | 81 | 86 | 86 | 87 |

* **Against `v3_base` with one click:** MRI +0.013, +0.022 and +0.027 after one, two and three
  corrections per slice. At three, the 95% CI is +0.019 to +0.035, 89 of 94 volumes are better and
  p < 10⁻¹². CT gains +0.003 (63 of 71 volumes better).
* **Cost:** about 41 extra clicks per MRI volume (1.2 per kidney slice) and 6 per CT volume. CT is
  mostly right after one click, so few CT slices get a correction.
* **The hardest MRI volumes gain most.** s0015 (enlarged kidney) 0.69 → 0.87, s1126 (renal sinus)
  0.72 → 0.87, s0644 0.76 → 0.91, s0466 0.74 → 0.94. MRI volumes below 0.85 Dice drop from 12 to 3,
  and volumes at 0.95 or above rise from 23 to 38. MRI volumes with ≥ 10 kidney slices reach 0.941
  (`v3_base`: 0.917); volumes cut by the field of view (< 10 slices) reach 0.882 (`v3_base`: 0.841).
* **Training time:** simulating the user runs the model up to three extra times per slice, so
  `v3_corr` took 4.6 h against 2.3 h for `v3_base`.

The same model without corrections is within noise of `v3_base` (0.903 vs 0.906 MRI), so `v3_corr` is
the one model to use: one click per kidney when that is enough, corrections where it is not.

## 3. Why one-click MRI stays near 0.906

From the per-case results of `v3_base`:

* **Very large kidneys drawn too small:** s0015 (recall 0.53) and s0644 (recall 0.65), both with
  about 130 kidney slices.
* **Extra tissue at the hilum:** the label leaves the renal sinus out of some volumes and the model
  fills it (s1126 precision 0.58, s0241 0.70). The convention cannot be seen in the image.
* **Kidneys cut by the field of view:** the 14 volumes with fewer than 10 kidney slices average 0.841
  Dice, the other 80 average 0.917; six of the ten worst volumes have 2–5 kidney slices.
* **Not resolution:** for `convnext_t_2click_gt`, only 35 % of the wrong MRI voxels touch the kidney
  boundary (CT: 70 %; `results/diagnosis_point_unet/error_distance_test.csv`).

One click cannot tell the model a kidney's real extent or which convention the label follows; a
correction click can. With three per slice, s0015's recall rises from 0.53 to 0.77 and s1126's
precision from 0.58 to 0.80.

## 4. Options not run

`lovasz`, `focal`, `ds` (deep supervision), `convnext_s` and `mri384` (MRI at 384 px, about 30 GB of
extra cache) are available as flags but were not trained. Averaging finished runs is in
`ensemble_click_runs.py`. Given §1, expect little from them on one-click MRI.

## 5. Reproduce

```bash
# from phase3_distillation/, like every command in this file; needs the 512 px CT cache and the
# coverage targets of both caches (see the Phase 3 README)
V3="--ct-cache ../data/multimodal_cache_512_ct --mri-cache ../data/multimodal_cache_256 --iters 24000"
python train_point_prompt_v3.py $V3 --out-dir runs_point/v3_base
python train_point_prompt_v3.py $V3 --prompt corrective --out-dir runs_point/v3_corr
python train_point_prompt_v3.py $V3 --train-planes axial coronal sagittal --out-dir runs_point/v3_allplanes
python train_point_prompt_v3.py $V3 --context 2 --out-dir runs_point/v3_ctx2
python train_point_prompt_v3.py $V3 --loss bce_dice_boundary --out-dir runs_point/v3_boundary
python train_point_prompt_v3.py $V3 --encoder swin_t --out-dir runs_point/v3_swin

# options that were not trained, e.g.
python train_point_prompt_v3.py $V3 --loss bce_lovasz --out-dir runs_point/v3_lovasz
python train_point_prompt_v3.py $V3 --encoder convnext_small --out-dir runs_point/v3_convnext_s

# average finished runs into one model and test it
python ensemble_click_runs.py --runs runs_point/v3_base runs_point/v3_corr --out-dir runs_point/v3_ensemble
```

Results table: [`results/click_v3/RESULTS.md`](results/click_v3/RESULTS.md) (`summarize_click_runs.py`).
For HD95 and paired tests of chosen runs:

```bash
python benchmark_click_models.py --cache-dir ../data/multimodal_cache_256 \
    --runs runs_point/convnext_t_v2 runs_point/v3_base runs_point/v3_corr --out-dir results/click_v3_bench \
    --compare convnext_t_v2:v3_base v3_base:v3_corr
```

An earlier CPU check, a decoder-only fine-tune of `convnext_t_v2` on 25 MRI test volumes, pointed the
same way (0.921 → 0.933 with three corrections per slice): `results/click_v3_cpu_check/`.
