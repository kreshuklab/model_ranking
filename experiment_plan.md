# Experiment plan

Additional experiments on consistency-based model ranking (CMR) for the mitochondria segmentation task. They test how design choices in the consistency score affect how well CMR ranks models **without ground truth**.

Every experiment is evaluated the same way:
1. Score each candidate model on each target dataset with CMR.
2. Rank the models by that score.
3. Compare that ranking with the ground-truth ranking, which is the foreground F1 score of the **unperturbed** prediction against the GT annotation (two variants, see "Ground truth score").

Experiments: **A1** augmentation bias check, **M1** ranking evaluation metrics, **E1–E4** perturbation strategy, **E5** evaluation set size. Expanding the model set is deferred (see "Deferred" at the end). Code changes **S1–S8** are specified in [script_plan.md](script_plan.md) and summarised under "Code changes needed" below.

---

## Common protocol (applies to every experiment unless overridden)

| Item | Setting |
|---|---|
| Target datasets (ranked on) | EPFL, Hmito, Rmito, using the **held-out test split** only (paths and ROIs in "Target data" below) |
| Source datasets (models trained on) | EPFL, Hmito, Rmito, VNC (VNC is source only, with no target evaluation) |
| Candidate models | All 15 models in the table below, for every target. **In-domain models (source = target) are included**, because ranking is done on the held-out test split that none of the models were trained on. |
| Ground truth score | Foreground F1 of the unperturbed prediction (`none` output), in **two variants, both reported**: **(a) F1 excluding empty patches**, the mean of per-patch F1 over patches whose GT contains foreground; **(b) pooled F1 over all patches**, one F1 from TP, FP and FN summed over every patch. Per-patch F1 is undefined on patches without GT foreground (the current code sets it to 0 for every model), so false positives there are ignored by (a) and counted only by (b). Both are derived from per-patch TP/FP/FN counts (S8). Every ranking metric is computed against both. |
| Task | **Semantic** (binary foreground) segmentation of mitochondria only (`segmentation_mode: semantic`). Instance metrics such as Adapted Rand Error are not used. |
| Sample | One patch from the slice builder, stored with its location (`patch_index`). Currently 2D 256 × 256 patches (counts in "Target data" below). The pipeline and analysis must also work with 3D patches. |
| Consistency metrics | **NHD** and **EI**, both computed in every experiment and reported side by side. Neither is the primary metric. (See "Consistency metrics" below.) |
| Consistency unit | One pairwise score per sample (unperturbed vs perturbed prediction), then the median over samples gives the dataset-level score |
| Ranking unit | For each target, rank all candidate models by dataset-level consistency |
| Reference arm ("paper setting") | Gaussian noise with σ ~ U[0.05, 0.2] drawn per sample (`gauss: [[0.05, 0.2]]`), 1 perturbed set, full dataset, **perturbation seed 0**. E1 uses seeds 0–9, so the reference arm is also E1's seed 0. |
| Reporting | Per target, plus mean ± std across targets. Where seeds exist, also mean ± std across seeds |

### Target data

All paths are relative to `data_base_path: /scratch/talks/data`. All data is at the MitoEM xy pixel size of **8 nm**: EPFL was rescaled from 5 nm by 0.625 (768 × 1024 → 480 × 640 slices; identical to the `testing_*` datasets in `EPFL/source_mitoEM_true.h5`), Hmito/Rmito are natively 8 nm, and the VNC models were trained on VNC rescaled to 8 nm. Pixel size is therefore not part of the distribution shift.

| Target | File | Datasets | Volume (z, y, x) | ROI | Patch set | 256² patches | Patches without GT foreground |
|---|---|---|---|---|---|---|---|
| EPFL | `/EPFL/test.h5` | `raw` (float32), `labels` (0/1) | 125 × 480 × 640 | `[[0, 125], [0, 480], [0, 640]]` (whole volume) | `EPFL_p256` | 750 (6 per slice) | 38 (5%) |
| Hmito | `/Hmito/test_converted.h5` | `raw` (uint8), `labels` (0/1) | 150 × 4096 × 4096 | `[[0, 150], [0, 1280], [0, 1280]]` | `Hmito_p256` | 3750 (25 per slice) | 194 (5%) |
| Rmito | `/Rmito/test_converted.h5` | `raw` (uint8), `labels` (0/1) | 150 × 4096 × 4096 | `[[0, 150], [0, 1280], [0, 1280]]` | `Rmito_p256` | 3750 (25 per slice) | 212 (6%) |

- **No overlap with training data.** The models were trained and validated on separate files: EPFL on `EPFL/train.h5` / `val.h5`; Hmito and Rmito on `train.h5` (ROI `[0:300, 0:1024, 0:1024]`) / `val.h5`. The test files are never used in training.
- **VNC is source only**, so no VNC data is needed. (VNC training data: `/VNC/resized_pixels/source_mitoEM_true.h5`, datasets `resized_raw` / `resized_labels`; the `/scratch/talks/data/VNC` folder is currently empty, which only matters for retraining.)
- **Hmito/Rmito ROI** is one 1280 × 1280 corner, about 10% of each test volume, which keeps a prediction file at about 1 GB (full slices would give 38,400 patches and about 10 GB). Revisit only if E5 shows that more patches help.
- **EPFL edge patches overlap.** 480 and 640 are not multiples of 256, so the slice builder shifts the last patch inwards: patches start at y = 0, 224 and x = 0, 256, 384. All patches are full 256 × 256 (no problem for UNETR), but overlapping pixels count twice in pooled F1 and in the consistency median. Accepted.
- **Normalisation** is the same for all targets: `Normalize` with `global_normalization: true`.

### Consistency metrics

Both metrics compare the unperturbed and perturbed foreground probability maps of a sample. They are computed only inside a **consistency mask**: the union of pixels with probability > `mask_threshold` (0.5) in either prediction (`get_mask` in [src/model_ranking/metrics/_utils.py](src/model_ranking/metrics/_utils.py)).

| | NHD (normalised Hamming distance) | EI (effective invariance) |
|---|---|---|
| Config `name` | `Hamming-Distance` | `EI` |
| Suggested `save_key` | `NHD_consis` | `EI_consis` |
| Per-sample score | Fraction of masked pixels whose thresholded (0.5) class differs between the two predictions | Mean over masked pixels of √(p_unpert · p_pert) for pixels that keep their class (p is the confidence of that class), 0 for pixels that flip |
| Uses | Hard labels only | Hard labels and soft confidence |
| Better = | **Lower** | **Higher** |
| Implementation | `HammingDistanceEval` | `EffectiveInvarianceEval`, `calculate_EI_binary` in [src/model_ranking/metrics/consistency.py](src/model_ranking/metrics/consistency.py) |

- **Sign convention:** NHD and EI point in opposite directions. Convert in one place (rank on 1 − NHD) so the ranking and selection code always treats higher = more consistent. Selection metrics (top-k, regret) are wrong if this is missed.
- **No extra inference cost:** consistency is computed afterwards from the saved predictions, so getting both metrics means running `batch_consistency_evaluate.py` twice per arm with different `consistency_settings`. Perturbed predictions only need to be generated once.
- **Empty masks give NaN:** if neither prediction has any foreground in a sample, both metrics return NaN and the sample is dropped by the median. Record the number of NaN samples per model–target pair. A model that predicts almost no mitochondria is scored on very few samples, which can make it look artificially consistent. This also matters for the patch subsets in E5.
- **Optional (`bckg_consistency: true`):** computes consistency on the background class instead. This is not part of the main plan.

Example `consistency_settings` for the meta config:

```yaml
consistency_settings:
  name: Hamming-Distance   # or: EI
  save_key: NHD_consis      # or: EI_consis
  save_mask: False
  mask_threshold: 0.5
  overwrite_score: False
```

**Ranking size:** 15 candidate models per target × 3 targets = 45 model–target pairs per arm. Rank correlations are meaningful at this size. By chance alone, top-1 accuracy is 1/15 ≈ 7% and best-in-top-3 is 3/15 = 20%. Still report every metric next to its **random-ranking baseline**, because there are only 3 targets.

### Candidate models

All models live under `/g/kreshuk/talks/segmentation_ModelSelection/experiments/<Source>/BatchNorm/<model>/`. Each folder holds `best_checkpoint.pytorch`, `last_checkpoint.pytorch` and `train_config.yml`. Use `best_checkpoint`. All models are 2D, trained on 256×256 patches, 1 input channel and 1 sigmoid output.

| Source | Model | Architecture | Intensity aug. in training | Loss | Notes |
|---|---|---|---|---|---|
| EPFL | E_model5 | UNet2D, f_maps 32, `bcr` | Yes | BCEDice | 6000 iterations |
| EPFL | E_model_NA2 | UNet2D, f_maps 32, `bcr` | **No** | BCEDice | 3000 iterations (half of E_model5), dropout 0 |
| EPFL | E_model_Res1 | ResidualUNet2D, f_maps 64, `bcr` | Yes | BCEDice | |
| EPFL | E_model_Unetr2 | UNETR (`UnetrWrapper`, ViT-B: hidden 768, 12 heads, feature size 16, batch norm) | Yes | BCEDice | |
| Hmito | Hm_model4 | UNet2D, f_maps 32, `bcr` | Yes | Dice | |
| Hmito | Hm_model_NA2 | UNet2D, f_maps 32, `bcr` | **No** | Dice | dropout 0 |
| Hmito | Hm_model_Res1 | ResidualUNet2D, f_maps 64, `bcr` | Yes | Dice | |
| Hmito | Hm_model_Unetr2 | UNETR | Yes | Dice | |
| Rmito | Rm_model4 | UNet2D, f_maps 32, `bcr` | Yes | Dice | |
| Rmito | Rm_model_NA2 | UNet2D, f_maps 32, `bcr` | **No** | Dice | dropout 0 |
| Rmito | Rm_model_Res1 | ResidualUNet2D, f_maps 64, `bcr` | Yes | Dice | |
| Rmito | Rm_model_Unetr2 | UNETR | Yes | Dice | |
| VNC | V_model2 | UNet2D, f_maps 32, `bcr` | Yes | Dice | Trained on `VNC/resized_pixels/source_mitoEM_true.h5` |
| VNC | V_model_NA2 | UNet2D, f_maps 32, `bcr` | **No** | Dice | dropout 0 |
| VNC | V_model_Res1 | ResidualUNet2D, f_maps 64, `bcr` | Yes | Dice | No UNETR for VNC |

"Intensity aug." is the training augmentation, each applied with probability 0.3: contrast α ∈ [0.5, 2], brightness α ∈ [0, 0.3], gamma ∈ [0.2, 2], Gaussian noise σ ∈ [0, 0.3].

### Training augmentation (deliberate design factor)

The model set **deliberately** mixes models trained with and without intensity augmentation. The goal is to test how CMR ranks models relative to each other when some were trained to be invariant to the perturbations used for scoring.

- 11 of the 15 models were trained with Gaussian noise up to σ = 0.3, plus brightness, contrast and gamma augmentation. The CMR perturbations (Gaussian σ ∈ [0.05, 0.2]; brightness/contrast in E4) fall inside those training ranges.
- The 4 `*_NA2` models (one per source) were trained without intensity augmentation. Each has an architecture-matched augmented twin: `E_model5`, `Hm_model4`, `Rm_model4`, `V_model2`.
- The risk being tested: augmented models may score as more consistent because of their training-time invariance, not because they perform better on the target.

- [ ] **A1. Augmentation bias check** (analysis only, run on the reference arm and every arm of E1 to E4, for NHD and EI):
  - For each of the 4 NA/aug pairs and each target, compare the consistency difference with the F1 difference. If augmented models are systematically ranked above their NA twin by more than their F1 gap justifies, CMR is rewarding augmentation invariance rather than accuracy.
  - Across all 15 models: for each target, check whether the ranking errors (rank by consistency minus rank by F1) are larger for NA models than for augmented models.
  - Secondary: compute the M1 ranking metrics with and without the NA models, to show how much they affect overall ranking quality.
  - Compare across perturbation arms: does the bias change with noise strength (E3) or perturbation type (E4)?
- Note that `E_model_NA2` was also trained for half the iterations of `E_model5`, so for EPFL that pair differs in two ways. The other three pairs differ only in augmentation.

---

## M1. Additional ranking evaluation metrics

**Objective:** add selection-oriented metrics alongside the existing Spearman ρ, Pearson r and Kendall τ, because in practice you only care whether CMR picks a good model.

All metrics are computed per target, given `perf` (F1 per model, for each of the two ground-truth variants) and `consis` (CMR score per model).

- [ ] **Selection regret.** `max(perf) − perf[argbest(consis)]`. Report it in absolute F1 units. Also report a normalised version, `(max − selected) / (max − min)`, so targets with different F1 spreads are comparable.
- [ ] **Top-1 selection accuracy.** 1 if the model CMR ranks first is the true best model, else 0. Averaged over targets (and seeds). Ties in `perf` within tolerance count as correct.
- [ ] **Top-3 selection accuracy.** 1 if the true best model is in CMR's top 3, else 0.
- [ ] **Weighted Kendall τ.** `scipy.stats.weightedtau` with the hyperbolic weigher, using `rank=` set to the **ground-truth performance** ranking so that discordances among top-performing models cost more. Don't use the default `rank=True`, which weights by both rankings.
- [ ] **Random-ranking baseline.** Expected value of each metric under a uniformly random ranking, computed exactly or by permutation (≥ 10k). Report it in every table.

**Deliverable:** functions in [src/model_ranking/correlation.py](src/model_ranking/correlation.py) next to `calculate_correlation_statistics`, and extra columns in `correlation_table` / `avg_correlation_table`.
**First use:** apply to the new reference run (unperturbed predictions + reference CMR arm, recomputed for all 15 models × 3 targets) to produce the baseline table. Existing paper outputs are not reused.

---

## E1. Single vs multiple perturbed prediction sets

E1 to E4 compare strategies for perturbing the input and obtaining the consistency score.

**Question:** does averaging consistency over several independent perturbations per sample give a better ranking than a single perturbation?

- **Arms:** K perturbed prediction sets per sample, K ∈ {1, 2, 3, 4, 5, 10} (K = 4 is the compute-matched control for E3), Gaussian σ ~ U[0.05, 0.2].
- **Score:** for each sample, compute consistency pairwise between the unperturbed prediction and each of the K perturbed predictions, then average over K. The dataset score is the median over samples.
  - Average per sample first, then over the dataset, so that NaN or filtered samples are handled consistently.
- **Runs:** generate **S = 10 seeded perturbed sets** per model–target pair, once. Every K < 10 is analysis: sample many K-subsets of the 10 seeds (all combinations, or 50 random ones) to get mean ± std of each ranking metric at each K.
- **Fixed:** model set, targets, full dataset. All results are reported separately for NHD and EI.
- **Output:** each ranking metric vs K, with error bars from the subset resampling.
- **Needs:** seeded input perturbations (S2).

- [ ] Implement seeding (S2)
- [ ] Run 10 seeds × all transfers
- [ ] Analysis + figure

## E2. Variability across random perturbation sets

**Question:** how stable is CMR to the random draw of the perturbation? Are ranking differences between settings larger than this seed noise?

- **Runs:** none extra. Reuses the 10 single-set (K = 1) runs from E1.
- **Analyses:**
  - [ ] Per model–target: std and coefficient of variation of dataset-level consistency across seeds.
  - [ ] Per target: fraction of model pairs whose order flips between seeds. Compare the seed std with the consistency gap between adjacent models.
  - [ ] Distribution of each ranking metric (M1) across the 10 seeds, overall and per target.
  - [ ] Repeat at K = 5 to show how much averaging (E1) reduces the variance.
- **Output:** this seed variability is the noise floor that E3 to E5 are interpreted against.

## E3. Noise strength sampling scheme

**Question:** is it better to draw a random σ per sample, use one fixed σ, or average over several fixed σ?

| Arm | Description | Config |
|---|---|---|
| A. Random σ per sample (reference) | Each sample draws σ ~ U[0.05, 0.2] | `gauss: [[0.05, 0.2]]` (current behaviour: `AdditiveGaussianNoise` draws `uniform(scale)` per call) |
| B. Fixed σ, one set | σ ∈ {0.05, 0.1, 0.15, 0.2}, each a separate arm | `gauss: [[0.05, 0.05]]`, `[[0.1, 0.1]]`, … (uniform(a, a) = a, so no code change) |
| C. Multi-strength | Mean of the 4 fixed-σ sets from B | Analysis on B outputs |
| D. Compute-matched control | Arm A with K = 4 | From E1 |

- **Key comparison:** C vs D, since both use 4 perturbed predictions per sample. Also B vs A, since both use 1.
- **Runs:** arm B with **3 seeds** per σ, so its variance can be compared with E2. A and D come from E1.
- **Output:** ranking metrics per arm. Also each metric vs σ for arm B, which shows the best single strength per target.

- [ ] Run fixed-σ sets (4 σ × 3 seeds)
- [ ] Analysis

## E4. Gaussian only vs combined perturbation types

**Question:** does combining intensity perturbations (Gaussian, brightness, contrast) on each sample give a better ranking than Gaussian noise alone?

| Arm | Description |
|---|---|
| G | Gaussian only, σ ~ U[0.05, 0.2] (reference) |
| Br | Brightness only (individual control): shift ~ U[0.05, 0.2] added to the normalised image (`brt: [[0.05, 0.2]]`) |
| Ct | Contrast only (individual control): α ~ U[0.8, 1.2], each pixel v → mean + α·(v − mean) (`ctr: [[0.8, 1.2]]`) |
| Comb | Brightness, then contrast, then Gaussian, composed on each sample, each with its own random strength from the ranges above |
| *(optional)* Mix | One perturbation type drawn at random per sample |

- **Strength ranges:** brightness shift ∈ [0.05, 0.2], contrast α ∈ [0.8, 1.2]. Each transform is always applied (`execution_probability: 1`, no clipping), as in the current `generate_aug_config`. Both ranges lie inside the training augmentation ranges (brightness [0, 0.3], contrast [0.5, 2]), so the 11 augmented models were trained to be invariant to them; A1 shows whether this favours them. No out-of-range arm is planned.
- **Runs:** 3 seeds per arm, K = 1. If E1 shows K > 1 helps, also run at the chosen K.
- **Needs:** a composite perturbation key (S4). Currently `generate_aug_config` produces one transform type per key.

- [x] Fix brt/ctr ranges
- [ ] Implement composite perturbation (S4)
- [ ] Runs + analysis

---

## E5. Evaluation set size (number of patches)

**Question:** how many samples are needed for a reliable ranking? This sets the cost of applying CMR to a new dataset.

- **Arms:** random subsets of 10%, 20%, …, 90% of samples, plus 100% (reference).
- **Score:** consistency still computed per sample; dataset score = median over the subset.
- **Ground truth stays the full-dataset F1 (both variants)**, because that is the quantity being predicted.
- **Paired design:** each random draw uses the **same subset for all models** of a target. Use R = 50 draws per fraction per target.
- **Runs:** none. Per-patch consistency is already stored in `metric_summary*.h5` under `<consis_key>`, so this is pure analysis on the reference runs. Optionally repeat on the E1 seeds.
- **Output:** each ranking metric vs subset fraction, with error bars over draws. Also list the absolute number of patches per target, because % alone doesn't transfer across datasets.
- [ ] *(Optional, E5b)* Compute trade-off: fraction × K grid from the E1 runs. For a fixed number of forward passes, is it better to use more patches or more perturbations per patch?

- [ ] Confirm patch counts per target after the smoke test
- [ ] Subset analysis

---

## Code changes needed

One line per change; details, files and checks are in [script_plan.md](script_plan.md) §5.

| ID | Change | Used by |
|---|---|---|
| S1 | Option to not keep perturbed predictions: predict to a temp dir, keep only scores | E1, E3, E4 |
| S2 | Seeded input perturbations, one random stream per (seed, transform, sample), in the pytorch-3dunet fork; `perturbation_seeds` in the meta config | E1–E4 |
| S3 | Several consistency metrics per run (NHD and EI) | All |
| S4 | Composite perturbation key: several transforms applied in order to the same sample | E4 |
| S5 | Patch sets, explicit unperturbed path, checked patch pairing | All |
| S6 | Ranking metrics (M1) in `correlation.py`; analysis helpers: per-patch score loading with NHD sign flip, NaN counts, seed averaging, patch subsets | M1, A1, E1–E5 |
| S7 | Meta-config generator and job submission (one job per arm × model) | All runs |
| S8 | Per-patch foreground TP/FP/FN counts as the evaluation metric, from which both ground-truth F1 variants are derived | All |

---

## Suggested order

1. **Reference run:** unperturbed predictions + F1 on the test split, and the reference CMR arm, for all 15 models × 3 targets. Recomputed for every model; existing outputs are not reused.
2. **M1 (S6) + A1:** new metrics and the augmentation bias check on the reference run (analysis only).
3. **S2 + E1 runs** (10 seeds), which also gives **E2** and **E5** as pure analysis.
4. **E3** (4 fixed σ × 3 seeds).
5. **S4 + E4.**

---

## Open questions

- [x] Candidate model checkpoints: the 15 models in the table. In-domain models are included (ranking on held-out test split).
- [x] Existing prediction/F1/consistency outputs are not reused: predictions and consistency are recomputed for every model.
- [x] The 4 no-augmentation (`*_NA2`) models stay in the main ranking set. They are there deliberately to test augmented vs non-augmented ranking (A1).
- [x] Consistency metrics: NHD and EI only (semantic segmentation), both calculated and reported side by side in every experiment, with no primary metric.
- [x] A sample is one patch: currently 2D 256 × 256, but 3D patches must also be supported.
- [x] Top-3 accuracy: 1 if the true best model is in CMR's top 3.
- [x] Ground-truth F1: both the empty-patches-excluded mean and the pooled F1 over all patches are computed and reported.
- [x] E4 ranges: brightness [0.05, 0.2], contrast [0.8, 1.2].
- [ ] Compute budget: is S = 10 seeds feasible for all transfers?
- [x] Expanding the model set (former E6) is deferred; the 15-model set is used for all experiments.

---

## Deferred

**Larger model set (former E6).** Not part of the current plan. If picked up later: train a VNC UNETR so every source has the same 4 variants; add MitoEM2 as a source (loader, preprocessing with `xy_resize_scaling`, split files), after checking that it doesn't overlap with the MitoEM-H/R volumes used as Hmito/Rmito targets; optionally add several training seeds per configuration to get models with small performance differences. Then re-run the reference arm and the best settings from E1–E5 on the expanded set.
