# Script plan

How to run the experiments in [experiment_plan.md](experiment_plan.md) with this repo's scripts, and what has to change first. **Nothing here has been implemented yet.**

Change IDs S1–S8 are defined here and used in `experiment_plan.md`.

---

## 1. Current pipeline

```
meta_config.yaml
  └─ generate_run_yamls()                 src/model_ranking/configs/yaml_generators.py
       one run yaml per (model, target, perturbation key)
       └─ batch_prediction_evaluate.py    scripts/segmentation/
            ├─ predict(cfg)               pytorch-3dunet fork: PatchWisePredictor
            │     writes <out>/<save_name>/predictions/<file>_predictions.h5
            │     datasets: predictions (N_patches, C, 1, H, W), patch_index (N_patches, 3, 2)
            ├─ run_performance_evaluation src/model_ranking/evaluation.py
            │     F1 of patch i vs GT cropped at patch_index[i]; writes hard_f1 INTO the prediction h5
            ├─ run_consistency_evaluation src/model_ranking/consistency.py   (skipped for "none")
            │     perturbed patch i vs unperturbed patch i from <out>/none/predictions
            │     writes <consis_key> (+ mask) INTO the perturbed prediction h5
            └─ save_summary_metrics       src/model_ranking/results.py
                  reads every *.h5 in <save_name>/predictions,
                  writes <save_name>/metric_summary.h5 (per-patch, mean, median, std)
```

`<out>` = `<base_dir_path>/<source>_to_<target>_gap/<approach>/<result_dir>/<model_name>/<output_folder>` (from `get_output_dir` in [src/model_ranking/utils.py](src/model_ranking/utils.py)).

`<save_name>` = the perturbation key, e.g. `none`, `gauss_a005-02`.

Key facts:
- **A "sample" is one patch from the slice builder.** Currently 2D 256 × 256 patches; 3D patches must also work, so nothing downstream (pairing checks, seeding, subsets, analysis) may assume 2D. The mito targets use `PatchWisePredictor`, which stores each predicted patch separately with its location (`patch_index`). The patch locations are fully determined by the test file, `roi`, `patch_shape` and `stride_shape` in the target's loader config. `halo_shape` only adds context around each patch; it doesn't change the locations, but it does change the predictions, so it is part of the patch-set definition (§3).
- **Consistency pairs patches by position, without checking.** `StandardEvalDataset` takes the unperturbed file as its "GT". When both arrays have the same shape, it pairs perturbed patch *i* with unperturbed patch *i* and never compares `patch_index`. If the arrays have different shapes (e.g. a subset), it falls back to cropping the unperturbed array as if it were a volume, which is wrong for patch-wise arrays.
- **Scores are stored inside the prediction files.** Evaluation and consistency both call `save_h5(pred_path, …)`, and the summary step finds them by globbing `*.h5` in the predictions folder.
- **The unperturbed path is derived, not configured:** `none_pred_path = <out>/none/predictions` (`generate_run_yamls`), built from the *same* `result_dir` as the perturbed run. A `none` run is only generated if `none` is a key in `input_augs`.
- **Prediction sizes** (float32, 256 × 256 patches):

  | Target | Patches | Size per prediction file |
  |---|---|---|
  | EPFL | 125 slices × 6 = 750 | ≈ 0.2 GB |
  | Hmito | ROI 150 × 1280 × 1280 → 150 × 25 = 3750 | ≈ 1 GB |
  | Rmito | as Hmito | ≈ 1 GB |

  One perturbed set for all 15 models × 3 targets ≈ **33 GB**. E1, E3 and E4 together ≈ **1 TB** if every perturbed prediction is kept. That is the reason for S1.

---

## 2. Required behaviour

1. **Unperturbed predictions are computed once per patch set**, together with their F1, and kept. → S5
2. **Perturbed runs refer to them by file path** and compute consistency pairwise against them. Each experiment writes its results to its own folder. → S5 (`unperturbed_dir`)
3. **Every perturbed patch is paired with the unperturbed patch at the same location**, and the pairing is checked, not assumed. → S5 (patch-set and `patch_index` checks)
4. **Perturbed predictions are optionally not kept:** only their F1 and consistency scores (NHD and EI) are saved. → S1

---

## 3. Patch sets and unperturbed predictions

### Recommended organisation: one unperturbed run per patch set, shared by all experiments that use it

Why patch sets are needed: the patch configuration may change in future (today: 256 × 256, halo 0), while unperturbed predictions are computed once and reused by many experiments. Every perturbed run must therefore be scored against unperturbed predictions made with exactly the same patches and the same input normalisation, and a mismatch must fail rather than pair the wrong patches.

A **patch set** is a named, fixed definition of the samples for one target and how their input is normalised. The three patch sets (data details in "Target data" in [experiment_plan.md](experiment_plan.md)); `file` is relative to `data_base_path` (`/scratch/talks/data`), and the ROI is always written out in full, so the stored definition is unambiguous:

```yaml
# patch_sets/EPFL_p256.yaml
name: EPFL_p256
target: EPFL
file: /EPFL/test.h5
raw_internal_path: raw
label_internal_path: labels
roi: [[0, 125], [0, 480], [0, 640]]   # whole volume
patch_shape: [1, 256, 256]
stride_shape: [1, 256, 256]           # edge patches shifted inwards: y 0, 224; x 0, 256, 384 → 750 patches
halo_shape: [0, 0, 0]                 # halo 0 for all models (§4)
normalisation:                        # current target loader settings
  global_normalization: true
  global_percentiles: null
  normalizer: {name: Normalize}       # normalisation entry of the raw transform list
```

```yaml
# patch_sets/Hmito_p256.yaml
name: Hmito_p256
target: Hmito
file: /Hmito/test_converted.h5
raw_internal_path: raw
label_internal_path: labels
roi: [[0, 150], [0, 1280], [0, 1280]] # 3750 patches
patch_shape: [1, 256, 256]
stride_shape: [1, 256, 256]
halo_shape: [0, 0, 0]
normalisation:
  global_normalization: true
  global_percentiles: null
  normalizer: {name: Normalize}
```

```yaml
# patch_sets/Rmito_p256.yaml
name: Rmito_p256
target: Rmito
file: /Rmito/test_converted.h5
raw_internal_path: raw
label_internal_path: labels
roi: [[0, 150], [0, 1280], [0, 1280]] # 3750 patches
patch_shape: [1, 256, 256]
stride_shape: [1, 256, 256]
halo_shape: [0, 0, 0]
normalisation:
  global_normalization: true
  global_percentiles: null
  normalizer: {name: Normalize}
```

Rules:
- **The unperturbed prediction and its F1 are computed once per (model, patch set)** and stored under the patch set's name.
- **Every experiment states which patch set it uses** (`patch_set: Hmito_p256`), and its perturbed runs use exactly that slice-builder and normalisation config. The unperturbed path is resolved from the patch set name, not from the experiment's folder.
- **A change to any field (file, internal paths, roi, patch_shape, stride_shape, halo_shape or normalisation) is a new patch set**, because the samples or their inputs are different. It gets its own unperturbed run. This is the only case where an unperturbed run is repeated, and it's needed, not duplication.
- **A subset (e.g. 10% of patches) is not a new patch set.** It is a list of patch numbers within a parent patch set, saved as a file (`patch_sets/Hmito_p256/subsets/frac010_draw03.npy`). Subsets reuse the parent's unperturbed predictions, with no re-prediction.
- **Consistency always checks the pairing, in two ways:**
  1. **Patch-set definition.** The unperturbed run stores the full definition (file, internal paths, roi, patch_shape, stride_shape, halo_shape, normalisation) as h5 attributes. A perturbed run compares every field with its own patch set and fails on any difference. Comparing the name alone is not enough, because a patch-set file could be edited after the unperturbed run. `patch_index` alone is not enough either: a different `halo_shape`, normalisation or test file changes the predictions but not the patch locations.
  2. **`patch_index`.** The perturbed and unperturbed `patch_index` arrays must be identical (`np.array_equal`), which also guards against errors in the slice builder.

Why this rather than the alternatives:
- **One unperturbed run per experiment** recomputes identical predictions for every experiment that uses the same patches (all of E1–E4 do). It's wasted GPU time and disk, and the copies could drift apart silently, e.g. if a checkpoint is replaced between experiments.
- **One shared unperturbed run with no patch-set definition** is what happens today. The pairing is by position only, so changing `patch_shape` or using a subset can pair the wrong patches without any error.

### Subsets for E5

E5 needs **no new runs**: it subsamples the per-patch scores of an existing full run in the analysis (S6). It uses the same subset files, so the draws are recorded and reproducible.

### Directory layout

Base directory: **`/g/kreshuk/talks/ranking_tool_experiments`** (new; to be created). Below it is called `<base_dir>`.

Unperturbed predictions and experiment results are stored separately:

- **Unperturbed predictions** live at a location set by `unperturbed_dir` (S5), keyed by patch set and independent of any experiment. Only the step 0 run writes there. Every experiment that uses the patch set reads from there.
- **Experiment results** keep the current `get_output_dir` layout, with one `result_dir` per experiment. The existing loaders in `results.py` and `get_output_dir_paths` already parse this layout. The perturbation arm is already encoded in `<save_name>` (e.g. `gauss_a01-01_s2`), so it needs no extra folder level. The output folder is the target's patch set name, so results for the same experiment on different patch sets don't collide. Because the patch set includes the normalisation, it replaces the current normalisation-based folder name (e.g. `norm_Normalize`).

```
<base_dir>/
  patch_sets/
    EPFL_p256.yaml, Hmito_p256.yaml, Rmito_p256.yaml
    Hmito_p256/subsets/frac010_draw00.npy …               # E5 draws
  unperturbed/                                            # unperturbed_dir (S5)
    <patch_set>/<source>_to_<target>/<model>/
      predictions/<file>_predictions.h5                   # predictions, patch_index, fg_counts; patch-set definition as attributes
      metric_summary.h5
  <source>_to_<target>_gap/<approach>/<result_dir>/<model>/<patch_set>/   # get_output_dir; result_dir = experiment, e.g. e1_seeds
    <save_name>/
      scores/<file>_scores.h5                             # patch_index, fg_counts, NHD_consis, EI_consis
      metric_summary.h5
```

Each scores file also records, as h5 attributes, the patch set name, the perturbation seed (S2) and the path of the unperturbed file it was paired with.

---

## 4. Patch configuration and UNETR

Decision: **predict all targets with 256 × 256 patches** (Hmito/Rmito switch from the current 1280 × 1280 tiles). This gives one patch set per target that every model is scored on.

The remaining constraint is the **halo**. The halo is extra context added around each patch, so the model input is `patch + 2 × halo` (e.g. 256 + 2 × 32 = 320 for the current EPFL settings). The CNNs (UNet, ResUNet) accept any input size. The **UNETR does not**: MONAI's ViT has position embeddings for exactly `img_size = 256` (16 × 16 tokens). A 320 × 320 input fails, or with 1280 tiles a 1472 × 1472 input.

**Decision: halo 0 for all models.** The input is then 256 × 256 for every model. That matches training (the models were trained on 256 × 256 patches without halo) and works for UNETR. Every model sees the same context. Patch borders may be slightly worse, but equally for all models.

Rejected alternatives: halo 32 for CNNs and 0 for UNETR (models would get different context); patch 192 with halo 32 (scored patches would be 192 × 192).

- [ ] Smoke test: one UNETR and one UNet on each target with `patch_shape = stride_shape = [1, 256, 256]`, `halo_shape = [0, 0, 0]`.
- [x] Check the edge patches. EPFL slices are 480 × 640, which is not a multiple of 256. The fork's `SliceBuilder._gen_indices` shifts the last patch inwards, so every patch is a full 256 × 256 (y starts 0, 224; x starts 0, 256, 384; 6 per slice, 750 in total). Still confirm the patch count in the smoke test.

---

## 5. Script changes

### S1. Option to not keep perturbed predictions

**Recommended: temporary predictions plus score-only files.** This leaves the pytorch3dunet predictor untouched.

Per perturbed run, when `save_perturbed_predictions: false`:

1. **Predict** into `/scratch/talks/tmp/<job id>/<transfer>/<save_name>/`, not into the experiment folder.
2. **Evaluate** the foreground counts (`fg_counts`, S8) on the temporary file.
3. **Compute consistency** for **both NHD and EI** against the unperturbed file (S5). This needs S3, because the prediction will not exist afterwards.
4. **Copy scores** (`patch_index`, `fg_counts`, `NHD_consis`, `EI_consis`, but not the predictions or consistency masks) into `<save_name>/scores/<file>_scores.h5`.
5. **Delete** the temporary prediction file in a `try/finally`, so a crash doesn't leave large files behind.
6. **Summarise** with `save_summary_metrics` pointed at `<save_name>/scores`, so `metric_summary.h5` is produced exactly as before.

Unperturbed runs always keep their predictions.

| File | Change |
|---|---|
| [src/model_ranking/data_structures/meta_config.py](src/model_ranking/data_structures/meta_config.py), `OutputSettingsConfig` | Add `save_perturbed_predictions: bool = True` and `tmp_dir: str = "/scratch/talks/tmp"` |
| [src/model_ranking/configs/yaml_generators.py](src/model_ranking/configs/yaml_generators.py), `generate_run_yamls` | For perturbed runs with the option off: set the predictor output dir and eval/consistency `pred_path` to the temp dir; set summary `output_path` to `<save_name>/scores`; force consistency `save_mask: false` |
| [src/model_ranking/utils.py](src/model_ranking/utils.py) | New `extract_scores(pred_path, scores_path, keys)` |
| [scripts/segmentation/batch_prediction_evaluate.py](scripts/segmentation/batch_prediction_evaluate.py) | After eval and consistency: `extract_scores`, delete the temp file (in `finally`), then `save_summary_metrics` |

Alternatives considered, not recommended:
- **Delete the prediction dataset inside the h5.** HDF5 doesn't free the space without running `h5repack`.
- **Compute F1 and consistency in memory, batch by batch.** This means re-implementing the predictor loop.

**Decision:** keep perturbed predictions only for the reference perturbation (Gaussian σ ~ U[0.05, 0.2], seed 0), i.e. step 1 in §7. That allows new consistency metrics to be computed later with `batch_consistency_evaluate.py` without re-running inference. Every other run uses `save_perturbed_predictions: false`.

### S2. Seeded input perturbations

**Goal:** in a perturbation run, every sample (2D or 3D patch) gets its own random strength from the given range and its own noise. A run-level seed controls this. The same seed reproduces exactly the same perturbation of every sample; a different seed gives new, independent perturbations for every sample.

**Problems in the current fork** (`pytorch-3dunet/pytorch3dunet/augment/transforms.py`, `datasets/hdf5.py`, `datasets/utils.py`):
- **No run-level seed.** Each dataset's `Transformer` takes its seed from the module-level `GLOBAL_RANDOM_STATE = np.random.RandomState(47)`. Re-running a config gives identical noise, and the seed a run receives depends on how many `Transformer`s were created earlier in the same process.
- **One random stream for the whole dataset.** Each transform holds one `RandomState` and draws from it on every call (execution probability, then strength, then for Gaussian the noise field). Which sample gets which draw therefore depends on how samples are processed.
- **DataLoader workers repeat the noise.** Prediction runs with `num_workers=8`. Each worker gets a copy of the dataset with the random state at the same position, so samples at the same position in different workers' batches get identical strength and noise. Only about 1 in 8 samples gets its own draw.
- **Noise depends on how the run is executed.** The assignment of draws to samples changes with `num_workers`, `batch_size`, the number of GPUs (`batch_size` is multiplied by `torch.cuda.device_count()`), patch order, and which patches are predicted.
- **Transforms in a chain are correlated.** Every transform in a `Compose` gets `RandomState(self.seed)` with the same seed, so in a composite (S4) all transforms draw identical random numbers.

**Design: one random stream per (seed, transform, sample).** In the dataset's `__getitem__` (test phase), before the raw transform is applied, give each transform a fresh `RandomState` built from:

```python
entropy = [seed, zlib.crc32(transform_name.encode()), position_in_chain, *patch_start]
t.random_state = np.random.RandomState(np.random.SeedSequence(entropy).generate_state(1)[0])
```

- `seed`: the run's perturbation seed.
- `transform_name` (e.g. `AdditiveGaussianNoise`): makes different perturbation types independent. Use a stable hash such as `zlib.crc32`; Python's built-in `hash()` changes between processes.
- `position_in_chain`: makes transforms within a composite independent.
- `patch_start`: the start coordinates (z, y, x) of the sample's unpadded `raw_idx` slice, which identify it uniquely within a patch set.

Properties:
- Each sample in a run gets its own strength and noise. Same seed → identical perturbation of every sample. Different seed → independent perturbation of every sample. E1 seeds 0–9 give each sample 10 independent perturbations.
- The result doesn't depend on `num_workers`, `batch_size`, GPU count, patch order or predicting only a subset. For a given seed, all models see identical perturbed inputs, so the comparison between models is paired.
- Arms of the **same type with different ranges** share the same random draws: the same relative position in each range and the same noise pattern. For E3, the fixed-σ arms with one seed differ only in σ, not in the random draw.
- Arms of **different types** (Gaussian, brightness, contrast) are independent.
- A sample's strength can be recomputed afterwards from (seed, transform, location), e.g. to relate consistency to the σ each sample received, without storing it.
- Exact repeats require the same patch set (the noise array size includes the halo; S5 checks this), the same transform chain and ranges, and the same fork code. NumPy guarantees `RandomState` and `SeedSequence` streams stay the same across versions.

**Decision: change the pytorch-3dunet fork** (`/g/kreshuk/talks/pytorch-3dunet`). That change is committed in the fork's own repository, separately from model_ranking. When no `seed` is given, nothing is reseeded, so today's behaviour is kept and other users of the fork aren't affected.

| File | Change |
|---|---|
| **pytorch-3dunet fork:** `datasets/hdf5.py`, `AbstractHDF5Dataset` | Read an optional `seed` from the `transformer` config. If set, reseed every raw transform per sample in `__getitem__` (test phase), as above. |
| `MetaConfig` / `generate_aug_config` in [yaml_generators.py](src/model_ranking/configs/yaml_generators.py) | New `perturbation_seeds: [0, …, 9]` field (separate from `input_augs`, whose values must stay lists of ranges), giving one run per seed. Put `seed` into the loader `transformer` config. Add `_s<seed>` to `save_name` (e.g. `gauss_a005-02_s3`). |
| Scores / prediction files | Store the seed as an h5 attribute, next to the patch set name and the unperturbed file path. |

**Checks:**
- The same seed with `num_workers` 1 vs 8 and `batch_size` 1 vs 4 gives bit-identical predictions.
- Different seeds give different perturbations for every sample.
- Within one run, different samples get different strengths and noise.
- In a composite, the transforms' strengths are not correlated across samples.

### S3. Several consistency metrics per run (NHD and EI)

Today `ConsistencyConfig` holds a single metric. Once S1 is in place, both NHD and EI have to be computed while the temporary prediction still exists.

**Approach: one `run_consistency_evaluation` call per metric.** `run_consistency_evaluation` stays unchanged. The runner calls it once with the NHD config and once with the EI config, before the temporary prediction is deleted. Each call re-reads the prediction files (≈ 2 GB extra per run for Hmito/Rmito), which is small next to the GPU prediction. This was chosen over rewriting the consistency loop to compute both metrics in a single pass.

| File | Change |
|---|---|
| `MetaConfig.consistency_settings` ([meta_config.py](src/model_ranking/data_structures/meta_config.py)) | Accept a list of metric configs. Keep accepting a single config, for old configs. |
| `generate_run_yamls` in [yaml_generators.py](src/model_ranking/configs/yaml_generators.py), run config ([run_config.py](src/model_ranking/data_structures/run_config.py)) | Write one `ConsistencyConfig` per metric into the run yaml (`consistency` becomes a list; a single entry is still accepted) |
| [scripts/segmentation/batch_prediction_evaluate.py](scripts/segmentation/batch_prediction_evaluate.py) | Loop over the `consistency` entries and call `run_consistency_evaluation` for each. Each result is saved under its own `save_key`. |
| `SummaryResultsConfig` ([general/summary.py](src/model_ranking/data_structures/general/summary.py)), `save_summary_metrics` | `consis_key` becomes a list; write `_mean`/`_median`/`_std` for each |

Memory: EI keeps a per-pixel score array of about the prediction's size (≈ 1 GB for Hmito/Rmito). Check `--mem` in the SLURM script.

### S4. Composite perturbations (needed for E4)

| File | Change |
|---|---|
| [src/model_ranking/data_structures/perturbation.py](src/model_ranking/data_structures/perturbation.py) | New composite config type: an ordered list of `InputPerturbationConfig` / `InputGaussianConfig`, applied in that order (brightness, then contrast, then Gaussian) |
| `MetaConfig.input_augs` in [meta_config.py](src/model_ranking/data_structures/meta_config.py) | Widen the type, which today only accepts `Dict[str, List[Tuple[float, float]]]`, so that a key can hold a composite (one range per transform) |
| `generate_aug_config` in [yaml_generators.py](src/model_ranking/configs/yaml_generators.py) | Build the composite config and its key, e.g. `cmb_brt…_ctr…_gauss…_s<seed>`; put all transforms into the loader's `raw` transform list in order. Each transform's random draws are independent through S2's per-transform seeding. |

### S5. Patch sets, explicit unperturbed path, checked pairing

| File | Change |
|---|---|
| New `src/model_ranking/data_structures/patch_set.py` | `PatchSetConfig` (name, target, file, raw_internal_path, label_internal_path, roi, patch_shape, stride_shape, halo_shape, normalisation) plus a loader for `patch_sets/*.yaml` |
| `MetaConfig` | New `patch_set: <name>` per target. It overrides the target loader's `roi` / `slice_builder` / normalisation settings (`global_normalization`, `global_percentiles`, normaliser entry in the raw transform list) and the eval loaders' `roi`. New `unperturbed_dir`: a path template, defaulting to `<base_dir>/unperturbed/<patch_set>/<source>_to_<target>/<model>/predictions`. |
| `generate_run_yamls` | Use `unperturbed_dir` for `none_pred_path` instead of `<out>/none/predictions`. For `none` runs, write predictions to that same location. Use the target's patch set name as the output folder name (replacing `norm_…`), so results for different patch sets don't collide. |
| `none` runs (`batch_prediction_evaluate.py`) | Store the full patch-set definition (name, file, internal paths, roi, patch_shape, stride_shape, halo_shape, normalisation) as h5 attributes in the unperturbed prediction file. |
| [src/model_ranking/datasets.py](src/model_ranking/datasets.py), `StandardEvalDataset` (consistency use) | New option `check_patch_index: true`: assert the perturbed and unperturbed `patch_index` arrays are identical (`np.array_equal`) and the prediction shapes match. Fail otherwise, instead of falling back to volume cropping. |
| `batch_prediction_evaluate.py` | Before predicting a perturbed run: check the unperturbed file exists, holds `fg_counts`, and that every stored patch-set field equals the run's patch set. Exit with a clear message naming the mismatched field otherwise. |

### S6. Ranking analysis

New code, no changes to the pipeline:

| File | Contents |
|---|---|
| [src/model_ranking/correlation.py](src/model_ranking/correlation.py) | Selection regret, top-1 and top-3 accuracy, weighted Kendall τ, random-ranking baselines (M1) |
| New `src/model_ranking/ranking_analysis.py` | Load per-patch scores (`NHD_consis`, `EI_consis`, `fg_counts`, `patch_index`) for every model × target × arm × seed into one table, flipping the sign of NHD. Count the NaN samples (empty consistency mask) per model × target × arm × seed and report them next to every result, since the summary's `nanmedian` drops them silently and a model with very few scored samples can look artificially consistent. Helpers for averaging K seeds (E1), seed spread (E2), σ arms (E3), subsets read from `patch_sets/<name>/subsets/*.npy` (E5), and NA/aug pairs (A1). |
| `ranking_analysis.py`, ground truth | Derive both ground-truth scores per model × target from the unperturbed `fg_counts`: **F1 excluding empty patches** = mean of per-patch `2TP / (2TP + FP + FN)` over patches with `TP + FN > 0`; **pooled F1** = `2ΣTP / (2ΣTP + ΣFP + ΣFN)` over all patches. Record the number of empty-GT patches per target. Compute every ranking metric against both. For E5 subsets, both stay computed on the full patch set. |
| New `scripts/analysis/make_patch_subsets.py` | Write the E5 subset files: R draws per fraction, seeded, shared by all models |
| New `notebooks/ranking_experiments.ipynb` (or `scripts/analysis/*.py`) | Figures and tables per experiment |

### S7. Meta-config generation and job submission

The SLURM helper [scripts/segmentation/submit_multi_prediction_evaluate.sh](scripts/segmentation/submit_multi_prediction_evaluate.sh) submits one GPU job per meta config. The 15 models should run in parallel, so:

- New `scripts/segmentation/make_experiment_configs.py`: write one meta config per (experiment arm, source model) from a template, into `configs/experiments/<arm>/meta_config_<arm>_<model>.yaml`. That gives 15 jobs per arm.
- Check that `--mem 10G` in the submit script is enough for Hmito/Rmito consistency with EI (S3); raise it if not.

### S8. Foreground confusion counts (ground-truth F1 variants)

The current `MultiClassF1` / `BinaryF1` metrics set foreground F1 to 0 on patches without GT foreground, whatever the prediction, so false positives there are never penalised. Instead, store the counts and derive both F1 variants in the analysis (S6).

| File | Change |
|---|---|
| [src/model_ranking/metrics/performance.py](src/model_ranking/metrics/performance.py) | New `ForegroundCountsEval(threshold=0.5)`: per patch, foreground TP, FP and FN of the thresholded prediction against GT, returned as `(N_patches, 3)`. Works for 2D and 3D patches. |
| [src/model_ranking/data_structures/ranking/performance_metrics.py](src/model_ranking/data_structures/ranking/performance_metrics.py) | New `ForegroundCountsConfig` (`name: ForegroundCounts`), score array `(num_samples, 3)` as int64 |
| `save_summary_metrics` ([results.py](src/model_ranking/results.py)) | For `fg_counts`, write both F1 variants and the number of empty-GT patches to `metric_summary.h5` instead of mean/median/std of the counts |

Check: on one model × target, the per-patch F1 from `fg_counts` equals the existing `MultiClassF1` foreground column on non-empty patches.

---

## 6. Checks before scaling up

- [ ] **Patch set smoke test** (§4): one UNETR and one UNet on each target with 256 × 256 patches and halo 0, including the edge-patch check.
- **Existing outputs are not used.** Predictions, F1 and consistency are recomputed for all 15 models × 3 targets with the new patch sets (steps 0–1 in §7). M1 is first applied to these new reference results, not to the existing paper outputs.
- [ ] **S1 gives the same scores.** On one model × target, compare scores with `save_perturbed_predictions` true vs false. They must be identical.
- [ ] **S2 is reproducible** (see S2).
- [ ] **S5 pairing.** A perturbed run must fail (a) when the order of a perturbed file's patches is shuffled, and (b) when the patch-set file is edited after the unperturbed run (e.g. a different `halo_shape`).

---

## 7. Which script runs which experiment

All runs: `segmentation_mode: semantic`, all 15 models as `source_models` (with `model_type` set to `UNet2D` / `ResidualUNet2D` / `UnetrWrapper`), targets EPFL, Hmito, Rmito with patch sets `EPFL_p256`, `Hmito_p256`, `Rmito_p256`, `model_dir_path: /g/kreshuk/talks/segmentation_ModelSelection/experiments`, and `eval_settings` producing `fg_counts` (S8).

| Step | Experiment | Script | `run_mode` | `input_augs` | Other settings | Needs |
|---|---|---|---|---|---|---|
| 0 | Unperturbed predictions + F1 (once per patch set) | `batch_prediction_evaluate.py` | `full` | `{none: []}` | Written to `unperturbed/<patch_set>/…`; predictions kept | §4, S5 |
| 1 | Reference CMR arm (seed 0) | `batch_prediction_evaluate.py` | `full` | `gauss: [[0.05, 0.2]]`, seed 0 | `consistency_settings: [NHD, EI]`; perturbed predictions **kept** | S2, S3, S5 |
| 2 | M1, A1 | analysis | – | – | – | S6 |
| 3 | E1 + E2 | `batch_prediction_evaluate.py` | `full` | `gauss: [[0.05, 0.2]]`, seeds 1–9 | `save_perturbed_predictions: false`, `result_dir: e1_seeds` | S1–S3, S5 |
| 4 | E5 (+ E5b) | `make_patch_subsets.py`, then analysis | – | – | Per-patch scores from steps 1 and 3 | S6 |
| 5 | E3 | `batch_prediction_evaluate.py` | `full` | `gauss: [[0.05,0.05]], [[0.1,0.1]], [[0.15,0.15]], [[0.2,0.2]]`, seeds 0–2 | `save_perturbed_predictions: false`, `result_dir: e3_fixed_sigma` | S1–S3, S5 |
| 6 | E4 | `batch_prediction_evaluate.py` | `full` | `brt: [[0.05, 0.2]]`, `ctr: [[0.8, 1.2]]`, composite of brt [0.05, 0.2] → ctr [0.8, 1.2] → gauss [0.05, 0.2], seeds 0–2 | `save_perturbed_predictions: false`, `result_dir: e4_types` | S1–S5 |
| – | Recompute consistency on kept predictions (e.g. a new metric later) | `batch_consistency_evaluate.py` | `consistency` | same keys as the original run | Only where predictions were kept (steps 0–1) | – |

`batch_performance_evaluate.py` is not needed, because F1 is computed in the same job as prediction. Step 0 is the only step that writes unperturbed predictions. Every other step reads them through `unperturbed_dir`.

Example meta config for step 3 (one per source model, written by S7):

```yaml
target_datasets:
  - {name: EPFL,  patch_set: EPFL_p256}       # S5 (new)
  - {name: Hmito, patch_set: Hmito_p256}
  - {name: Rmito, patch_set: Rmito_p256}
source_models:
  - {source_name: Hmito, model_name: Hm_model_Res1, model_type: ResidualUNet2D}
segmentation_mode: semantic
run_mode: full
data_base_path: /scratch/talks/data
model_dir_path: /g/kreshuk/talks/segmentation_ModelSelection/experiments
feature_perturbations: null
input_augs:
  gauss: [[0.05, 0.2]]
perturbation_seeds: [1, 2, 3, 4, 5, 6, 7, 8, 9]   # S2 (new)
output_settings:
  base_dir_path: /g/kreshuk/talks/ranking_tool_experiments
  approach: consistency
  result_dir: e1_seeds                        # one result_dir per experiment; output folder is the patch set name (S5)
  unperturbed_dir: "{base_dir}/unperturbed/{patch_set}/{source}_to_{target}/{model}/predictions"  # S5 (new, default)
  save_perturbed_predictions: false           # S1 (new)
  tmp_dir: /scratch/talks/tmp                 # S1 (new)
eval_settings: {name: ForegroundCounts, eval_save_key: fg_counts, threshold: 0.5}   # S8 (new)
consistency_settings:                         # S3 (list, new)
  - {name: Hamming-Distance, save_key: NHD_consis, save_mask: false, mask_threshold: 0.5, overwrite_score: false}
  - {name: EI, save_key: EI_consis, save_mask: false, mask_threshold: 0.5, overwrite_score: false}
summary_results: {overwrite_scores: false}
overwrite_yaml: true
```

---

## 8. Implementation order

1. §4: create `/g/kreshuk/talks/ranking_tool_experiments`, write the three patch set files (256 × 256, halo 0), smoke test with the current pipeline.
2. **S8** (foreground counts) and **S5** (patch sets, `unperturbed_dir`, checked pairing), then run **step 0** (unperturbed + F1 for all 15 models).
3. **S2** (seeding, in the pytorch-3dunet fork) and its reproducibility check.
4. **S3** (several consistency metrics).
5. **S1** (temporary predictions) and the identical-scores check.
6. **S7** (config generator), then run steps 1 and 3.
7. **S6** (analysis) alongside the runs.
8. **E3** runs (needs only S1–S3, S5, S7; can run alongside step 3).
9. **S4**, then E4 runs.

## Open questions

- [x] Temporary predictions go to `/scratch/talks/tmp`.
- [x] Hmito/Rmito are predicted with 256 × 256 patches.
- [x] Halo 0 for all models (§4).
- [x] Output base directory: `/g/kreshuk/talks/ranking_tool_experiments` (new).
- [x] Seeding (S2) is implemented in the pytorch-3dunet fork.
- [x] Perturbed predictions are kept only for the reference perturbation (Gaussian σ ~ U[0.05, 0.2], seed 0; ≈ 33 GB). All other conditions save scores only. Any of them can be regenerated exactly by re-running with the same seed (S2).
