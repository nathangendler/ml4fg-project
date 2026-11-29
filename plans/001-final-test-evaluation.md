# Plan 001: Evaluate frozen models on untouched PBMC test data

## Status

- **Status:** TODO; this document is a plan, not a completed experiment.
- **Priority / effort / risk:** P1 / M (roughly 1–2 engineering days, excluding data recovery and inference) / HIGH scientific risk if split or checkpoint identity is wrong.
- **Category:** direction / evaluation correctness.
- **Planned at:** `62f7326`, 2026-11-29.
- **Depends on:** Plan 004's prospective protocol before real test access; Plan 002's verified checkpoint inventory for final inference. Synthetic evaluator development can start immediately. Plan 002 does not have to finish its bootstrap before this plan starts.
- **Workspace:** `/home/davidx/Downloads/ml4fg-project`; commands below run from that root.

## Why this matters

The committed model scores are validation results from fold 1, selected using chr16 BCE. They cannot establish performance on chr8/chr9 or on the held-out B-cell, Monocyte, and ILC lineages. Produce a separate, reproducible final evaluation that never trains, tunes, or selects checkpoints using test outcomes.

## Current state and constraints

- `src/ml4fg/folds.py:12–15` fixes the three lineages and region splits:

  ```python
  FOLDS = {1: "B cells", 2: "Monocytes", 3: "ILC"}
  REGION_SPLIT = {"chr8": "test", "chr9": "test", "chr16": "val"}
  CELL_FRACTIONS = {"val": 0.1, "test": 0.1}
  ```

- `src/ml4fg/grid.py:12–16` exposes only three validation grid cells. `scripts/run_baselines.py` iterates that dictionary; adding test entries there would change an existing validation-only command. Leave that mapping and the historical command unchanged.
- `src/ml4fg/folds.py:85–110` supplies ordered regions, cells, metacells, sequences, fraction-open targets, and TF counts. `src/ml4fg/grid.py:19–35` maps member-cell ATAC by barcode/region identity and verifies it reproduces metacell counts.
- `src/ml4fg/train.py:126–139` and `src/ml4fg/train_xchrom.py:73–86` implement batched inference. Transformer checkpoints store the validation-selected weights at `state["best_state"]` (`train.py:286–292`); XChrom stores them at `state["loop"]["best_state"]` (`train_xchrom.py:107–117`). The latest checkpoint's current weights are not necessarily the selected weights.
- `src/ml4fg/baselines.py:51–56` currently tunes RNA-neighbour k on the scored observations:

  ```python
  curve = {k: M.score(rna_knn(cell.obs_train, order, k), cell.obs)["pearson_mean"]
           for k in KNN_GRID if k <= len(train_types)}
  best = max(curve, key=curve.get)
  ```

  This is appropriate for the existing validation call, but must not run on test data. Choose k once on validation metacells × training chromosomes, then reuse it.
- `metrics.evaluate` returns all-region, training-cell-defined variable-region, and cross-fitted differential summaries; `metrics.ceilings` supplies the existing noise ceilings. Preserve these definitions. Mean baselines on unseen chromosomes use those chromosomes' ATAC in training cells and remain **oracles**. The variable-region mask there also uses that ATAC and must be disclosed as a descriptive, target-informed subset.
- `tests/conftest.py:build_fold` deliberately shuffles ATAC rows/columns; reuse this testing pattern. `tests/test_midcourse_table.py` verifies the committed midpoint outputs byte for byte.
- This checkout has no `data/` or model weights. Bare `python` is unavailable; system Python 3.10 lacks `anndata` and the installed package. The repository requires Python >=3.12. Existing environment manifests describe historical Mac/VM setups; restore a compatible project environment before scientific checks, rather than applying the Mac Accelerate environment to Linux.

## Scope and git boundary

Create `src/ml4fg/final_eval.py`, `scripts/final_evaluate.py`, `tests/test_final_eval.py`, and `tests/test_final_artifacts.py`. Update only final-evaluation usage in `README.md` and the plan status when appropriate. New tracked artifacts live under `results/final/`; raw predictions live under its already-ignored `preds/` directories. Reuse existing model, preprocessing, baseline, metric, and checkpoint code without changing their scientific behavior.

Do not modify midpoint results, split files, TF ordering, model architecture, optimizer rules, or the bootstrap statistic. Do not train from the evaluation command. Plan 002 owns training and bootstrap orchestration; Plan 004 owns `results/final/protocol.json`. Use a `codex/` branch if a new implementation branch is needed; commit this logical work separately, with a descriptive message such as `Final evaluation: score frozen PBMC test checkpoints`. Do not push unless requested.

## Steps

### 1. Establish the environment and validate inputs without test scoring

Use local CPU for preflight, tests and feasible inference. Any Modal inference shares the user's **$30 total Modal cap** with training and interpretation, charged through Plan 002's ledger; historical GCP budgets are not additional available money. In the restored Python >=3.12 environment, install the local package with `python -m pip install --no-deps -e .` only after dependencies are available. Run `python -m pytest -q -m 'not slow' tests/test_folds.py tests/test_baselines.py tests/test_metrics.py tests/test_midcourse_table.py`; expected: pass, with missing external-data skips explicitly recorded.

Add an import-safe CLI (`main()` guard) with these **new, to-be-implemented** modes:

```bash
python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --preflight
python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --freeze-selection --snapshot final-2026-12-09
python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-final/snapshots/final-2026-12-09/model_selection.json --fold 1 --out results/final/experiments/pbmc-final/snapshots/final-2026-12-09/pbmc/fold1
```

The example commands use experiment ID `pbmc-final`; use the actual frozen ID consistently. Preflight inventories required files, hashes, split/TF identity and available checkpoints, with no model predictions or test metrics. Missing inputs produce a nonzero exit with exact missing paths; they must not trigger downloads, preprocessing, retraining, or an empty success report.

**Verify:** `python -m pytest -q tests/test_final_artifacts.py -k preflight`; expected: missing data fails clearly, and mocked inference/scoring functions are never called.

### 2. Define and freeze the selected-model inventory

Read the prospective protocol and Plan 002's run manifest. Write `results/final/experiments/{experiment_id}/snapshots/{snapshot}/model_selection.json` with schema version, protocol hash, experiment ID, timestamp, code revision, fold, lineage, model, training seed, data/metacell/region/TF-order fingerprints, report path/hash, explicit checkpoint path/SHA-256, selected pass/epoch and validation BCE, regularization settings, runtime, and stopping reason. Check selected BCE/pass against the run history. Hash and load the exact checkpoint; never silently switch to a newer one. Copy the selected checkpoint into the snapshot's ignored `checkpoints/` directory, verify the copy hash, and point the selection at that retained copy while recording its source path. The training writer keeps only two rotating files, so freezing a path inside its live directory would not preserve a feedback snapshot after further training.

Extract the nested `best_state` appropriate to each trainer, load strictly, call `eval()` and inference mode, and preserve stored BatchNorm statistics. No recomputation on test sequences. XChrom RNA normalization uses training-metacell statistics through `train_xchrom.cell_inputs`.

For legacy runs, require restored weights plus matching report, data, and code provenance; a JSON score alone is insufficient. Mark budget-stopped checkpoints explicitly. Reuse/continuation eligibility follows the protocol, not whichever checkpoint gives a better test score. The selection file is write-once: repeated identical content is accepted, conflicting existing content errors. A new snapshot ID can add already-planned runs while preserving the previous selection and outputs; changed scientific choices require a new experiment/protocol version. Here `required` means the frozen `selected_for_budget` matrix. Default freezing rejects missing selected runs, while an affordable subset that is complete can freeze successfully. Always record `selected_complete`, `reference_complete` and `descriptive_only`: the last is true unless the full reference three-fold/three-seed matrix is present, irrespective of selected-tier completion. Explicit `--allow-incomplete` also permits missing selected runs, records them, and forces descriptive-only status through every downstream output. A partial feedback snapshot cannot stand in for the full study.

**Verify:** `python -m pytest -q tests/test_final_artifacts.py -k selection`; expected: wrong fold, wrong TF order, missing best weights, checkpoint hash drift, and attempted overwrite fail; a fixture with different current/best weights proves inference uses best weights. Test default missing-run rejection, explicit incomplete status, and a new snapshot that leaves the old selection, predictions and hashes unchanged. Delete/rotate the source fixture checkpoint and confirm the frozen copy still reproduces predictions.

### 3. Build the final grid and keep tuning separate

In `final_eval.py`, construct two combined grids without editing `grid.GRID`: all **test-split** metacells × training chromosomes, and all test-split metacells × chr8/chr9. For descriptive tables split each into `seen` and `heldout` strata, yielding the intended four evaluation cells. Keep the combined test-metacell pool for the lineage contrast, which requires both strata. Exclude training, validation, and excluded cells from this pool. Preserve ordered unit IDs and region IDs everywhere.

Score models with `metrics.evaluate` and ceilings with the corresponding member-cell subset. Fit mean baselines exclusively from training metacells. Within-type means score only supported seen types; absent types are unavailable with a reason, never zero or NaN predictions sent into the scorer. If a subset has no units or no variable regions, emit an explicit unavailable status with counts instead of calling reductions on empty arrays. Freeze RNA k from the existing validation rule, log its validation source, and apply it only on training-chromosome test cells. Do not run `score_baselines` unchanged on test grids. No RNA-neighbour result on unseen chromosomes is a competitor.

**Verify:** `python -m pytest -q tests/test_final_eval.py -k 'grid or baseline or empty'`; expected: shuffled IDs align; observed test labels cannot change fitted preprocessing, k, or predictions; oracle roles and unsupported types are explicit. Changes to test labels may change evaluation metrics and the pre-specified cross-fitted selection, as intended.

### 4. Persist reusable predictions and auditable scores

For each frozen model/seed, write `results/final/experiments/{experiment_id}/snapshots/{snapshot}/pbmc/fold{f}/preds/{model}_s{seed}.npz` containing finite float32 **logits** with ordered `unit_ids` and `region_ids`. Store the combined test units and both region sets in stable source order; metadata maps columns to train/test regions so Plan 002 can select chr8/chr9 exactly. Save a tracked metadata sidecar outside `preds/`, including the NPZ hash, shape, IDs/fingerprints, checkpoint/selection/protocol hashes, model/fold/seed, and inference precision. Do not duplicate predictions for each descriptive stratum.

Write tracked `evaluation.json` and long-form `scores.tsv` within that snapshot/fold directory with model, seed, fold, grid, stratum, region subset, baseline role, metric/value, counts, ceiling, and unavailable reasons. Use JSON null for unavailable values, not nonstandard NaN. Include per-region mean/median Pearson, AUROC and auPR; pooled metrics remain secondary. Keep unrounded numbers in TSV/JSON. Allow deterministic regeneration from frozen predictions; include every scientifically relevant setting in metadata. Checkpoint selection never reads these outputs.

**Verify:** `python -m pytest -q tests/test_final_eval.py tests/test_final_artifacts.py`; expected: chunked vs unchunked fixture predictions agree within stated tolerance, CPU reruns produce identical numeric artifacts, ID/hash mismatches fail, and ignored prediction arrays are not staged.

### 5. Execute final inference after the run inventory is ready

Freeze selection, then run the evaluator for each available protocol fold. Use a declared partial selection for a feedback draft if necessary; do not label missing folds or seeds complete. Validate report hashes against the saved prediction files. Preserve the original selection if later filling the already-planned matrix, and record a new snapshot that links to it; do not tune models using an earlier test snapshot.

**Verify:** the commands in step 1 exit 0 for a valid experiment; `python -m pytest -q -m 'not slow' tests/` passes; `git diff --exit-code -- results/phase1 results/phase2 results/phase3 results/phase4 results/trackM` exits 0. Review skips separately from passes.

## Done criteria

- [ ] Infrastructure milestone: synthetic split, leakage, checkpoint, alignment, and artifact tests pass before real test access.
- [ ] Scientific milestone: each declared model/fold/seed has frozen-checkpoint predictions, hashes, scores, ceilings and explicit coverage status.
- [ ] Final tables contain the four descriptive cells and the combined pool required by the primary comparison.
- [ ] `python -m pytest -q -m 'not slow' tests/` passes in the restored environment; no historical result changed.
- [ ] Missing coverage is visible; no model superiority claim is made here (Plan 002 owns that analysis).
- [ ] Plan index distinguishes infrastructure complete from real-data evaluation complete.

## STOP conditions and maintenance

Run `git diff --stat 62f7326..HEAD -- src/ml4fg/grid.py src/ml4fg/folds.py src/ml4fg/train.py src/ml4fg/train_xchrom.py src/ml4fg/metrics.py src/ml4fg/baselines.py src/ml4fg/checkpoint.py tests/conftest.py` first and reconcile drift. Stop the affected real-data step if data/checkpoint identity is unverifiable, a frozen selection changes, or test values would influence tuning. Continue independent synthetic work when data are missing. Do not fix a failed scientific result by changing metrics or selecting another test checkpoint. Future changes to prediction schema, TF ordering, metacell membership, or protocol require a new version and cross-plan compatibility checks.
