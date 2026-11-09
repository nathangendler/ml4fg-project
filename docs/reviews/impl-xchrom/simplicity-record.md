Simplicity and record review, XChrom port and parity (step 2.4, d5f99ce) and fold 1 training (step 2.5, a4a5255). Read from the commits with `git show`. The working tree is clean.

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| R1 | major | docs/DECISIONS.md, PLAN 2.5 | The reported gate run (4,096 regions) failed for both models, and no doc says so or gives its numbers. The step 2.5 row gives only the protocol and the earlier abandoned run's loss. No debug action is recorded, which the plan requires. | MEASURED. `result` is fail/fail in `xchrom_fold1_val.json`. On fit_regions, RNA has BCE 0.248 and pooled AUROC 0.771, and TF has 0.244 and 0.776, against the region mean's 0.215 and 0.845. A grep of docs and README finds no record. | Add a result line with these numbers, the type mean (0.201 / 0.883), and the debug step planned before 4.3. |
| R2 | minor | scripts/xchrom_fold1.py | The argparse defaults (16384 regions, 15 epochs, patience 3) are the abandoned run's settings. The recorded run used 4096/30/10, and no committed command reproduces it. A default rerun overwrites `models` with the wrong config. | MEASURED. Compare the script defaults with `config` in the JSON. | Make 4096/30/10 the defaults, or drop the flags. |
| R3 | minor | results/phase2/xchrom_fold1_val.json | `earlier_runs` was written by hand. The script cannot produce it. | MEASURED. The script never writes that key. | Say in the DECISIONS row that it is a hand-kept record. |
| R4 | minor | scripts/xchrom_fold1.py, train_xchrom.targets | It rebuilds the grid cell and the baselines by hand, but the DECISIONS row for `grid.grid_cell` says that builder is "for this script, phase 4 and XChrom". `targets` duplicates `GridCell.obs`/`obs_train` and calls `fraction_open` five times. | MEASURED. The two read the same way. Its region mean matches `baselines_fold1.json` (BCE 0.21171). | Use `grid_cell(fold, "val_metacells_x_train_chroms")` and slice it for fit_regions. |
| R5 | minor | src/ml4fg/train_xchrom.py `predict` | Reimplements `metrics.sigmoid`. | MEASURED. metrics.py `sigmoid`. | Call `M.sigmoid`. |
| R6 | minor | scripts/xchrom_fold1.py docstring | It says the gate scores "validation metacells x train chromosomes". The gate is on fit_regions only. | MEASURED. Compare the docstring with the `gate` key. | Reword. |
| R7 | nit | src/ml4fg/xchrom.py | `keras_tower_filters(init, mult, repeat)` and `XChrom(d, noise, dropout)` are never passed non-defaults, and `self.noise` is truth-tested. | MEASURED. git grep. | Make them constants. |
| R8 | nit | docs | No doc records the parity value (1.53e-5, under the 1e-4 limit) or the open after-midcourse AUROC check. README has no step 2.5 command. | MEASURED. Only in the JSON. | One line each. |

**Checked and found correct.** The env record (Apple's channel returns 404, deps from conda-forge, tensorflow-macos from PyPI) is in DEVIATIONS and in the yml header. The 363/407 rounding is now MEASURED from the checkpoint. The Keras `same` pooling against scvi's pad is recorded. The earlier-run numbers in DECISIONS (0.244 vs 0.212, 0.773 vs 0.846, stop at epoch 6, best epoch 3) match the JSON. The 406 TFs, 84,473 regions and parity settings also match. Code comments are only non-obvious whys (`keras_block` pooling, the stub modules in `xchrom_parity_tf.py`). There are no personal names or absolute paths, and no large files (the biggest is the 15.7 KB results JSON). `*.pt` and `*.h5` are gitignored. Both commit messages match their contents. The failure is not spun, but outside the JSON it is not stated at all (R1).

**R1.** Plan 2.5 says "If a check fails, record it and debug before 4.3." The DECISIONS row gives the first run's failure as the reason for the reduced design. It then says nothing about the reduced run, which failed on BCE and AUROC for both inputs, and failed even against the regions the model trained on. A reader of the docs could take the reduced gate to be the fix. The midcourse report and step 4.3 need the failure and a debug plan in the record.

VERDICT: NOT YET

## Round 2 (8dddd54)

All of R1 to R8 are fixed (MEASURED, `git show 8dddd54`). DECISIONS records both failed runs, the underfit debug and the hand-kept `earlier_runs`. The script defaults are the recorded config. `gate_data` uses `grid_cell`, `predict` calls `M.sigmoid`, and the docstring names the seen-region gate. The options are now constants. README gives the parity value and the open AUROC check.

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| S1 | minor | DECISIONS, 2026-11-09 result row | The TF rerun is given as "42 min". Its JSON epoch `seconds` sum to 36.7 min, while the RNA run's 101 min matches its sum (101.1). | MEASURED, JSON history. | Write 37 min, or say the figure includes loading and scoring. |
| S2 | nit | DECISIONS, failed-runs row | The figures 0.249/0.245 vs 0.217, 200 passes and 5e-9 exist only in the untracked `runtime-data.md` review. | MEASURED, `git status`. | Commit the review record. |
| S3 | nit | scripts/xchrom_fold1.py | `--lr` and the `_lr` naming serve a fallback that was not run. | MEASURED. | Optional. |

**Checked and found correct.** Every other number matches the results JSONs: both checkpoints' scores, epochs 30 and 50, both baselines on both region sets, and the earlier runs. The gates are stated honestly. The last epoch passes, the best-chr16 checkpoint fails, both models lose on all train-chromosome regions, and neither beats the within-type mean. Patience is optional and kept for the GPU runs, consistent with the owner's rule. There are no names, absolute paths or new comments. The fixture is 60.7 KB of uint8 sequences, cells, depths and logits, not ignored, and justified in DECISIONS.

VERDICT: NOT YET

## Round 3 (196bda1)

S1 is fixed. MEASURED from the `seconds` of each history in `xchrom_fold1_val.json`, the RNA epochs sum to 101.15 min and the TF epochs to 36.71 min. These match "101 min" and "37 min of training epochs". The JSON does not record the "42 min including loading and scoring" figure. It is now labelled as a separate, wider measure, so it no longer conflicts with the JSON. No other part of DECISIONS changed (MEASURED, word diff), and the results JSON is unchanged since 8dddd54. The new test, `test_predict_logits_runs_a_training_model_in_eval_mode`, has no comments, names or paths. S2 (the review record is still untracked) and S3 remain nits.

VERDICT: GOOD TO GO
