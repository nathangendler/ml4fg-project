Steps 2.2-2.3 review, baselines lens (d919262). VERDICT: NOT YET (one major).
MEASURED clean: all baselines training-only; X_pca from training-fit PCA; k chosen on validation; validation units hold no held-out cells; roles correct; independent reimplementation matches to 1e-15; rerun byte-identical.
| id | sev | finding | fix |
|---|---|---|---|
| B1 | major | Validation metacells x chr16 (step 4.3 early-stop cell, closest validation copy of headline cell) not scored. | Add GRID entry, both mean baselines labelled oracle, no kNN. |
| B2 | minor | NaN prediction rows scored silently as Pearson 0. | Assert finite preds; score type_mean on seen-type units only. |
| B3 | minor | Grid slicing, variable set and ceilings inline in script. | Factor out a function for phase 4 reuse. |
| B4-B6 | nit | Region-mean Pearson 0 note; kNN k chosen on same set; no commit hash in results. | Optional. |

## Round 2 (1ee7069 code, 53fbf03 results)

Earlier findings, all MEASURED:
- B1 fixed. `grid.GRID` has `val_metacells_x_chr16`. Both mean baselines on it are labelled oracle and kNN is absent. An independent numpy reimplementation reproduces the within-type mean there for each fold (table below).
- B2 fixed. `score` raises "predictions must be finite" on a NaN row. `score_baselines` scores the type mean on seen-type units only and records `n_unseen_type_units`. `test_type_mean_scores_seen_type_units_only` covers this.
- B3 fixed. `grid.grid_cell` builds units, regions, observed values, training values, the variable set (training metacells only) and ceilings. `score_baselines` holds the scoring and the script is a thin loop. `test_baselines_use_training_metacells_only` checks every cell, both roles and the kNN neighbours against hand-built values.
- B6 fixed. Each fold JSON records `commit` (1ee7069).
- B4 and B5 are unchanged nits and are not repeated.

Re-verification, all MEASURED:
- 33 tests pass in `tests/test_metrics.py` and `tests/test_baselines.py`.
- A scratch copy of `run_baselines.py` reproduces all four result files exactly, apart from the `commit` field.
- Float32 scoring moves the earlier numbers by at most about 1e-8.
- Validation metacells still hold no held-out or unseen-type units (`n_unseen_type_units` 0).

| fold | within-type mean on val x chr16, reported (mean / median) | independent | ceiling median |
|---|---|---|---|
| 1 | 0.5054 / 0.5420 | 0.5054 / 0.5420 | 0.617 |
| 2 | 0.4126 / 0.4229 | 0.4126 / 0.4229 | 0.491 |
| 3 | 0.5287 / 0.5644 | 0.5287 / 0.5644 | 0.628 |

New findings:

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| B7 | nit | `scripts/run_baselines.py` | `commit` is `HEAD` even on a dirty tree. My rerun on the current tree, which has uncommitted DECISIONS and DEVIATIONS edits and untracked step 2.4 to 2.5 files, recorded `53fbf03` with no dirty flag. | MEASURED | Also record `git status --porcelain` non-empty as `dirty`. |
| B8 | nit | `src/ml4fg/baselines.py` `score_baselines` | If every unit is of an unseen type, the type mean scores an empty array and `score` raises ValueError instead of returning nothing. This cannot happen on validation cells. | MEASURED (`score` on shape (0, 5)) | Skip the type mean when `seen` is empty. |

No blockers, majors or minors remain under this lens. The results JSON now has all three validation cells with ceilings, roles, k and k-curve, BCE and pooled AUROC. That is enough for the midcourse table and the step 2.5 and 3.2 gates.

VERDICT: GOOD TO GO
