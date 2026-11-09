Steps 2.1-2.3 review, endpoint lens (d919262). VERDICT: NOT YET (two minors).
MEASURED: paired_bootstrap matches pre-registration (stratified metacell resampling, one shared region resample, copies keep halves, selection redone per replicate, percentile interval, point equals crossfit contrast). No test number computed. Skip rule prediction-independent, cannot favour a model (skipped pairs: fold 3 0.026%). Coverage sim (fold 3 sizes): difference coverage 0.96 (true diff 0.10, win rate 1.00) and 0.98 (equal skill, false win 0.005). 48 ms per replicate.
| id | sev | finding | fix |
|---|---|---|---|
| E1 | minor | Single-model percentile intervals biased low (coverage 0.24-0.50); difference unaffected. | Label single-model intervals descriptive only. |
| E2 | minor | Seed averaging (probabilities vs logits, weights, failed seed) unpinned. | Log line plus helper. |
| E3 | nit | Win rule and 2-of-3 not in code. | Small function, strict inequality. |
| E4 | nit | Draw order, constant-vector r=0, tie-breaking pinned only by code. | Name commit in log. |

## Round 2 (1ee7069, 53fbf03)

All four round 1 findings are fixed. The full metrics and baselines test suite passes (33 tests, MEASURED).

| id | Status | Evidence |
|---|---|---|
| E1 | Fixed | MEASURED. `paired_bootstrap` marks `a` and `b` `descriptive_only`, and a log line says the win rule uses only the difference. |
| E2 | Fixed | MEASURED. `seed_average` averages sigmoid probabilities with equal weight over the shared seeds, and a log line covers failed seeds. |
| E3 | Fixed | MEASURED. `fold_win` requires `diff.lo > 0` strictly, and `overall_claim` requires exactly 3 folds with at least 2 wins. Both are tested. |
| E4 | Fixed | MEASURED. The endpoint log line names `d919262`, and each `results/phase2/baselines_fold*.json` records commit `1ee7069`. |

No test-grid number exists (MEASURED). `grid.GRID` defines only validation-unit and train-unit cells. The rerun results hold `val_metacells_x_train_chroms`, `val_metacells_x_chr16` and `train_metacells_x_chr16` only.

### New findings

| id | Severity | File | Finding | Evidence | Fix |
|---|---|---|---|---|---|
| F1 | nit | `DECISIONS.md` (win-rule line), `paired_bootstrap` docstring | The stated cause of the low single-model intervals is mostly wrong. Most of the downward shift comes from resampling metacells, not from redoing selection. | MEASURED in `tmp/review/endpoint/fixedsel.py` (one synthetic fold 3 dataset, 200 replicates). The point estimate is 0.813. The replicate mean is 0.785 with selection redone and 0.792 with selection fixed, so 0.021 of the 0.029 shift remains without reselection. Round 1 found no shift with regions-only resampling, which also redoes selection. | Change the reason to say that resampling metacells with replacement adds noise to the observed and predicted differences. That noise pulls each correlation toward 0, and the pull largely cancels in the difference. |
| F2 | nit | `metrics.seed_average` | It takes logits and applies a sigmoid. A caller passing probabilities would apply the sigmoid twice with no error. It also intersects seeds across every model in the dict. Passing main, XChrom with TF input and adaLN together would therefore drop a seed missing from adaLN in the main versus XChrom comparison too. | INFERRED, read in the code. This only matters if a seed is lost for good. | Say in the log line that it is called once per comparison with logits. Alternatively, assert that the inputs are not all inside [0, 1]. |
| F3 | nit | `DECISIONS.md` endpoint line | The pin names `d919262`. The endpoint code that will run is at `1ee7069`, which adds a float32 cast in `as_prediction` and an `rng` argument. Draw order, tie-breaking and r = 0 are unchanged (MEASURED, diff read). | MEASURED in `git show 1ee7069`. | Name `1ee7069` as the pinned endpoint code. |

None of these changes the primary endpoint's value or the win decision.

VERDICT: GOOD TO GO
