Steps 2.1-2.3 review, test-validity lens (d919262). VERDICT: NOT YET (two majors).
MEASURED: 21 tests pass; 54 mutants, 22 killed, 32 survived (harness in reviewer scratch).
| id | sev | finding | fix |
|---|---|---|---|
| T1 | major | No test of paired_bootstrap replicate construction; six plan rules (copies keep halves, one region vector, stratified resampling) breakable with tests green. | Fake rng with known multiplicities; assert replicate equals _crossfit_contrast on explicit copies with original halves and one shared region index. |
| T2 | major | Barcode-disjointness test always passes (complementary masks via test-built cell_unit); signed-difference selection survives. | Hand-built fold with known +/- differences; assert exact selection; map barcodes through code's own membership. |
| T3 | minor | Contrast ceiling tested only where all values are 1. | Known-answer case r~0.5, unequal halves. |
| T4 | minor | Cell weighting in per-region metrics undetected. | Imperfect prediction, unequal n_cells, literal expected value. |
| T5 | minor | Singletons in scoring half untested. | Assert differential ceiling on singleton fold. |
| T6 | minor | Seeds and pre-registered constants unpinned. | Pin constants and first rows of assign_halves. |
| T7 | minor | No smoke test that baselines use training data only. | Toy-fold smoke test. |
| T8 | nit | Variable-set weighting test insensitive. | Inputs where weighting flips ranking. |

## Round 2 (1ee7069, 53fbf03)

MEASURED: the two test files pass, 33 tests. The non-slow suite gives 147 passed and 1 skipped with the env active. Without the env active, `test_figures` fails because `make` calls `python` from PATH. I reran the round-1 harness with anchors moved to `grid.py` and `score_baselines`, plus 21 new mutants and 2 more for k selection. 60 of 65 die, and 2 of the 4 survivors are equivalent.

T1 to T8 are fixed (MEASURED). Every round-1 survivor now dies, including the bootstrap halves, region and stratum mutants, selection on signed differences, the contrast-ceiling weighting, square root and scoring-half mutants, singletons in the scoring half, the pinned seeds and constants, cell weighting added to per-region metrics, and every validation-cell leak in the baselines. I checked the hand values by hand: Pearson 0.35/sqrt(0.19), AUROC 13/18, auPR 5/6.

Equivalent survivors:
- `corr_cols` constant-prediction guard removed. The claim holds. `as_prediction` casts to float32, so n equal copies sum exactly in float64 and the column mean equals the value. MEASURED: 28,000 constant float32 columns with n from 3 to 3000 all had zero deviation.
- `grid_cell` passes cells outside the units (`cu == -1`) to `ceilings`. `half_split` only collects cells with `cell_unit == u` for u ≥ 0, so nothing changes (INFERRED from the code, MEASURED survives).

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| T9 | minor | `metrics.paired_bootstrap` | No test checks how the replicates become the diff interval. Sorting each model's replicates before subtracting breaks the pairing and survives. Narrowing the interval to 5 to 95 also survives. Every bootstrap test either uses `n_boot=1` or checks only `lo > 0` or identical models. | MEASURED, mutants `unpaired_bootstrap_diff` and `interval_90` | Run `FixedRng` with 3 or more replicates. Assert that `diff` lo and hi equal `np.percentile(reps_a - reps_b, [2.5, 97.5])` of the explicit replicates. |
| T10 | minor | `baselines.score_baselines` | The test checks `k == argmax(k_curve)` against the code's own curve and never checks the curve values. Choosing k on training metacells survives, and that always picks k = 1 because each metacell's nearest neighbour is itself. Choosing k by BCE also survives. | MEASURED, mutants `knn_curve_on_train_units` and `knn_curve_wrong_criterion` | Assert each `k_curve[k]` equals `M.score(mean of the k nearest training rows, cell.obs)["pearson_mean"]`, computed independently. |
| T11 | nit | `metrics.roc_pr_cols` | The new empty-input guard (`n == 0`) is untested. | MEASURED, `empty_roc_guard_removed` survives | Add `score` on zero units, or drop the guard if no caller reaches it. |

Harness and results are at `tmp/review/tests/r2/` (`mutate2.py`, `extra2.py`, `results_r2.txt`).

VERDICT: NOT YET

## Round 3 (b7cbaf9)

MEASURED: `tests/test_metrics.py` and `tests/test_baselines.py` pass, 35 tests. I reran the round-2 harness (65 mutants, including the two k-selection mutants) on a scratch copy of `b7cbaf9`. 63 die. The two survivors are the ones judged equivalent in round 2, the constant-prediction guard and cells outside the units passed to `ceilings`.

| finding | status | killed by |
|---|---|---|
| T9, sorting replicates before subtracting (`unpaired_bootstrap_diff`) | fixed | `test_bootstrap_interval_is_percentiles_of_paired_replicate_differences` |
| T9, 5 to 95 interval (`interval_90`) | fixed | same test |
| T10, k chosen on training metacells (`knn_curve_on_train_units`) | fixed | `test_baselines_use_training_metacells_only` |
| T10, k chosen by BCE (`knn_curve_wrong_criterion`) | fixed | same test |
| T11, empty guard removed (`empty_roc_guard_removed`) | fixed | `test_roc_pr_cols_with_no_units_is_undefined` |

The new tests do not rely on the code they check (INFERRED from reading them).
- **T9.** The expected replicates come from `crossfit` run on explicit metacell copies with their original halves. `crossfit` builds its means through `lineage_diff` and `crossfit_pairs`, not through the matrix weights in `_crossfit_contrast`. The interval comes from `np.percentile` of the paired differences. The test also asserts that the unpaired version differs on this draw.
- **T10.** Each curve value is recomputed from the test's own distance ranking, with its own constant-column rules and `np.corrcoef`.
- **T11.** The test asserts the literal shape and NaN values.

I found no new defects. The DECISIONS change only repoints the endpoint pin to `1ee7069`, and it says what changed since `d919262`.

VERDICT: GOOD TO GO
