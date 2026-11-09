Steps 2.1-2.3 review, statistics lens.

## Round 1 (d919262)
VERDICT: NOT YET (one minor).
MEASURED: independent implementations agree to ~1e-15 on per-region Pearson/AUROC/auPR, cross-fitted differential set and contrast, Pearson and contrast ceilings (synthetic, fold 1 and 2 validation, mock held-out split); halves identical; no selected region constant on scoring half.
| id | sev | finding | fix |
|---|---|---|---|
| S1 | minor | Pearson ceiling reads low on sparse regions by more than the stated 0.01-0.03 (fold 2 val partly-defined regions: type_mean 0.434 > ceiling 0.317; simulation with 23 units: ceiling mean 0.665 vs perfect 0.703, medians 0.800 vs 0.805). | Restate bias as up to ~0.04 with few units; keep medians; optionally report ceiling on regions defined in all 20 splits. |
| S2-S4 | nit | Ceiling drops n_undefined regions; contrast vs contrast-ceiling region sets differ on all/variable sets; kNN k chosen on same set. | Optional. |
Choices judged sound: 1/n_cells AUROC weighting (+0.001/+0.006 vs per-cell); constant prediction Pearson 0 (score in float32); ceiling averaging over defined splits (closer to truth); variable set on scored regions (training cells only).

## Round 2 (1ee7069, 53fbf03)

**S1 fixed.** MEASURED. DECISIONS and PLAN step 2.1 now say the mean reads low by up to about 0.04 when units are few, and keep "at ceiling" on medians. `_Ceiling.result` adds `pearson_ceiling_every_split_*`. My independent computation reproduces the committed values exactly.

| fold (val x train chroms) | regions defined in every split | every-split ceiling mean / median (JSON) | independent |
|---|---|---|---|
| 1 | 82,035 | 0.5602 / 0.6387 | 0.5602 / 0.6387 |
| 2 | 61,626 | 0.4701 / 0.5380 | 0.4701 / 0.5380 |

`n_splits` counts every seed, so `r_count == n_splits` is the right test for "defined in all 20". `pytest tests/test_metrics.py tests/test_baselines.py` gives 33 passed (MEASURED).

**New code checked.**
- `fold_win` requires the lower bound to be strictly above 0. A NaN bound gives no win, which is conservative. It matches section 2.
- `overall_claim` requires exactly 3 folds and at least 2 wins. It matches section 2.
- `seed_average` takes equal-weight sigmoid means over shared seeds. It matches "predictions averaged over seeds before scoring".
- Single-model intervals are marked descriptive only. The win rule reads only `diff`.
- Scoring `type_mean` on seen-type units only removes the NaN-row hazard.

All of these are sound (INFERRED, from reading the code against section 2).

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| S5 | nit | `metrics.py` `contrast` (also used by `evaluate` and `crossfit`) | `as_prediction` covers `score` and `paired_bootstrap` but not `contrast`. The contrast in `evaluate`/`crossfit` therefore uses float64 predictions, while the bootstrap point estimate uses float32. | MEASURED. On the toy fold the two estimates differ by 1.5e-9. A prediction constant at float32 but varying by 1e-10 gets contrast -0.060 via `contrast` and 0 via the bootstrap path. | Call `as_prediction` in `contrast`. |
| S6 | nit | `metrics.py` `_Ceiling.result` | The every-split ceiling has no matching metric on the same regions, so the two are compared on different region sets. | MEASURED, fold 2. Metric mean 0.4192 on all regions vs 0.4231 on the every-split regions. The gap is small. | Optional. Report the metric on the same subset. |

Round 1 nits S2 to S4 still stand. They are optional.

VERDICT: GOOD TO GO
