Eval round 4. Holds: endpoint axis/rule/seeds/win; two comparisons; whole-metacell halves with disjointness test; gates with failure actions; validation-only midcourse; strata; scBasset chr16 stopping; no new leakage.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| E4-1 | major | 2.1, 2, 3 | Ceiling uses Spearman-Brown reliability R; max correlation with noisy observed is sqrt(R); all ceilings too low. | MEASURED: evalprobe.py spearman_brown_mean = 2r/(1+r) reported as ceiling ~0.63. INFERRED: corr(truth, observed) = sqrt(R) ~0.79. | Ceiling = sqrt(SB(r_half)) per region, then summarize; same for contrast; recompute section 3. | plan edit |
| E4-2 | minor | 1.7, 2 | 15-cell fallback (ILC fold only) changes the input unit vs training; unnecessary since endpoint n = regions. | MEASURED counts ~440 ILC; INFERRED 440/30 -> 15 metacells. | Keep 30-cell metacells; repeat random half assignment (e.g. 20x, seeds in DECISIONS.md) and average. | plan edit |
| E4-3 | minor | 2.1 | Wording weights predicted and observed contrasts differently; held-out-lineage weighting unstated. | MEASURED 2.1 text | Same weights for predicted and observed on both sides; state lineage weighting. | plan edit |
| E4-4 | nit | 2.1 | Half-assignment seed not fixed. | | Record in 0.3. | |
| E4-5 | nit | 1.7 | Fallback trigger level ambiguous. | | Goes with E4-2. | |
| E4-6 | nit | 2.1 | Singleton seen types land in one half. | | Accept or one clause. | |

VERDICT: NOT YET
