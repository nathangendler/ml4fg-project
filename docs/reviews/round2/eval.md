Lens: evaluation validity, round 2. Probe: 74e9180a scratchpad probe/evalprobe.py (chr8+chr9 8,116 regions, Leiden as types, 10% test, ~30-cell metacells, types <15 dropped; 35 test metacells from 13 of 19 clusters). Round-1 E1, E3-E9 present.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| V1 | major | 2.6, grid | scBasset cannot score any grid cell (no embeddings for non-training cells). | MEASURED: HANDOFF scBasset row; PLAN 2.6 checks on training cells. | Add a column training metacells x test chromosomes (scBasset, XChrom, main compete), or cut scBasset. | owner decision |
| V2 | major | 2.5, 2.6, 3.2 | Per-region mean is constant across units: per-region Pearson undefined, per-region AUROC 0.5; any non-constant model "beats" it. Gate catches nothing. | INFERRED (arithmetic) | Gates use validation BCE or pooled AUROC vs per-region mean, and per-region metrics vs within-type mean. | plan edit |
| V3 | major | 2.1 | Bootstrap over regions ignores sampling of cells/metacells. | MEASURED (probe): 95% CI width of mean per-region Pearson 0.010 resampling regions vs 0.064 resampling metacells. | Resample metacells (or both); report seed spread and each fold separately. | plan edit |
| V4 | major | 2.1, grid | On seen types the headline Pearson is near-saturated by the type mean; no noise ceiling. | MEASURED (probe): type-mean oracle Pearson 0.59 mean / 0.63 median; split-half r 0.31 -> reliability 0.40, ceiling ~0.63; own-fraction oracle median per-region AUROC 0.855. | Report split-half noise ceiling with every metric. Fix held-out-lineage contrast as primary endpoint before test scoring. | plan edit |
| V5 | major | 7.1 | Headline-unit choice has no common metric between metacell and single-cell models. | INFERRED | Score both on the same validation metacells; average single-cell predictions within each metacell. | plan edit |
| V6 | minor | 2.1, 7.2 | No pre-registered primary comparison. | INFERRED | One primary metric, grid cell and region set in DECISIONS.md before test scoring. | plan edit |
| V7 | minor | 2.1 | Lineage-differential set chosen from the same test cells it is scored on (regression to the mean); seen-type mean unspecified. | INFERRED | Select on one random half of test cells, score on the other; name the seen-type cells. | plan edit |
| V8 | minor | 1.7, 2.1 | Aggregation, constant-region rule and metacell-size weighting unspecified; dropping types <15 removes rare seen types. | MEASURED (probe): 13 of 19 clusters kept; metacells 15-44 cells. | Fix aggregation (mean and median), constant rule, weighting; report dropped types. | plan edit |
| V9 | nit | 4.3 | Early-stopping validation set not stated. | INFERRED | Validation cells x chr16. | plan edit |

VERDICT: NOT YET
