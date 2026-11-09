Eval round 3. Holds: metacell+region bootstrap, train-metacell x test-chr column (no leak), 7.1 same-cell comparison. Gaps in endpoint, gate, cross-fit.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| E3-1 | major | 2, 2.1, 7.2 | Primary endpoint undefined: "per region correlation" of one scalar per region; no fold, seed, win rules. | MEASURED: 2.1 contrast wording; folds never only averaged; 3 seeds. INFERRED: needs regions as axis. | Pearson across regions of predicted vs observed differences; fix differential-set rule (statistic, top-N/threshold); mean over seeds; per-fold win = paired bootstrap CI of main minus XChrom+TF above 0; unit if 7.1 picks single cells. | plan edit |
| E3-2 | major | 2.5, 3.2 | Gate vs within-type mean (0.59 vs ceiling ~0.63) can fail a correct, undertrained Mac model and block GPU spend; 2.5 has no failure action. | MEASURED: section 3; 3.2 wording. | Block only on validation BCE and pooled AUROC vs per-region mean; within-type comparison reported as a result; name 2.5 failure action. | plan edit |
| E3-3 | minor | 2.1, 1.7 | Cross-fit halves split cells, but metacells span halves. | MEASURED | Assign whole test metacells to halves, stratified by type; disjointness test on member barcodes. | plan edit |
| E3-4 | minor | 2.1 | Noise-ceiling procedure unstated per metric. | INFERRED | Pearson: split member cells + Spearman-Brown; AUROC: own-fraction oracle; contrast: split-half within each cross-fit half. | plan edit |
| E3-5 | minor | 4.3, 6 | Midcourse table may contain fold-1 test numbers before endpoint registration. | MEASURED | Midcourse validation-only, or register endpoint before 4.3. | plan edit |
| E3-6 | nit | 2.1 | Bootstrap strata unstated. | | State strata. | |
| E3-7 | nit | 2.6 | Fold 1 lineage unnamed; scBasset stopping set. | | Name; train metacells x chr16. | |
| E3-8 | nit | 2.1 vs 2 | Weighting difference unexplained. | | One clause. | |

VERDICT: NOT YET
