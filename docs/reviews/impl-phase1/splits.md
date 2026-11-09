Phase 1 review, splits and metacells lens. VERDICT: NOT YET (two minors).
| id | sev | finding | fix |
|---|---|---|---|
| S1 | minor | Plasma cells dropped from training in every fold (11 training cells < 15) but section 2 says they train in the B fold; pDC has 3 training metacells and none in val/test. Not logged. | DECISIONS line; edit section 2 sentence; note pDC. |
| S2 | minor | k-means leaves small metacells (fold 2: 7 eval metacells under 15, smallest 3); a 1-cell eval metacell would break the 2.1 half-split. Ceiling fold 1/2/3 mean/median 0.576/0.642, 0.447/0.480, 0.570/0.646 (5 half-splits). | Keep k-means; record that 2.1 skips metacells with < 2 cells in the half-split ceiling and reports the count. (Merge alternative not taken.) |
| S3 | nit | No test that cells.tsv.gz barcodes match atac.h5ad obs_names. | One-line assert. |
MEASURED clean: no leakage (HVG/PCA on fold training cells; k-means within split and type); fold 1 rebuild identical; region split 7,788 / 3,635 / 84,473; metacell targets and CP10k TF input as section 2; load_fold gives member barcodes, types, split, held-out flag, n_cells, PCs; untrained list consistent; 17/17 fold tests pass.

## Re-review of 4150063, d0f9014
S1-S3 fixed. Folds rebuild exactly; PCA training-only; excluded cells in no metacell, counts sum to 10,497 per fold; CD8a/a drops below 15 training cells in ILC fold (reported in dropped_types); load_fold with sequences 3-4 s, ~0.5 GB; 28 fold tests pass. Nit: Monocytes untrained list adds FOSL1 under the recorded rule.
VERDICT: GOOD TO GO
