# Paired uncertainty for the existing PBMC fold-1 checkpoints

This Plan 002 appendix compares the three frozen seed-0 models on the combined test-metacell pool: 31 seen-type and 25 held-out B-cell metacells, across 7,788 regions on chr8/chr9. The endpoint is cross-fitted lineage-contrast Pearson correlation. All model selection, predictions and the earlier evaluation remain unchanged.

| Comparison | Paired difference | Paired 95% percentile interval | Undefined replicates |
| --- | ---: | ---: | ---: |
| Cross-attention (`main_reg`) − TF-input XChrom | 0.346878 | [−0.041957, 0.558966] | 0 / 10,000 |
| Cross-attention (`main_reg`) − adaLN | 0.069830 | [0.008683, 0.213798] | 0 / 10,000 |

The interval for the XChrom comparison includes zero. The adaLN comparison has a positive interval conditional on these fitted models and this fold. Both comparisons remain **descriptive only**: this snapshot has one training seed and one of three PBMC folds, and the three-fold/three-seed reference matrix is incomplete. The paired resampling does not measure training-seed variation, cross-fold replication or transfer to another dataset. `fold_win` and both overall claims are null. Cross-attention also uses its frozen, budget-stopped checkpoint; convergence was not established. The two comparisons have no family-wise multiplicity adjustment.

The bootstrap point estimates are 0.262863 for cross-attention, 0.193034 for adaLN and −0.084014 for TF-input XChrom. Per-model intervals are recorded as descriptive quantities in the JSON; model comparisons use the **paired-difference** intervals above.

The unchanged `ml4fg.metrics.paired_bootstrap` runs 10,000 replicates per pair, bootstrap seed 0, the 20 fixed assignment seeds 0–19, and 2,000 selected differential regions. Each replicate jointly resamples regions for both models, resamples metacells within the seen/held-out strata, carries each copied unit's original cross-fit assignment, and repeats differential-region selection. Predictions are sigmoid probabilities averaged equally across the exact matched seed set, here `[0]`; ordinary RNA-input XChrom is excluded. Input data, unit/region order, TF identity, checkpoint provenance and prediction hashes are checked before comparison.

The bootstrap's points differ by approximately 0.000008–0.000012 from the earlier descriptive evaluation. The original sequential and batched weighted-mean implementations resolve floating-point ties differently at the 2,000-region selection boundary: one region changes in each of two of the 40 selection/scoring pairs. Independently recomputing each route reproduces its own recorded points. Historical scientific code was preserved, and the paired intervals retain the registered bootstrap's own point estimates.

The scientific records are [primary_comparisons.json](primary_comparisons.json) and [primary_comparisons.tsv](primary_comparisons.tsv). Reproduce them from the repository root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -I scripts/final_compare.py \
  --protocol results/final/protocol.json \
  --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json
```

Execution used local CPU only, with Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1; no Modal resources were used. The first full pass took 914.73 seconds for the two bootstraps, excluding input verification/loading. An independent second full pass took 855.96 seconds and reproduced the scientific JSON and TSV **byte for byte**. The original selection, evaluation JSON and scores TSV also retained their SHA-256 hashes. Wall times are excluded from the scientific payload; [replay_verification.json](replay_verification.json) records the check and timings.

Verified scientific artifact SHA-256 values:

```text
primary_comparisons.json  bbdc4d95669bfab356ca733ca5b0dbea881e31a5deb7ee2876e9747572b61a53
primary_comparisons.tsv   8d2c6321cc0d63504ac7c25b77f4dca90a93872355526890a84692dd4fb35b50
```
