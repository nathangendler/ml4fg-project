# PBMC replication results

The selected tier contains **9 of 27 reference runs**: three models across all three PBMC folds, with training seed 0 only. The three original fold-1 predictions were reused; only the six new models required inference. Eighteen additional-seed runs remain deferred.

These comparisons are descriptive. The intervals resample metacells and regions conditional on the fitted models; they do not estimate training-seed uncertainty. The full-study model-superiority claims remain null, and the two comparisons have no family-wise adjustment.

## Paired lineage-contrast comparisons

The registered endpoint is cross-fitted lineage-contrast Pearson on chr8/chr9, with 20 fixed assignments, 2,000 selected regions and 10,000 paired replicates. Each difference is cross-attention minus the named comparator.

| Fold / held-out lineage | Comparator | Difference | Paired 95% interval | Undefined replicates |
|---|---|---:|---|---:|
| 1 / B cells | adaLN | 0.069830 | [0.008683, 0.213798] | 0 / 10,000 |
| 1 / B cells | TF-input XChrom | 0.346878 | [-0.041957, 0.558966] | 0 / 10,000 |
| 2 / Monocytes | adaLN | -0.050597 | [-0.103775, -0.014822] | 0 / 10,000 |
| 2 / Monocytes | TF-input XChrom | 0.542650 | [0.428019, 0.744454] | 0 / 10,000 |
| 3 / ILC | adaLN | 0.001825 | [-0.058189, 0.028400] | 0 / 10,000 |
| 3 / ILC | TF-input XChrom | 0.026516 | [-0.017438, 0.104460] | 0 / 10,000 |

## Checkpoint selection and stopping

All checkpoints were chosen by minimum validation-metacell × chr16 BCE. Time-limited runs are censored, not converged. The six new runs have shorter prospective budgets than the reused historical runs; training duration therefore limits comparisons across folds.

| Fold | Model | Seed | Selected validation BCE | Training-loop hours | Stop reason |
|---|---|---:|---:|---:|---|
| 1 | adaLN | 0 | 0.252315 | 6.6812 | patience |
| 1 | Cross-attention | 0 | 0.250356 | 12.0000 | budget |
| 1 | TF-input XChrom | 0 | 0.250404 | 1.2036 | patience |
| 2 | adaLN | 0 | 0.241150 | 2.5500 | budget |
| 2 | Cross-attention | 0 | 0.240977 | 4.5000 | budget |
| 2 | TF-input XChrom | 0 | 0.241976 | 0.6199 | budget |
| 3 | adaLN | 0 | 0.251625 | 3.6500 | budget |
| 3 | Cross-attention | 0 | 0.252971 | 6.2500 | budget |
| 3 | TF-input XChrom | 0 | 0.251613 | 0.6227 | budget |

## Evidence and cost

The full evaluation files contain secondary metrics, seen/held-out strata, baseline roles, counts and measurement-noise ceilings. Positive combined-pool lineage contrast does not establish accurate prediction of variation within an unseen lineage. Region/type-mean chr8/chr9 baselines are oracles, and the variable-region subset is target-informed.

- [Fold 1 evaluation (original, reused)](../../../pbmc-final/snapshots/evaluation-2026-11-29/pbmc/fold1/evaluation.json)
- [Fold 2 evaluation](pbmc/fold2/evaluation.json)
- [Fold 3 evaluation](pbmc/fold3/evaluation.json)
- [Paired comparison JSON](uncertainty/primary_comparisons.json) and [TSV](uncertainty/primary_comparisons.tsv)
- [Frozen model selection](model_selection.json), [artifact fingerprints](summary_provenance.json), and [cost ledger at completion](cost_at_completion.json)

The cumulative ledger accounts for **$19.915191**, including conservative allowances pending final billing. This is not a finalized invoice. A further $3.490075 remains reserved within the inference/interpretation allocation, with $3 contingency retained under the cumulative $30 ceiling. Credits do not increase that ceiling.

The original fold-1 evaluation uses the sequential point-statistic implementation; its bootstrap points can differ slightly at floating-point region-selection ties. The registered bootstrap's own points and paired intervals are used consistently here. Biological interpretation and the remaining report-scope work are separate milestones.
