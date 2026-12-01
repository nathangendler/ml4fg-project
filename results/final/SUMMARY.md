# PBMC final test evaluation — 29 November 2026

The three existing fold-1, seed-0 models have now been evaluated on the frozen test split. Cross-attention has the highest observed chr8/chr9 lineage-contrast correlation in this snapshot, but all three models have weak correlations within held-out B cells. These results are descriptive: they do not establish model superiority or generalization to the other held-out lineages.

![Primary contrast and four descriptive test strata](../../figures/final/pbmc_fold1_test.png)

The [vector figure](../../figures/final/pbmc_fold1_test.svg) is generated directly from the frozen JSON by `scripts/plot_final_evaluation.py`.

## Coverage and selection

The snapshot contains **3 of the 27 reference runs**: regularized cross-attention (`main_reg`), regularized adaLN (`adaln_reg`), and TF-input XChrom (`xchrom_tf`), each at fold 1 / seed 0. It covers 56 test metacells: 31 from seen lineages and 25 held-out B-cell metacells. They are scored on 84,473 training-chromosome regions and 7,788 untouched chr8/chr9 regions. Training and validation metacells are excluded from these test pools.

Original processed data and checkpoints were recovered from the documented GCS backup and verified against checksums and historical validation reports. The [prospective protocol](protocol.json) and [model selection](experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json) were frozen before test inference. Each model uses its minimum-validation-BCE `best_state`; the cross-attention run was budget-stopped at 12 hours, while adaLN and XChrom stopped by patience. No training or test-based checkpoint selection was performed.

## Primary descriptive result

The primary statistic is the **cross-fitted lineage-contrast Pearson correlation on chr8/chr9**, using the combined seen/held-out pool. Differential regions are selected on one half and scored on the other: 2,000 regions per direction, 20 fixed assignments, 40 valid directional scores. This is a correlation of held-out-versus-seen accessibility differences, distinct from mean per-region correlation across metacells.

| Model | Primary contrast Pearson | All-region mean Pearson | All-region mean AUROC | All-region mean auPR | BCE |
|---|---:|---:|---:|---:|---:|
| Cross-attention | 0.262872 | 0.304653 | 0.632814 | 0.115056 | 0.228700 |
| adaLN | 0.193043 | 0.291641 | 0.622694 | 0.113768 | 0.231532 |
| TF-input XChrom | -0.084002 | -0.025959 | 0.593529 | 0.102445 | 0.550457 |

The corresponding member-cell split-half contrast ceiling is 0.982499; the all-region mean Pearson ceiling is 0.563453. These are estimated measurement-noise ceilings, not confidence intervals.

The subsequent [paired bootstrap analysis](experiments/pbmc-final/snapshots/evaluation-2026-11-29/uncertainty/README.md) reuses the saved predictions, with 10,000 replicates per comparison and joint metacell/region resampling. Cross-attention minus adaLN is **0.069830**, with a 95% interval of **[0.008683, 0.213798]**; cross-attention minus TF-input XChrom is **0.346878**, with **[-0.041957, 0.558966]**. Both have zero undefined replicates. These intervals are conditional on the three fitted fold-1/seed-0 models and do not measure training-seed uncertainty or establish a three-fold claim. The registered batched bootstrap statistic has a small numerical difference from the original sequential point estimates above; the appendix records its own point estimates and the boundary-region tie explanation. The original evaluation artifacts remain unchanged.

## Four descriptive evaluation cells

Mean per-region Pearson across metacells:

| Model | Training chromosomes: seen | Training chromosomes: held-out B | chr8/chr9: seen | chr8/chr9: held-out B |
|---|---:|---:|---:|---:|
| Cross-attention | 0.405466 | 0.016732 | 0.377466 | 0.013617 |
| adaLN | 0.392652 | 0.056330 | 0.372603 | 0.045004 |
| TF-input XChrom | -0.012589 | -0.083427 | -0.024214 | -0.070977 |

All seen strata contain 31 metacells; held-out strata contain 25. Constant observed regions are excluded by the original correlation/ranking metric definitions: the scored region counts are 84,393 / 79,666 on training chromosomes and 7,774 / 7,273 on chr8/chr9 for seen / held-out strata, respectively. BCE retains all regions. The complete tables include mean and median correlations, AUROC, auPR, pooled metrics, variable-region summaries, and ceilings.

The combined-pool contrast and within-B-cell correlations answer different questions. Positive lineage contrast does not imply that variation among unseen B-cell metacells is accurately predicted.

XChrom's poor test calibration is concentrated in two metacells, one held-out Memory B and one seen helper T, which contribute **59.8% of total BCE loss**. Exact validation replay, matching ordered IDs, and a 448-logit CPU comparison with the original predictor found no inference integration defect (maximum logit difference 0.000054). The [post-evaluation diagnostic](xchrom_test_diagnostic.json) records extreme learned cell embeddings and overprediction in these two units. This describes the selected fold-1/seed-0 model's failure; its cause and generality across folds/seeds remain unestablished. No units were excluded and no model or score was changed after this check.

## Baselines and interpretation limits

RNA-neighbour **k = 20** was selected using validation metacells on training chromosomes only. On test metacells and training chromosomes its mean per-region Pearson is 0.418679 and BCE is 0.215833. It has no chr8/chr9 competitor result.

Region-mean and type-mean baselines use training metacell ATAC. Their chr8/chr9 results are explicitly **oracles**, since they observe those chromosomes' targets. The type-mean baseline supports only the 31 seen-type metacells; its chr8/chr9 Pearson of 0.523577 must not be compared as a matched 56-metacell competitor. The chr8/chr9 variable-region subset also uses training-cell ATAC on those chromosomes and is labelled descriptive and target-informed. Undefined strata and metrics are recorded as unavailable/null, rather than fabricated zero predictions.

Folds 2 and 3 are being trained under a separate [frozen replication protocol](protocol-replication.json), selected using measured cost and coverage. It adds six time-capped seed-0 runs and defers eighteen additional seeds. Their results and biological interpretation remain outstanding. The source dataset's preprocessing and budget-stopped checkpoints are inherited constraints. Training choices must not use these test outcomes; the additional runs require a new immutable evaluation snapshot.

## Validation, artifacts, and cost

Before test inference, each checkpoint reproduced its original chr16 validation BCE **exactly** at the historical precision: cross-attention 0.2503561974, adaLN 0.2523150444, and XChrom 0.2504040897. Test logits use float32 without autocast; the transformer float32 validation deviations were less than 0.000007. Stored BatchNorm statistics were preserved.

- [Full evaluation JSON](experiments/pbmc-final/snapshots/evaluation-2026-11-29/pbmc/fold1/evaluation.json) and [long-form scores TSV](experiments/pbmc-final/snapshots/evaluation-2026-11-29/pbmc/fold1/scores.tsv) retain unrounded values, counts, ceilings, roles, and coverage.
- The same directory contains prediction metadata and validation replay audits. Three local ignored `preds/*.npz` files each contain a verified **56 × 92,261** float32 logit array with exact ordered IDs. Frozen checkpoints and original data remain local and ignored by Git.
- [Recovery provenance](recovery.json), [runtime versions](local_runtime.json), and the [run manifest](../phase7/pbmc-final/run_manifest.json) preserve input and software identity.
- [Verification record](verification.json): all 46 new evaluator tests passed; completed broader checks totaled 227 passed and 13 skipped. An existing CPU float16 training test was interrupted after a long runtime. Tests requiring the full preprocessing/GPU environment, legacy figure-generation environment, scvi, or raw hg38 were excluded; this is not a full-suite pass claim. Historical results and scientific definitions remain unchanged.
- The original evaluation used three completed T4 jobs and approximately 528 total function seconds; those apps were stopped and the temporary volume deleted. The observed workspace metered increase was **$0.140990**, with a conservative **$0.50** allowance retained pending final billing. The shared [Modal ledger](../phase7/modal_usage.json) now also includes replication pilots and training reservations; its cumulative $30 ceiling does not reset with monthly credits. The [prospective replication budget](../phase7/pbmc-replication/budget.json) reserves **$28.273996** including prior usage, pilots, all 24 training jobs, $5 inference and $3 contingency. Reservations are upper bounds, not observed spend.

The JSON and TSV were regenerated from saved predictions and were **byte-identical**. Use the repository README's `--from-predictions` command to reproduce them from saved logits and the original data. Checkout the implementation commit containing this snapshot: source fingerprints deliberately reject a changed scientific implementation.
