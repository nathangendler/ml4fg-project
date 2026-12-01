# Controlled TF interpretation: pbmc-controlled-2026-11-30

Grid: **test**; folds [1, 2, 3], seed 0, 256 deterministically selected regions. The specification was frozen before examining intervention effects. There are 32 matched random controls and 1000 paired bootstrap replicates.

The tables retain singleton and trained-member group interventions, all declared cell types, null/negative effects, and unavailable cases. Figures display focal groups and the singleton negative control. Intervals resample whole metacells and whole region occurrences, repeating GC matching; they do not treat tokens as independent observations.

| Analysis | Estimates | Unavailable | Total |
|---|---:|---:|---:|
| attention | 316 | 26 | 342 |
| knockout | 316 | 26 | 342 |

See [the frozen specification](analysis_spec.json), [eligibility](eligibility.tsv), [knockout effects](knockout.tsv), [attention associations](attention.tsv), and [machine-readable summary](summary.json).

- Descriptive sensitivity of fitted models; no causal regulation or physical-binding inference.
- One fitted training seed; intervals condition on this model and the selected PBMC dataset.
- Identifier-selected region subset and metacells do not establish external-dataset or donor generalization.
- Random controls match expressed key count, not expression mass or every TF property.
- DNA self-attention precedes cross-attention; nominal stem footprints are positional associations.
- Untrained focal TFs and their anchored groups are unavailable; missing estimates are not zero effects.
- Exploratory intervals are not corrected for the many TF/cell-type contrasts.
