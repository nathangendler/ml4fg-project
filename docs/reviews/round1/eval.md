Lens: evaluation validity and leakage. Read PLAN.md, instructor feedback, proposal, HANDOFF.md, XChrom reference files, data_facts.py/facts.json.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| E1 | major | 2.2, grid | On test chromosomes, the per-region mean baselines read training cells' ATAC at the test regions, labels no sequence model sees. | INFERRED from 2.2 | Label mean baselines on test chromosomes as an oracle reference, not a competitor; compare as competitors only on train-chromosome cells. | plan edit |
| E2 | major | 7B, 2.3 | The depth term is derived from ATAC, the target modality; section 2 excludes chromVAR for this reason. | MEASURED: XChrom_model adds Dense(1) on sequencing_depth input, filled from adata.obs['b_zscore'] in Generator __init__ in model_utils.py. INFERRED: b_zscore is z-scored ATAC library size as in scBasset. | Keep depth only for the parity check. In the grid, use an RNA-derived depth, or fix depth to the training mean at test time. | owner decision (B) |
| E3 | major | 2.1, 7A | Pooling unspecified. Pooled AUROC/auPR over (unit, region) pairs is driven by which regions are open at all; does not test TF conditioning. Binarizing at fraction > 0 makes nearly every common peak positive. | INFERRED. MEASURED: XChrom reports overall, per-cell and per-peak metrics (TUTORIALS-text.md). | Headline a per-region metric across units (Pearson on fractions, averaged), pooled alongside. Drop "> 0". | owner decision (A) |
| E4 | major | 1.6, grid | Every held-out-lineage metacell is one cell type; within-region scores on that set measure only within-type noise. | INFERRED | Score held-out lineage pooled with seen-type test metacells; add a contrast metric. | plan edit |
| E5 | major | 2.1 | Variable regions from training cells only omit regions specific to the held-out lineage. | INFERRED | Per fold, also define a lineage-specific set from test labels as an evaluation subset identical for every model. Report both. | plan edit |
| E6 | major | 2, Baselines | No baseline answers "is this just RNA lookup?"; near-twin types stay in training (e.g. CD16 monocytes when CD14 held out). | INFERRED. Immune_All_High has one "Monocytes" class. | Add a baseline predicting from RNA-nearest training metacells' accessibility. State label level of each held-out lineage; hold out whole coarse class or report nearest-type similarity. | owner decision |
| E7 | minor | 3.4, 7.1 | Not stated that tuning and the headline-unit choice use validation data only; "held-out cells" in 3.4 ambiguous. | INFERRED | State test grid and held-out lineages never used for any choice. | plan edit |
| E8 | minor | 7.2 | XChrom and scBasset get one seed; k-means seed fixed; no confidence intervals. | INFERRED | Paired bootstrap intervals over regions per comparison; vary metacell seed in at least one run. | plan edit |
| E9 | minor | 1.2, 1.4 | Peak calls, the 1% open filter and TF detection use every cell, held-out lineages included. | MEASURED: data_facts.py computes open_frac and expr_frac over all QC cells | Disclose in report, or recompute filters per fold. | plan edit |
| E10 | nit | 1.5 | 10x peaks BED likely has no summit column. | INFERRED | Say "midpoint". | plan edit |

E1: if the mean beats the model on test chromosomes it does not mean the model failed; if the model beats it, strong evidence only when the mean is labelled an oracle.
E2: a held-out B-cell metacell's ATAC depth tells the model roughly what fraction of peaks are open, from the measurement being predicted. RNA-only use case has no such input.
E3: a region's mean alone reaches high pooled AUROC; pooled AUROC cannot show whether TF input changes predictions across cells.
E4/E5: with B held out, scoring only B metacells has no contrast; training-cell variable set misses B-specific peaks. Contrast metric: correlation between predicted and observed (B mean minus seen-type mean) per region.
E6: if CD16 monocytes are in training, CD14 predictions can come from interpolation; an RNA nearest-neighbor lookup generalizes the same way. Cross-attention must beat that lookup.

VERDICT: NOT YET
