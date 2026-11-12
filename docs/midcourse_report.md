# TF-conditioned single-cell chromatin accessibility: midcourse report

Team: [owner to fill in]

Owner's draft. Sources in brackets; validation numbers only; INFERRED marks interpretation.

## 1. Introduction

We predict whether a DNA region is open in a group of cells from the region's 1,344 bp sequence and the group's transcription factor (TF) expression. Sequence models of accessibility include scBasset [citation: scBasset, owner to complete], ChromDragoNN [citation: ChromDragoNN, owner to complete], scooby [citation: scooby, owner to complete], Corgi [citation: Corgi, owner to complete] and XChrom [citation: XChrom, owner to complete]. scBasset learns one embedding per training cell, so it cannot score an unseen cell. XChrom takes the cell's RNA profile as input and joins it with the sequence features late. Corgi conditions its transformer blocks on expression with a learned scale and shift (adaLN). [Owner: add one line each on ChromDragoNN and scooby.]

We ask whether TF expression helps more when it shapes how the sequence is read: our DNA tokens attend to expressed-TF tokens, with expression as an attention-logit bias as in TranscriptFormer [citation: TranscriptFormer, owner to complete]. Chromnitron [citation: Chromnitron, owner to complete] uses a related sequence-plus-TF design for another task.

## 2. Data and exploration

**PBMC.** We use the 10x Genomics PBMC 10k multiome dataset [citation: 10x Genomics PBMC 10k multiome, owner to complete] and the UCSC hg38 genome [citation: UCSC hg38, owner to complete]. Of 11,898 barcodes, 11,395 pass QC; Scrublet [citation: Scrublet, owner to complete] removes 863 doublets and a mixed-lineage cluster rule 35 more, leaving 10,497 cells [results/phase1/qc.json]. CellTypist [citation: CellTypist, owner to complete] gives 19 fine labels in 8 coarse classes [results/phase1/labels.json]. The held-out lineages are B cells (755 cells), Monocytes (3,257) and ILC (NK cells, 392) [results/phase1/labels.json].

**Regions and TFs.** Of 143,887 peaks, 95,896 are autosomal and open in at least 1% of retained cells [results/phase1/qc.json]. Regions, centred on the peaks, are split by chromosome [PLAN step 1.5, section 2]: 84,473 training, 3,635 validation (chr16) and 7,788 test (chr8, chr9) [results/phase1/folds.json]. Of 1,639 TFs in the human TF census [citation: human TF census ("Lambert"), owner to complete], 785 have a JASPAR 2026 CORE human motif [citation: JASPAR 2026, owner to complete] and 406 of those are detected in at least 1% of cells [results/phase1/tfs.json]. In fold 1 (B cells held out), 5 TFs, PAX5 and EBF1 among them, are in under 1% of training cells and count as untrained [results/phase1/untrained_tfs.tsv].

**Cell splits and metacells.** In each fold the held-out lineage is all test, and every other fine type is split 10% validation, 10% test, 80% training [DECISIONS, step 1.6]. Fold 1 has 7,774 training, 972 validation and 1,727 test cells (755 held-out B cells); 24 more cells with their own B-cell CellTypist call are excluded, so no B cell trains [results/phase1/folds.json]. Every model trains on metacells: disjoint groups of about 30 cells of one type and one split, from k-means on RNA PCA [PLAN section 2]. Types with under 15 cells in a split form no metacell [PLAN step 1.7], so six fine types have no validation metacell in fold 1 [results/phase1/folds.json]. Fold 1 has 260 training, 31 validation and 56 test metacells (25 held-out B cells) [results/phase1/folds.json]. The target is the fraction of member cells with the region open. [Owner: pick figures from `figures/phase1/`.]

**Bone marrow** (GSE194122) [citation: bone marrow multiome dataset paper, owner to complete] is the second dataset, not yet in `results/`. [Owner: run phase 5 or defer it.]

## 3. Methods so far

**Models.**

- *Main model.* The scBasset conv stem and first four tower blocks (scvi-tools) give 28 tokens at a 48 bp stride, run once per region, with no TF input. Then 4 transformer layers (width 128, 4 heads) of RoPE self-attention, DNA-to-TF cross-attention and feed-forward. Keys are learned embeddings of the expressed TFs plus a null key; expression is a `log1p(CP10k)` bias on that TF's attention logit [PLAN section 2].
- *adaLN.* The same stem and trunk without cross-attention; an MLP maps TF expression to a scale and shift for each LayerNorm [PLAN section 2].
- *Regularized variants.* `main_reg` and `adaln_reg` are main and adaLN with XChrom's own regularization: reverse complement (p = 0.5) and a ±3 bp shift of each training batch, and dropout 0.2 on each transformer block's attention and feed-forward outputs, but not XChrom's cell-input noise [DECISIONS, 2026-11-10 and 2026-11-11].
- *XChrom.* A PyTorch port of XChrom's own model: a conv stem, six tower blocks and a dense layer give a 32-dim region embedding, dotted with a cell embedding from an MLP on RNA PCs [src/ml4fg/xchrom.py]. It matches the original's logits within 1.5e-5 [results/phase2/xchrom_parity.json], without its ATAC depth input [DEVIATIONS]. *XChrom with TF input* takes the 406-TF expression vector as input.

**Training.** A pass over fold 1's 260 training metacells x 84,473 training regions ends with BCE on validation metacells x chr16; the best checkpoint is kept, and a run stops after 10 passes without a new best [PLAN step 4.3]. Every model has seed 0; XChrom also has seed 1, which changes starting weights, batch order and augmentation and dropout draws but not the data [DECISIONS]. The transformers use AdamW, 1,000 warmup steps to lr 1e-3, and halve the lr after 3 evaluations without a new best [DECISIONS]; main and adaLN have no augmentation or dropout [src/ml4fg/train.py]. The regularized runs match main and adaLN in data, seed, selection and patience, with a 12-hour budget and no tripwire, the main model's rule to stop and ask if none of its first 3 chr16 BCEs beats the per-region-mean oracle [PLAN step 4.3, DECISIONS].

**Baselines.** Per-region mean over training metacells, per-region mean within cell type, and RNA nearest neighbours (k = 20) [results/phase2/baselines_fold1.json]. On chr16 the mean baselines are *oracles*: they average the true chr16 values of training metacells, which no sequence model sees. scBasset was cut from the midcourse baselines [DECISIONS].

**Metrics.** Headline metrics are per region, across metacells: Pearson of predicted and observed fraction open, and AUROC/auPR against member cells' 0/1 labels; pooled AUROC and BCE are secondary [PLAN section 2]. The final evaluation crosses held-out chromosomes with held-out lineages; its pre-registered endpoint compares the main model with XChrom given TF input and with adaLN, and needs a bootstrap win in 2 of 3 PBMC folds [PLAN section 2, DECISIONS].

## 4. Changes from the proposal

**From the instructor feedback.** The stem runs once per region. Expression is the TranscriptFormer attention bias, and only expressed TFs are keys. DNA tokens use RoPE; TF tokens have no positional encoding. adaLN is the cheaper conditioning control. chromVAR (computed from ATAC, the target) gets a discussion note only. Attention-to-motif analysis (SPI1, CEBPA, PAX5, TBX21) is planned. The "shorter sentences" saving is mainly for single cells: a metacell expressed a median of 300 of 409 TFs, a single cell 61 (409-TF list, before doublet removal) [bench/facts.json, listed in DECISIONS].

**Other changes.** 28 DNA tokens [Owner: state the proposal's setting]. Metacells are the training unit; single cells are a stretch goal. Held-out "entire cell types" became whole coarse classes. Pearson joined AUROC/auPR as a headline metric. A new RNA nearest-neighbour baseline.

**Disclosure.** The 1% peak and TF filters used all retained cells, held-out cells included; INFERRED, this affects which regions and TFs are kept, not the targets.

## 5. Preliminary results (fold 1, B cells held out)

**Validation metacells x chr16** (held-out chromosome, 31 metacells x 3,635 regions; the two means are oracles) [results/phase4/midcourse_table.tsv]:

| Model | BCE | Pooled AUROC | Pearson mean | Pearson median | AUROC mean | auPR mean |
|---|---|---|---|---|---|---|
| Per-region mean | 0.2355 | 0.8498 | 0.0000 | 0.0000 | 0.5000 | 0.0981 |
| Within-type mean | 0.2226 | 0.8800 | 0.5054 | 0.5420 | 0.6713 | 0.1422 |
| Main (cross-attention) | 0.2593 | 0.7998 | 0.2675 | 0.2955 | 0.5976 | 0.1278 |
| adaLN | 0.2598 | 0.8013 | 0.2816 | 0.3256 | 0.5982 | 0.1294 |
| `main_reg` | 0.2504 | 0.8253 | 0.3557 | 0.3832 | 0.6272 | 0.1368 |
| `adaln_reg` | 0.2523 | 0.8230 | 0.3639 | 0.4054 | 0.6297 | 0.1376 |
| XChrom, seed 0 | 0.2503 | 0.8236 | 0.3402 | 0.3740 | 0.6171 | 0.1330 |
| XChrom, seed 1 | 0.2511 | 0.8222 | 0.3376 | 0.3629 | 0.6217 | 0.1345 |
| XChrom with TF input | 0.2504 | 0.8232 | 0.3169 | 0.3590 | 0.6109 | 0.1255 |
| Noise ceiling | 0.2026 | 0.9054 | 0.5386 | 0.6172 | 0.8138 | 0.1959 |

**Validation metacells x training-chromosome regions** (new cells, seen regions; 84,402 regions scored, 71 constant regions excluded) [results/phase4/midcourse_table.tsv]:

| Model | BCE | Pooled AUROC | Pearson mean | Pearson median | AUROC mean | auPR mean |
|---|---|---|---|---|---|---|
| Per-region mean | 0.2117 | 0.8437 | 0.0000 | 0.0000 | 0.5000 | 0.0826 |
| Within-type mean | 0.1977 | 0.8825 | 0.5249 | 0.5676 | 0.6874 | 0.1268 |
| RNA nearest neighbours | 0.1973 | 0.8830 | 0.5297 | 0.5696 | 0.6950 | 0.1339 |
| Main (cross-attention) | 0.2218 | 0.8200 | 0.3045 | 0.3526 | 0.6165 | 0.1149 |
| adaLN | 0.2213 | 0.8224 | 0.3178 | 0.3768 | 0.6164 | 0.1162 |
| `main_reg` | 0.2061 | 0.8613 | 0.4178 | 0.4649 | 0.6552 | 0.1253 |
| `adaln_reg` | 0.2078 | 0.8573 | 0.4125 | 0.4641 | 0.6526 | 0.1254 |
| XChrom, seed 0 | 0.2128 | 0.8457 | 0.3804 | 0.4253 | 0.6389 | 0.1198 |
| XChrom, seed 1 | 0.2082 | 0.8560 | 0.3874 | 0.4232 | 0.6471 | 0.1221 |
| XChrom with TF input | 0.2115 | 0.8493 | 0.3576 | 0.4155 | 0.6315 | 0.1123 |
| Noise ceiling | 0.1787 | 0.9101 | 0.5521 | 0.6331 | 0.8279 | 0.1794 |

By construction the per-region mean has per-region Pearson 0 and AUROC 0.5. The noise ceiling is split-half for Pearson and the observed-fraction oracle otherwise.

**`main_reg`'s leads** over the better XChrom seed (X) and over `adaln_reg` (A), and the XChrom seed gap (unrounded; positive favours `main_reg`) [results/phase4/midcourse_table.tsv]:

| Metric | chr16 X | chr16 A | chr16 gap | Train-chr. X | Train-chr. A | Train-chr. gap |
|---|---|---|---|---|---|---|
| BCE | -0.0001 | 0.0020 | 0.0008 | 0.0021 | 0.0017 | 0.0046 |
| Pooled AUROC | 0.0016 | 0.0023 | 0.0015 | 0.0053 | 0.0040 | 0.0103 |
| Pearson mean | 0.0156 | -0.0081 | 0.0026 | 0.0304 | 0.0053 | 0.0071 |
| Pearson median | 0.0092 | -0.0222 | 0.0112 | 0.0395 | 0.0008 | 0.0022 |
| AUROC mean | 0.0055 | -0.0025 | 0.0046 | 0.0082 | 0.0026 | 0.0082 |
| auPR mean | 0.0023 | -0.0007 | 0.0015 | 0.0032 | -0.0002 | 0.0023 |

1. **On chr16, `main_reg` ties XChrom on BCE** and leads on pooled AUROC and every per-region metric, but only its Pearson-mean lead is clearly larger than the one XChrom seed gap; the others are under 1.6 gaps. On the training chromosomes its leads are larger, but the BCE and pooled AUROC leads are about half the seed gap; only the Pearson leads are large [results/phase4/midcourse_table.tsv]. INFERRED: one seed gap is one draw, not a noise band; one `main_reg` seed cannot show the lead holds across seeds or folds.
2. **Once both trunks are regularized, cross-attention shows no clear advantage over adaLN.** On chr16, `adaln_reg` leads on all four headline metrics (Pearson mean and median, AUROC and auPR means) by 0.0007 to 0.0222; `main_reg` leads on BCE, pooled AUROC and pooled auPR (tsv only) by 0.0020, 0.0023 and 0.0059. On training chromosomes `main_reg` leads on all but auPR mean, by at most 0.0053 [results/phase4/midcourse_table.tsv]. The BCE lead rests on a one-pass dip (finding 3): 0.0009 against `main_reg`'s next best, 0.2514 [results/phase4/fold1/fold1_main_reg.json]. `main_reg` stopped on budget at pass 22, `adaln_reg` on patience at pass 20: best of 22 and of 20 [results/phase4/midcourse_table.tsv]. INFERRED: one seed each cannot separate them; neither the gain over unregularized runs nor the Pearson-mean lead over XChrom needs cross-attention.
3. **Selection.** Each chr16 row is the model's best of N evaluations on that cell: 22 for `main_reg`, 20 for `adaln_reg`, 34 and 50 for XChrom seeds 0 and 1 [results/phase4/midcourse_table.tsv]. `main_reg`'s 0.2504 rests on one pass (passes 13 and 15 gave 0.2525 and 0.2520; next best 0.2514) [results/phase4/fold1/fold1_main_reg.json]; XChrom seed 0's next best is 0.2507 [results/phase4/fold1/fold1_xchrom.json]. INFERRED: chr16 rows are optimistic, more so with more evaluations; training-chromosome rows reuse it unselected.
4. **Stopping.** `main_reg`'s patience stop would have needed pass 24 [docs/BUDGET.md]; both XChrom seeds stopped by patience [results/phase4/midcourse_table.tsv]. The unregularized main model's tripwire tripped at 0.2696, 0.2650 and 0.2593, against the per-region-mean oracle's 0.2355 [results/phase4/fold1/tripwire_stop/fold1_main.json]. Resumed without it to a 6.5-hour budget by owner decision [DECISIONS, 2026-11-10], it stopped on that budget, not patience, after 12 evaluations, best at evaluation 3 [results/phase4/fold1/fold1_main.json]. `main_reg`'s first three, 0.2685, 0.2630 and 0.2539, would also have tripped it [results/phase4/fold1/fold1_main_reg.json].
5. **No model beats the oracles on chr16.** Every model is worse than both mean oracles on BCE and pooled AUROC, and than the within-type oracle on every per-region metric [results/phase4/midcourse_table.tsv]. On the training chromosomes, where the mean baselines are competitors, RNA nearest neighbours beats every model on every metric; main and adaLN lose to the per-region mean on BCE, pooled AUROC and pooled auPR (in the tsv, not tabled), and only `main_reg`, `adaln_reg` and XChrom seed 1 beat it on all three of these [results/phase4/midcourse_table.tsv].
6. **Regularization moved the best pass from 3 to 14, and to 10 for `adaln_reg`** [results/phase4/midcourse_table.tsv]. Unregularized, main's chr16 BCE rose from 0.2593 at pass 3 to 0.2651 at pass 12 while its training BCE fell from 0.2298 to 0.1987, and its lr halvings, first used at passes 7 and 10, gave no new best [results/phase4/fold1/fold1_main.json]; adaLN also peaked at pass 3 [results/phase4/midcourse_table.tsv]. `main_reg`'s went from 0.2539 at pass 3 to 0.2504 at pass 14, its first at the halved lr, 0.0005 [results/phase4/fold1/fold1_main_reg.json]. `adaln_reg`'s was 0.2523 to 0.2548 from passes 5 to 11; its best, pass 10, was also at 0.0005 (from pass 9) [results/phase4/fold1/fold1_adaln_reg.json]. INFERRED: the halving may explain part of both.
7. **Unregularized, both transformers lose to plain XChrom** on every metric in both tables; on chr16, XChrom with TF input beats seed 0 on no metric but pooled auPR [results/phase4/midcourse_table.tsv].


## 6. Failures and what we learned

**Earlier gates.** On 512 regions for 600 epochs, both XChrom versions passed on those regions at the last epoch but failed at their best-chr16 checkpoints [results/phase2/xchrom_fold1_val.json]. The main model trained on chr21 alone beat the per-region mean on chr21 validation cells (BCE 0.1884 against 0.1998) while its chr16 BCE rose at every evaluation, from 0.277 to 0.299 [results/phase3/small_run_fold1.json]. It failed its gate at the best-chr16 checkpoint; by owner decision the gate was judged on the last step [results/phase3/small_run_fold1.json, DECISIONS].

**Spot VM.** `main_reg`'s 15 VM sessions ended in a manual stop at the first launch, 11 spot preemptions (9 within 30 minutes of a start, about $0.45, INFERRED), two 4-hour run limits and the final power-off; expired gcloud logins kept it down from 11:31 to 19:01 UTC on 2026-11-11 and `adaln_reg` from 12:38 to 18:28 UTC on 2026-11-12 [docs/BUDGET.md, DECISIONS].

## 7. Next steps (options for the owner)

- **More seeds of `main_reg` and `adaln_reg`**, to measure their seed spread and separate the two; the endpoint averages seeds [DECISIONS].
- **Phase 7:** three PBMC folds at several seeds, then bone marrow, with the regularized or the unregularized transformers; restore scBasset or drop it.
- **Budget.** Spend is $12.29 at the end of `adaln_reg` (INFERRED, docs/BUDGET.md), against the $20 midcourse cap and the $200 total [DECISIONS]. The step 4.1 projection is $63.42 to $111.10, or $134.56 to $281.14 with bone marrow trained to convergence, its top end above the $200 [docs/BUDGET.md]. Above $80 the plan asks the owner.

## References

All to be completed by the owner: XChrom (code at commit 78cd2a9, weights from Zenodo record 16959682); scBasset (`scvi.external.SCBASSET`, scvi-tools); ChromDragoNN; scooby; Corgi; TranscriptFormer; Chromnitron; the human TF census ("Lambert", v1.01); JASPAR 2026 (CORE, human); the GSE194122 paper; 10x Genomics PBMC 10k multiome; UCSC hg38; CellTypist (Pan Immune v2); Scrublet 0.2.3.
