# TF-conditioned single-cell chromatin accessibility: midcourse report

Team: [owner to fill in]

Draft for the owner to rewrite. Sources follow numbers in square brackets. All numbers are validation numbers. INFERRED marks an interpretation.

## 1. Introduction

We predict whether a DNA region is open in a group of cells from the region's 1,344 bp sequence and the group's transcription factor (TF) expression. Sequence models of accessibility include scBasset [citation: scBasset, owner to complete], ChromDragoNN [citation: ChromDragoNN, owner to complete], scooby [citation: scooby, owner to complete], Corgi [citation: Corgi, owner to complete] and XChrom [citation: XChrom, owner to complete]. scBasset learns one embedding per training cell, so it cannot score a cell it never saw. XChrom instead takes the cell's RNA profile as input and joins it with the sequence features late. Corgi conditions its transformer blocks on expression with a learned scale and shift (adaLN). [Owner: add one line each on ChromDragoNN and scooby.]

We ask whether TF expression helps more when it shapes how the sequence is read. In our main model every DNA token attends to tokens for the expressed TFs (cross-attention), with expression entering as a bias on the attention logit, as in TranscriptFormer [citation: TranscriptFormer, owner to complete]. Chromnitron [citation: Chromnitron, owner to complete] uses a related sequence-plus-TF architecture for a different task. We compare against XChrom, XChrom given TF input, an adaLN control (the Corgi-style cheaper fusion), RNA nearest neighbours and mean baselines.

## 2. Data and exploration

**PBMC.** We use the 10x Genomics PBMC 10k multiome dataset [citation: 10x Genomics PBMC 10k multiome, owner to complete] and the UCSC hg38 genome [citation: UCSC hg38, owner to complete]. The QC rule keeps cells with at least 200 genes, under 20% mitochondrial reads and at least 1,000 ATAC counts (PLAN section 3, `bench/facts.json`). Of 11,898 barcodes, 11,395 pass QC. Scrublet [citation: Scrublet, owner to complete] removes 863 doublets, and a rule that drops Leiden clusters carrying markers of two lineages removes 35 more, leaving 10,497 cells [results/phase1/qc.json].

CellTypist [citation: CellTypist, owner to complete] with majority voting gives 19 fine labels in 8 coarse classes, and each canonical marker (MS4A1, CD3E, CD8A, NKG7, CD14, FCGR3A, LILRA4) peaks in its expected label [results/phase1/labels.json]. The three held-out lineages are B cells (755 cells), Monocytes (3,257) and ILC (NK cells, 392) [results/phase1/labels.json].

**Regions.** Of 143,887 peaks, 95,896 are autosomal and open in at least 1% of retained cells [results/phase1/qc.json]. Each region is a 1,344 bp window centred on the peak. The split is by chromosome: 84,473 training regions, 3,635 validation regions (chr16) and 7,788 test regions (chr8, chr9) [results/phase1/folds.json].

**TFs.** Of 1,639 TFs in the human TF census [citation: human TF census, the list PLAN calls "Lambert", owner to complete], 785 have a JASPAR 2026 CORE human motif [citation: JASPAR 2026, owner to complete], and 406 of those are detected in at least 1% of retained cells [results/phase1/tfs.json]. The lineage TFs SPI1, CEBPA, PAX5 and TBX21 are all kept, detected in 27.5%, 8.0%, 7.1% and 5.2% of cells [results/phase1/tfs.json]. In fold 1 (B cells held out), 5 TFs, PAX5 and EBF1 among them, are detected in under 1% of training cells and count as untrained [results/phase1/untrained_tfs.tsv].

**Cell splits and metacells.** In each fold, the held-out lineage is all test; every other fine type is split 10% validation, 10% test and the rest training. Fold 1 has 7,774 training, 972 validation and 1,727 test cells, the test cells including the 755 held-out B cells [results/phase1/folds.json]. Every model trains on metacells: disjoint groups of about 30 cells of one type and one split, from k-means on RNA PCA. Types with under 15 cells in a split form no metacell, so fold 1 has no validation metacells of CD16- NK cells, CD8a/a, HSC/MPP, MAIT cells, plasma cells or pDC [results/phase1/folds.json]. Fold 1 has 260 training, 31 validation and 56 test metacells, 25 of the test metacells held-out B cells, with median size 30 [results/phase1/folds.json]. The target is the fraction of member cells in which the region is open.

`make figures` regenerates the exploration figures in `figures/phase1/`. [Owner: pick one or two.]

**Bone marrow** (GSE194122) [citation: bone marrow multiome dataset paper, owner to complete] is the second dataset for the final report. `results/` has no bone marrow output. [Owner: the plan had bone marrow preprocessing and exploration in the midcourse; it was scoped out of this run; decide whether to run phase 5 first or state it is deferred.]

## 3. Methods so far

**Models.**
- *Main model.* The scBasset convolutional stem with its first four tower blocks (scvi-tools implementation) turns a sequence into 28 tokens at a 48 bp stride, each seeing about 244 bp. It runs once per region and never sees TF input. Then 4 transformer layers (width 128, 4 heads), each with DNA self-attention using RoPE, DNA-to-TF cross-attention and a feed-forward block. Keys are learned embeddings of the expressed TFs plus a null key; expression enters only as a `log1p(CP10k)` bias on that TF's attention logit.
- *adaLN.* The same stem and trunk without cross-attention; an MLP maps TF expression to a scale and shift for each LayerNorm.
- *XChrom.* Our PyTorch port of XChrom's own architecture: a conv stem and six tower blocks (Keras channel counts), a 1x1 convolution to 256 channels, and a dense layer to a 32-dim region embedding. An MLP maps the cell input to a 32-dim cell embedding, and the logit is their dot product, so the cell enters only at the end. The cell input is the metacell's RNA PCs. On the published weights the port matches the original TensorFlow model to a maximum logit difference of 1.5e-5 [results/phase2/xchrom_parity.json]. Unlike the original, it has no ATAC depth input, and its checkpoint is picked on chr16 BCE (`docs/DEVIATIONS.md`).
- *XChrom with TF input.* The same port with the 406-TF expression vector as the cell input.

On synthetic data with a planted TF-dependent motif, both transformer models reached within 1% of the label-entropy floor, and knocking out the planted TF removed its effect [results/trackM/overfit.json].

**Training regimes** (`docs/DECISIONS.md`). XChrom follows the original: reverse-complement and ±3 bp shift augmentation, dropout 0.2 on the region embedding, Gaussian noise on the cell input, and Adam at lr 0.01 with exponential decay. The transformers use no augmentation and no dropout; AdamW with weight decay 0.01, 1,000 warmup steps to a peak lr of 1e-3, and the lr halved after 3 evaluations without a new best.

**Baselines.** Per-region mean over training metacells, per-region mean within cell type, and RNA nearest neighbours (k = 20, chosen on validation) [results/phase2/baselines_fold1.json]. On chr16 the two mean baselines are *oracles*: they average the true chr16 values of training metacells, which no sequence model sees. On training chromosomes they are fair competitors. scBasset was cut from the midcourse baselines to save time and budget.

**Training.** Fold 1, one seed, 260 training metacells x 84,473 training regions. One pass trains on 21,962,752 pairs, with the last partial batch dropped, and is followed by one evaluation [results/phase4/fold1/fold1_main.json]. After each pass we compute BCE on validation metacells x chr16, keep the best checkpoint, and stop after 10 passes without a new best. Runs used one spot T4 GPU.

**Metrics.** The headline metrics are per region, across metacells: Pearson correlation of predicted and observed fraction open, and AUROC/auPR against member cells' 0/1 labels. Pooled AUROC/auPR and BCE are reported beside them, never as the headline. The Pearson noise ceiling comes from split halves of each metacell's cells; the AUROC, auPR and BCE ceilings come from an oracle that predicts each metacell's own observed fraction.

**Planned evaluation.** The final grid crosses regions (training and test chromosomes) with cells (new cells of seen types and the held-out lineage). The primary endpoint, recorded in `docs/DECISIONS.md` before any test scoring, is the Pearson correlation of predicted and observed (held-out lineage minus seen types) on lineage-differential test-chromosome regions; it has two pre-registered comparisons, main model against XChrom with TF input and main model against adaLN, and a claim needs a bootstrap win in at least 2 of the 3 PBMC folds (PLAN section 2).

## 4. Changes from the proposal

**From the instructor feedback.** The stem runs once per region, so only the transformer runs per (metacell, region) pair. Expression is the TranscriptFormer attention bias, and only expressed TFs are keys. DNA tokens use RoPE; TF tokens have no positional encoding. adaLN is the cheaper conditioning control, the form Corgi uses. chromVAR is computed from ATAC, the target, so it gets a discussion note only. Attention-to-motif analysis for SPI1, CEBPA, PAX5 and TBX21, per cell type, is planned for the final report. The "shorter sentences" saving applies mainly to single cells. In an earlier-stage measurement (before doublet removal, with a 409-TF list), a metacell had a median of 300 expressed TFs out of 409, against 61 for a single cell [bench/facts.json; the one number here not traced into `results/`, recorded in `docs/DEVIATIONS.md`].

**Other changes.** 28 DNA tokens at a 48 bp stride [Owner: state the proposal's token setting]. Metacells are the training unit for every model; single-cell results come from scoring against member cells, and single-cell training is a stretch goal. Held-out "entire cell types" became whole coarse classes (B cells, Monocytes, ILC), so no fine type of a held-out class trains. Pearson on the fraction open joined AUROC/auPR as a headline metric. An RNA nearest-neighbour baseline was added. [Owner: the proposal may have said $200 of cloud credit; the plan uses $100.]

**Disclosure.** The 1% peak and TF filters were computed on all retained cells, including validation, test and held-out cells. INFERRED: this affects which regions and TFs are kept, not the training targets.

## 5. Preliminary results (fold 1, B cells held out)

**Validation metacells x chr16** (held-out chromosome, 31 metacells x 3,635 regions) [results/phase4/midcourse_table.tsv]:

| Model | BCE | Pooled AUROC | Pearson mean | Pearson median | AUROC mean | auPR mean |
|---|---|---|---|---|---|---|
| Per-region mean (oracle) | 0.2355 | 0.8498 | 0.0000 | 0.0000 | 0.5000 | 0.0981 |
| Within-type mean (oracle) | 0.2226 | 0.8800 | 0.5054 | 0.5420 | 0.6713 | 0.1422 |
| Main (cross-attention) | 0.2593 | 0.7998 | 0.2675 | 0.2955 | 0.5976 | 0.1278 |
| adaLN | 0.2598 | 0.8013 | 0.2816 | 0.3256 | 0.5982 | 0.1294 |
| XChrom | 0.2503 | 0.8236 | 0.3402 | 0.3740 | 0.6171 | 0.1330 |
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
| XChrom | 0.2128 | 0.8457 | 0.3804 | 0.4253 | 0.6389 | 0.1198 |
| XChrom with TF input | 0.2115 | 0.8493 | 0.3576 | 0.4155 | 0.6315 | 0.1123 |
| Noise ceiling | 0.1787 | 0.9101 | 0.5521 | 0.6331 | 0.8279 | 0.1794 |

The per-region mean predicts the same value for every metacell, so its per-region Pearson is 0 and its per-region AUROC 0.5 by construction. The full table, with pooled auPR, is `results/phase4/midcourse_table.md` (`scripts/midcourse_table.py`).

1. **On the held-out chromosome, no model beats either mean oracle.** Every model has higher BCE and lower pooled AUROC than both oracles on chr16, and lower per-region Pearson, AUROC and auPR than the within-type oracle [results/phase4/midcourse_table.tsv]. Each model's chr16 score is its best over all its evaluations on that same set, which INFERRED flatters the models. The oracles use chr16's true region means, which no sequence model can see.
2. **XChrom beats both transformer variants (one fold, one seed)**, on every metric in both tables [results/phase4/midcourse_table.tsv].
3. **Adding TF input to XChrom does not help.** On chr16 the two versions tie on BCE (0.2504 against 0.2503) and the TF version is lower on per-region Pearson (0.3169 against 0.3402) and auPR [results/phase4/midcourse_table.tsv]. INFERRED: with one seed per model, differences this small are not resolved; the same holds for main against adaLN.
4. **The transformers peak at pass 3 while training loss keeps falling.** The main model's chr16 BCE rises from 0.2593 at pass 3 to 0.2651 at pass 12, while its training BCE falls from 0.2298 to 0.1987 [results/phase4/fold1/fold1_main.json]. adaLN does the same: chr16 BCE 0.2598 to 0.2647, training BCE 0.2294 to 0.1979 by pass 13 [results/phase4/fold1/fold1_adaln.json]. XChrom's best comes later, at epoch 24 (30 with TF input) [results/phase4/fold1/fold1_xchrom.json, fold1_xchrom_tf.json].
5. **New cells on seen regions.** Both transformers lose to the per-region mean on BCE, pooled AUROC and pooled auPR [results/phase4/midcourse_table.tsv]. Both XChrom versions beat it on pooled AUROC (0.8457 and 0.8493 against 0.8437); only XChrom with TF input beats it on BCE (0.2115 against 0.2117); neither beats it on pooled auPR [results/phase4/midcourse_table.tsv]. One seed does not resolve a BCE gap of 0.0002. No model nears the within-type mean or nearest neighbours.

**Tripwire.** Before the GPU runs we set a cheap stop for the main model: stop and ask if none of its first 3 chr16 BCE values falls below the per-region-mean oracle's 0.2355. It tripped, at 0.2696, 0.2650 and 0.2593, after 1.53 hours of training [results/phase4/fold1/tripwire_stop/fold1_main.json]. Because chr16 BCE was still falling, we chose to resume the main model without the tripwire. It ran to the 6.5-hour limit we set, 12 passes, and its best stayed at pass 3 [results/phase4/fold1/fold1_main.json]. By owner decision, adaLN and both XChrom versions then ran straight after under the original rules and stopped by patience [results/phase4/midcourse_table.tsv]. The four runs took 13.16 training-loop hours (`docs/BUDGET.md`, summed from the four reports); total spend so far is about $4.73 of the $10 midcourse cap (INFERRED from VM uptime and list prices, `docs/BUDGET.md`; not in `results/`).

**Interpretation (INFERRED).** The transformers fit the training (metacell, region) pairs but generalize poorly to both new cells and new chromosomes. A candidate cause is the training regime: XChrom trains with sequence augmentation, dropout and cell-input noise, and the transformers with none of these. Other candidates are too much capacity for about 84,000 training regions, or each pass showing every region with all 260 training metacells. TF input adds nothing clear beyond the RNA PCs for XChrom in this fold. One fold and one seed cannot separate these explanations.

## 6. Failures and what we learned

**XChrom gates.** The first XChrom runs on our metacells, on 16,384 and then 4,096 regions for at most 30 epochs, lost to the per-region mean (BCE 0.244 to 0.248 against 0.212 to 0.215) [results/phase2/xchrom_fold1_val.json, `earlier_runs`]. They underfit. Trained on 512 regions for 600 epochs, both versions passed on those regions at the last epoch (BCE 0.2019 and 0.2046 against 0.2141), but failed at their best-chr16 checkpoints and lost to the per-region mean on all training-chromosome regions [results/phase2/xchrom_fold1_val.json]. Lesson: fitting seen regions does not mean generalizing to unseen ones; the GPU runs, as planned, used all regions.

**Small main-model run.** On the Mac, trained on chr21 alone (1,225 regions), the main model beat the per-region mean on chr21 validation cells at its last step (BCE 0.1884 against 0.1998), while its chr16 BCE rose at every evaluation, from 0.277 to 0.299 [results/phase3/small_run_fold1.json]. We counted it as a single-chromosome sanity check, since a one-chromosome model cannot be selected on chr16. A debug run found no wiring defect [results/phase3/small_run_debug.json]. INFERRED: the rising chr16 curve was an early sign of the gap in section 5.

## 7. Next steps (options for the owner)

- **Diagnose why the transformers do not generalize to new cells or new chromosomes** before more runs. Bring the transformers' regime closer to XChrom's (reverse-complement and shift augmentation, dropout), which tests the candidate cause above; a smaller trunk; a pretrained sequence encoder in place of the stem; or scoring on variable regions, where cell-type signal INFERRED concentrates.
- **Whether to run phase 7 as planned** (three PBMC folds at several seeds, then bone marrow), change it, or wait for a fix that moves chr16.
- **scBasset:** restore it in phase 7 or drop it.
- **Full-project budget.** The committed step 4.1 projection is $63.42 to $111.10, or $134.56 to $281.14 with bone marrow trained to convergence (`docs/BUDGET.md`). An INFERRED recheck from the measured passes, not yet recorded, gives about $66 with bone marrow at the pairs cap and about $136 with bone marrow trained to convergence; it replaces the step 4.1 projection once recorded. The plan asks the owner again above $80 of the $100 credit.
- **Open items:** bone marrow preprocessing; the second XChrom parity check (AUROC on the archive's data); the preemption restart wrapper; a checkpoint flush fix (a preemption once left an empty checkpoint, INFERRED cause: rename without fsync).

## References

All to be completed by the owner. Works: XChrom (code at commit 78cd2a9, weights from Zenodo record 16959682); scBasset (implementation `scvi.external.SCBASSET`, scvi-tools); ChromDragoNN; scooby; Corgi; TranscriptFormer; Chromnitron; the human TF census, the list PLAN calls "Lambert" (database v1.01); JASPAR 2026 (CORE, human); the bone marrow multiome dataset paper (GSE194122). Data and tools: 10x Genomics PBMC 10k multiome; UCSC hg38; CellTypist (Pan Immune v2 models); Scrublet 0.2.3. Download URLs are in `data_manifest.tsv`.
