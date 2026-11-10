# TF-conditioned single-cell chromatin accessibility: midcourse report

Team: [owner to fill in]

Draft for the owner to rewrite. Each number is followed by its source file in square brackets. All numbers are validation numbers; no test cell or test chromosome has been scored. INFERRED marks an interpretation for the owner to keep, change or cut.

## 1. Introduction

We predict whether a DNA region is open in a group of cells from the region's 1,344 bp sequence and the group's transcription factor (TF) expression. Sequence models of accessibility include scBasset [citation: scBasset, owner to complete], ChromDragoNN [citation: ChromDragoNN, owner to complete], scooby [citation: scooby, owner to complete], Corgi [citation: Corgi, owner to complete] and XChrom [citation: XChrom, owner to complete]. scBasset learns one embedding per training cell, so it cannot score a cell it never saw. XChrom instead takes the cell's RNA profile as input and joins it with the sequence features late. Corgi conditions its transformer blocks on expression with a learned scale and shift (adaLN). [Owner: add one line each on ChromDragoNN and scooby.]

We ask whether TF expression helps more when it shapes how the sequence is read. In our main model every DNA token attends to tokens for the expressed TFs (cross-attention), with expression entering as a bias on the attention logit, as in TranscriptFormer [citation: TranscriptFormer, owner to complete]. Chromnitron [citation: Chromnitron, owner to complete] uses a related sequence-plus-TF architecture for a different task. We compare against XChrom, XChrom given the same TF input, an adaLN control on our trunk (the Corgi-style cheaper fusion), an RNA nearest-neighbour lookup and mean baselines. The final test is on held-out chromosomes and held-out cell lineages.

## 2. Data and exploration

**PBMC.** We use the 10x Genomics PBMC 10k multiome dataset [citation: 10x Genomics PBMC 10k multiome, owner to complete] and the UCSC hg38 genome [citation: UCSC hg38, owner to complete]. Of 11,898 barcodes, 11,395 pass QC (at least 200 genes, under 20% mitochondrial reads, at least 1,000 ATAC counts). Scrublet [citation: Scrublet, owner to complete] removes 863 doublets, and a rule that drops Leiden clusters carrying markers of two lineages removes 35 more, leaving 10,497 cells [results/phase1/qc.json].

CellTypist [citation: CellTypist, owner to complete] with majority voting gives 19 fine labels in 8 coarse classes, and each canonical marker (MS4A1, CD3E, CD8A, NKG7, CD14, FCGR3A, LILRA4) peaks in its expected label [results/phase1/labels.json]. The three held-out lineages are B cells (755 cells), Monocytes (3,257) and ILC (392) [results/phase1/labels.json].

**Regions.** Of 143,887 peaks, 95,896 are autosomal and open in at least 1% of retained cells [results/phase1/qc.json]. Each region is a 1,344 bp window centred on the peak. The split is by chromosome: 84,473 training regions, 3,635 validation regions (chr16) and 7,788 test regions (chr8, chr9) [results/phase1/folds.json].

**TFs.** Of 1,639 TFs in the human TF census [citation: human TF census, the list PLAN calls "Lambert", owner to complete], 785 have a JASPAR 2026 CORE human motif [citation: JASPAR 2026, owner to complete], and 406 of those are detected in at least 1% of retained cells [results/phase1/tfs.json]. The lineage TFs SPI1, CEBPA, PAX5 and TBX21 are all kept, detected in 27.5%, 8.0%, 7.1% and 5.2% of cells [results/phase1/tfs.json]. In fold 1 (B cells held out), 5 TFs, PAX5 and EBF1 among them, are detected in under 1% of training cells and count as untrained [results/phase1/untrained_tfs.tsv].

**Metacells.** Every model trains on metacells: disjoint groups of about 30 cells of one type and one split, from k-means on RNA PCA. Fold 1 has 260 training, 31 validation and 56 test metacells, plus 25 held-out B-cell metacells, with median size 30 [results/phase1/folds.json]. The target is the fraction of member cells in which the region is open.

`make figures` regenerates the exploration figures in `figures/phase1/` (counts after each filter, sparsity, UMAP by cell type with markers, metacell sizes, expressed TFs per cell and per metacell). [Owner: pick one or two.]

**Bone marrow** (GSE194122) [citation: bone marrow multiome dataset paper, owner to complete] is the second dataset for the final report. Its preprocessing has not started; `results/` has no bone marrow output.

## 3. Methods so far

**Models.** All four models share the scBasset convolutional stem with its first four tower blocks (scvi-tools implementation). It turns a sequence into 28 tokens at a 48 bp stride, each seeing about 244 bp, runs once per region, and never sees TF input.

- *Main model.* 4 transformer layers (width 128, 4 heads), each with DNA self-attention using RoPE, DNA-to-TF cross-attention and a feed-forward block. Keys are learned embeddings of the expressed TFs plus a null key; expression enters only as a `log1p(CP10k)` bias on that TF's attention logit.
- *adaLN.* The same trunk without cross-attention; an MLP maps TF expression to a scale and shift for each LayerNorm.
- *XChrom.* Our PyTorch port, trained on metacells with RNA PCs as the cell input. On the published weights it matches the original TensorFlow model to a maximum logit difference of 1.5e-5 [results/phase2/xchrom_parity.json].
- *XChrom with TF input.* The same port with the 406-TF expression vector as the cell input.

On synthetic data with a planted TF-dependent motif, both transformer models reached within 1% of the label-entropy floor, and knocking out the planted TF removed its effect [results/trackM/overfit.json].

**Baselines.** Per-region mean over training metacells, per-region mean within cell type, and RNA nearest neighbours (k = 20, chosen on validation) [results/phase2/baselines_fold1.json]. On chr16 the two mean baselines are *oracles*: they average the true chr16 values of training metacells, which no sequence model sees. On training chromosomes they are fair competitors.

**Training.** Fold 1, one seed, all 260 training metacells x 84,473 training regions. One pass over these 21,962,980 pairs is one evaluation [results/phase4/timing_t4.json]. After each pass we compute BCE on validation metacells x chr16, keep the best checkpoint, and stop after 10 passes without a new best. Runs used one spot T4 GPU.

**Metrics.** Per region, across metacells: Pearson correlation of predicted and observed fraction open, and AUROC/auPR against member cells' 0/1 labels. Pooled AUROC/auPR and BCE are reported too, beside a split-half noise ceiling.

## 4. Changes from the proposal

From the instructor feedback:
- The stem runs once per region, so only the transformer runs per (metacell, region) pair.
- Expression is the TranscriptFormer attention bias, and only expressed TFs are keys.
- RoPE on DNA tokens, no positional encoding on TF tokens.
- adaLN is the cheaper conditioning control, the form Corgi uses.
- chromVAR is computed from ATAC, the target, so it gets a discussion note only.
- Attention-to-motif analysis for SPI1, CEBPA, PAX5 and TBX21, per cell type, is planned for the final report.
- The "shorter sentences" saving applies mainly to single cells: a metacell has a median of about 300 expressed TFs out of about 400, against 61 for a single cell [bench/facts.json, QC cells before doublet removal, 409-TF list; not in `results/`].

Other changes:
- 28 DNA tokens at a 48 bp stride. [Owner: state the proposal's token setting.]
- Metacells are the training unit for every model; single-cell results come from scoring against member cells, and single-cell training is a stretch goal.
- Held-out "entire cell types" became whole coarse classes (B cells, Monocytes, ILC), so no fine type of a held-out class trains.
- Pearson on the fraction open joined AUROC/auPR as a headline metric.
- An RNA nearest-neighbour baseline was added.
- [Owner: the proposal may have said $200 of cloud credit; the plan uses $100.]

**Disclosure.** The 1% peak and TF filters were computed on all retained cells, including validation, test and held-out cells. INFERRED: this affects which regions and TFs are kept, not the training targets.

## 5. Preliminary results (fold 1, B cells held out)

**Validation metacells x chr16** (held-out chromosome, 31 metacells x 3,635 regions) [results/phase4/midcourse_table.tsv]:

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median |
|---|---|---|---|---|---|---|
| Per-region mean | oracle | 0.2355 | 0.8498 | 0.4513 | 0.0000 | 0.0000 |
| Within-type mean | oracle | 0.2226 | 0.8800 | 0.4779 | 0.5054 | 0.5420 |
| Main (cross-attention) | model | 0.2593 | 0.7998 | 0.3733 | 0.2675 | 0.2955 |
| adaLN | model | 0.2598 | 0.8013 | 0.3729 | 0.2816 | 0.3256 |
| XChrom | model | 0.2503 | 0.8236 | 0.3974 | 0.3402 | 0.3740 |
| XChrom with TF input | model | 0.2504 | 0.8232 | 0.3988 | 0.3169 | 0.3590 |
| Noise ceiling | ceiling | 0.2026 | 0.9054 | 0.5175 | 0.5386 | 0.6172 |

**Validation metacells x training-chromosome regions** (new cells, seen regions; 84,402 regions scored, 71 constant regions excluded) [results/phase4/midcourse_table.tsv]:

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median |
|---|---|---|---|---|---|---|
| Per-region mean | competitor | 0.2117 | 0.8437 | 0.4215 | 0.0000 | 0.0000 |
| Within-type mean | competitor | 0.1977 | 0.8825 | 0.4543 | 0.5249 | 0.5676 |
| RNA nearest neighbours | competitor | 0.1973 | 0.8830 | 0.4547 | 0.5297 | 0.5696 |
| Main (cross-attention) | model | 0.2218 | 0.8200 | 0.3842 | 0.3045 | 0.3526 |
| adaLN | model | 0.2213 | 0.8224 | 0.3861 | 0.3178 | 0.3768 |
| XChrom | model | 0.2128 | 0.8457 | 0.4076 | 0.3804 | 0.4253 |
| XChrom with TF input | model | 0.2115 | 0.8493 | 0.4128 | 0.3576 | 0.4155 |
| Noise ceiling | ceiling | 0.1787 | 0.9101 | 0.4940 | 0.5521 | 0.6331 |

The full table is `results/phase4/midcourse_table.md`, rebuilt from `results/` by `scripts/midcourse_table.py`.

1. **On the held-out chromosome, no model beats either mean oracle.** Every model has higher BCE and lower pooled AUROC than both oracles on chr16, and lower Pearson than the within-type oracle [results/phase4/midcourse_table.tsv]. Each model's chr16 score is its best over all its evaluations on that same set, which flatters the models. The oracles use chr16's true region means, which no sequence model can see.
2. **XChrom beats both transformer variants**, on every metric in both tables [results/phase4/midcourse_table.tsv].
3. **Adding TF input to XChrom does not help.** On chr16 the two versions tie on BCE (0.2504 against 0.2503) and the TF version has lower Pearson (0.3169 against 0.3402); on training chromosomes it is slightly better on BCE and pooled AUROC and worse on Pearson [results/phase4/midcourse_table.tsv]. With one seed per model, differences this small are not resolved; the same holds for main against adaLN.
4. **The transformers peak at pass 3 while training loss keeps falling.** The main model's chr16 BCE rises from 0.2593 at pass 3 to 0.2651 at pass 12, while its training BCE falls from 0.2298 to 0.1987 [results/phase4/fold1/fold1_main.json]. adaLN does the same: chr16 BCE 0.2598 to 0.2647, training BCE 0.2294 to 0.1979 by pass 13 [results/phase4/fold1/fold1_adaln.json]. XChrom's best comes later, at epoch 24 (30 with TF input) [results/phase4/fold1/fold1_xchrom.json, fold1_xchrom_tf.json].
5. **On training chromosomes, only XChrom with TF input edges past the per-region mean**, on BCE (0.2115 against 0.2117) and pooled AUROC (0.8493 against 0.8437) but not pooled auPR, and no model nears the within-type mean or nearest neighbours [results/phase4/midcourse_table.tsv].

**Tripwire.** Before the GPU runs we set a cheap stop for the main model: stop and ask if none of its first 3 chr16 BCE values falls below the per-region-mean oracle's 0.2355. It tripped, at 0.2696, 0.2650 and 0.2593, after 1.53 hours of training [results/phase4/fold1/tripwire_stop/fold1_main.json]. Because chr16 BCE was still falling, we chose to resume the main model without the tripwire. It ran to the 6.5-hour limit we set, 12 passes, and its best stayed at pass 3 [results/phase4/fold1/fold1_main.json]. adaLN and both XChrom versions then ran under the original rules and stopped by patience [results/phase4/midcourse_table.tsv]. The four runs took 13.16 training-loop hours [results/phase4/fold1/]; total spend so far is about $4.73 of the $10 midcourse cap (INFERRED from VM uptime and list prices, `docs/BUDGET.md`; not in `results/`).

**Interpretation (INFERRED).** The transformers fit the training regions but learn little sequence grammar that carries to a new chromosome. Possible causes: too much capacity for about 84,000 training regions, or each pass showing every region with all 260 training metacells, so the trunk sees few distinct sequences per unit of training. XChrom's simpler head generalizes better here, and TF input adds nothing clear beyond its RNA PCs in this fold. One fold and one seed cannot separate these explanations.

## 6. Failures and what we learned

**XChrom gates.** The first XChrom runs on our metacells, on 16,384 and then 4,096 regions for at most 30 epochs, lost to the per-region mean (BCE 0.244 to 0.248 against 0.212 to 0.215) [results/phase2/xchrom_fold1_val.json, `earlier_runs`]. A review found no defect; the models underfit. Trained on 512 regions for 600 epochs, both versions passed on those regions at the last epoch (BCE 0.2019 and 0.2046 against 0.2141), but failed at their best-chr16 checkpoints and lost to the per-region mean on all training-chromosome regions [results/phase2/xchrom_fold1_val.json]. Lesson: fitting seen regions does not mean generalizing to unseen ones, so the GPU runs used all regions.

**Small main-model run.** On the Mac, trained on chr21 alone (1,225 regions), the main model beat the per-region mean on chr21 validation cells at its last step (BCE 0.1884 against 0.1998), while its chr16 BCE rose at every evaluation, from 0.277 to 0.299 [results/phase3/small_run_fold1.json]. It fails the chr16 selection rule; we counted it as a single-chromosome sanity check, since a one-chromosome model cannot be selected on another. A debug run found no wiring or optimization defect [results/phase3/small_run_debug.json]. INFERRED: the rising chr16 curve was an early sign of the gap in section 5.

## 7. Next steps (options for the owner)

- **Diagnose the cross-chromosome gap** before more runs: reverse-complement and shift augmentation, more regularization (dropout, a smaller trunk), a pretrained sequence encoder in place of the stem, or scoring on variable regions, where cell-type signal concentrates.
- **Whether to run phase 7 as planned** (three PBMC folds at several seeds, then bone marrow), change it, or wait for a fix that moves chr16.
- **Full-project budget.** INFERRED, recomputed from the measured passes and not yet in `results/`: about $66 with bone marrow at the pairs cap, about $136 with bone marrow trained to convergence. The plan asks the owner again above $80 of the $100 credit.
- **Open items:** bone marrow preprocessing; the second XChrom parity check (AUROC on the archive's data); the preemption restart wrapper; a checkpoint flush fix (a preemption once left an empty checkpoint, INFERRED cause: rename without fsync).

## References

- [citation: XChrom, owner to complete]. Code at commit 78cd2a9 and weights from Zenodo record 16959682 (`data_manifest.tsv`).
- [citation: scBasset, owner to complete]. Implementation: `scvi.external.SCBASSET`, scvi-tools.
- [citation: ChromDragoNN, owner to complete]
- [citation: scooby, owner to complete]
- [citation: Corgi, owner to complete]
- [citation: TranscriptFormer, owner to complete]
- [citation: Chromnitron, owner to complete]
- [citation: human TF census, the list PLAN calls "Lambert", owner to complete]. Database v1.01 (`data_manifest.tsv`).
- [citation: JASPAR 2026, owner to complete]. CORE, human (`data_manifest.tsv`).
- [citation: bone marrow multiome dataset paper, GSE194122, owner to complete]
- [citation: 10x Genomics PBMC 10k multiome, owner to complete] (`data_manifest.tsv`).
- [citation: UCSC hg38, owner to complete] (`data_manifest.tsv`).
- [citation: CellTypist, owner to complete]. Pan Immune v2 models (`data_manifest.tsv`).
- [citation: Scrublet, owner to complete]. Version 0.2.3.
