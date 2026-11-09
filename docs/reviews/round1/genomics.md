Genomics and biology review. Six major, five smaller, no blockers. Read-only script: bench/review-probes/genlens/tfcheck.py (same QC and Leiden as data_facts.py; per-cluster detection of markers and TFs). CellTypist model files not loaded (permission); label hierarchy from the CellTypist encyclopedia page.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| G1 | major | 2 held-out lineages, 1.3 | Held-out groups are not real lineages under the stated labels and not equally hard. | MEASURED, CellTypist encyclopedia: Immune_All_High has "Monocytes" (classical + non-classical), no "NK cells" (NK under "ILC"), has "B cells". MEASURED, tfcheck.py: CD16 monocyte cluster (FCGR3A 0.97, CEBPA 0.54, SPI1 0.94) and CD8 effector clusters (TBX21 0.25-0.29) stay in training. | Hold out at High level (Monocytes, ILC, B cells), or keep and say folds differ in difficulty. | owner decision |
| G2 | major | 1.4, 7.4 | In the B fold, PAX5 and EBF1 are almost never expressed in training cells; their identity embeddings get no real training. | MEASURED, tfcheck.py: PAX5 detected in 0.92-0.96 of B-cluster cells, <=0.02 elsewhere (one 18-cell cluster 0.22); EBF1 same. INFERRED: only expressed TFs are keys. | Per fold, list TFs absent from training. Run PAX5 knockout/attention only in folds where B cells were trained on. | plan edit |
| G3 | major | 1.2, 1.3 | No doublet removal; B-labelled clusters include likely doublets. | MEASURED, tfcheck.py: cluster 10 (84 cells) MS4A1 0.94, CD14 0.51; cluster 12 (116 cells) MS4A1 0.96, CD3E 0.54. | scDblFinder or Scrublet on RNA, or drop mixed-marker clusters. Record count. | plan edit |
| G4 | major | 2.1 | Variable regions from training cells only omit lineage-specific regions in held-out folds. | INFERRED | Evaluation-only set of regions differential between held-out lineage and rest; same for every model. | plan edit |
| G5 | major | 7.4 knockout | Single-TF knockout masked by paralogs sharing its motif. | MEASURED, tfcheck.py: in monocytes CEBPB (0.42-0.90) detected more than CEBPA (0.10-0.54); EOMES with TBX21; SPIB present (0.86 pDC, 0.32-0.41 B). INFERRED: JASPAR motifs within pairs near-identical. | Knock out motif families (JASPAR clusters) together. Control TF with motif unlike all four. | plan edit |
| G6 | major | 5.1, 5.2 | Bone marrow h5ad stores transformed X; site and donor batches ignored. | MEASURED, Hugging Face card for same openproblems data: GEX X size-factor normalized, raw in layers["counts"], ATAC X binary; cells already QC'd and doublet-filtered; batch codes like s1d1, donors nested across 4 sites. INFERRED: GEO gene set filtered; some PBMC TFs may be missing. | Use layers["counts"]. Metacells within batch and cell type. Freeze TF list on genes present in both. Record ATAC depth per site. | plan edit |
| G7 | minor | 7.4 attention AUROC | Tokens are 48 bp apart but each sees ~244 bp. | MEASURED: computed from XChrom_model conv layers (conv_block k17 pool 3, then four tower blocks k5 pool 2). | Define motif-covering tokens by receptive field. Fix MOODS p-value, background, GC-matched negatives in advance. | plan edit |
| G8 | minor | 1.1 vs 2 | Motif source stated two ways ("CORE vertebrate" vs "human motif"). Splitting dimer names adds TFs whose only motif is a heterodimer. | MEASURED: data_facts.py; jaspar_human_p1.json holds 892 human entries. | Pick one source. Flag dimer-only TFs. | plan edit |
| G9 | minor | 1.5 | hg38 soft-masked; pyfaidx-vs-pyfaidx check is self-referential. | INFERRED | Uppercase. Check against hand-picked known coordinates. | plan edit |
| G10 | minor | 1.7 | Metacells drop the expressed-only sparsity; background counts become low-level keys. | MEASURED facts.json: median 300 of 409 per metacell. | Note in report, or minimum count for a key. | plan edit |
| G11 | nit | 1.5 | Plan says "summit" but there are none. | MEASURED tfcheck.py: width median 876, p99 946, one > 1,344. | Say "midpoint". | plan edit |

Checked and fine: 28-token stop (1,344 -> 448 -> 28, MEASURED XChrom_model); binarizing needed (values to 762); mito <20% fine (median 9.7%); four lineage TFs pass 1% (PAX5 0.084, CEBPA 0.084, TBX21 0.057, SPI1 common); lineage sizes likely >300 (B ~965, NK 440).

G1: CD14 held out with CD16 in training tests a near neighbour; same for NK vs CD8 effectors. Only B is truly new; averaging folds hides this.
G2: In the B fold a PAX5 knockout shows a random embedding, not biology.
G3: ~200 of ~965 B-marker cells in doublet-like clusters can leak monocyte/T chromatin into the held-out B test set, and B/monocyte doublets leak into training in the monocyte fold.
G4: lineage-specific peaks are excluded by construction from the variable set.
G5: dropping CEBPA leaves CEBPB/CEBPD binding the same motif; effect near zero.
G6: CP10k of normalized X transforms twice; mixed-site metacells average batch; missing genes read as zero.

VERDICT: NOT YET
