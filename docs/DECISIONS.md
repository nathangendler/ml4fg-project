# Decisions

Settled design from `docs/PLAN.md` section 2. Each line is a summary; the plan row of the same name holds the detail.

| Area | Decision |
|---|---|
| Framework | PyTorch throughout; XChrom ported to PyTorch and checked against the original (step 2.4). |
| Compute | Develop on Mac MPS with subsets; full runs on one GCP spot T4 (L4 fallback), AMP fp16 and SDPA, $100 credit. |
| Main model | scBasset stem to the fourth tower pool (28 tokens), then 4 transformer layers (width 128, 4 heads) with RoPE self-attention, DNA-to-TF cross-attention and feed-forward; BCE against metacell fraction open. |
| TF tokens | Lambert TFs with a JASPAR 2024 CORE human motif, detected in >= 1% of the dataset's cells; learned identity embeddings; `log1p(CP10k)` as an additive cross-attention bias; only expressed TFs as keys plus a null key; no TF positional encoding; untrained-per-fold TFs listed and kept. |
| Cheaper fusion baseline | Same trunk with adaLN (TF vector MLP gives LayerNorm scale and shift); the stem never sees TF input. |
| Training unit | Metacells for every model; single-cell scores from member cells' 0/1 labels; single-cell training is a stretch goal. |
| Metacells | About 30 cells by k-means on RNA PCA within fold, split and cell type (and batch for bone marrow); target is fraction open; TF input is summed raw counts at CP10k. |
| PBMC labels | CellTypist `Immune_All_Low` with majority voting over Leiden clusters, coarse from `Immune_All_High`, after doublet removal, checked against markers. |
| Held-out lineages (PBMC) | Whole coarse classes: B cells, Monocytes, ILC; one run each; folds reported separately. |
| Region split | Test chr8 and chr9, validation chr16, train other autosomes; chrX, chrY, chrM and unplaced contigs excluded. |
| Evaluation grid | Regions x cells grid with per-region Pearson and AUROC/auPR headlines next to noise ceilings; primary endpoint and two pre-registered comparisons (main vs XChrom with TF input, main vs adaLN) recorded here before test scoring; win needs 2 of 3 PBMC folds. |
| Depth term | XChrom's ATAC depth input only in the parity check; no model in the grid gets it. |
| Baselines | Per-region mean, per-region mean within cell type, RNA nearest neighbour, scBasset (training-metacell column), XChrom port, XChrom with TF input, adaLN. |
| Interpretability | In-silico knockout of single TFs and TFClass groups as headline; attention-to-motif AUROC as support; SPI1, CEBPA, PAX5, TBX21 and a control TF. |
| chromVAR | Discussion paragraph only; oracle ablation is a stretch goal. |
| Bone marrow (GSE194122) | Second test bed for the final report; midcourse covers preprocessing and exploration only. |
| Repo and report | This repo, local until the owner publishes; Overleaf NeurIPS style at 11 pt; every figure from a script here; report text drafted for the owner to rewrite. |
| Validation discipline | All choices on validation chromosomes and cells; test grid and held-out lineages scored once per final model. |

## Log

Later decisions, one line each, in the same commit as the code they govern.

| Date | Decision | Reason |
|---|---|---|
| 2026-11-08 | `environment.yml` pins `libblas=*accelerate`. | With conda-forge OpenBLAS, `bench/data_facts.py` gives different Leiden clusters than the pip (Accelerate) run behind `bench/facts.json`; Accelerate is required for an exact match. |
| 2026-11-08 | Python 3.12 instead of 3.11 (plan step 0.1 updated). | scanpy 1.12 needs Python >= 3.12; on 3.11 (scanpy 1.11.5) `bench/data_facts.py` gives 17 Leiden clusters and 382 metacells instead of 19 and 383. On 3.12 every value in `bench/facts.json` reproduces exactly. |
