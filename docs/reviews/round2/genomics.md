Genomics round 2. Probe: g2/probe.py in a session scratchpad, not included in the repo. No blockers.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| G2-1 | major | 1.6, 7.4, sec 2 | "Never expressed in training" does not catch PAX5/EBF1 in the B fold; ambient UMIs make them keys in ~1 in 6 training metacells, so the guard is empty. | MEASURED: B fold PAX5 64 of 10,430 training cells >=1 UMI (27 mono, 23 T), key in 54 of 345 metacells; EBF1 69 cells, 60 of 345; LYZ 0.46-0.51 in T clusters (ambient). | Threshold "trained" (>=1% of fold training cells, or CP10k floor in >=N metacells); mask below-threshold TFs as keys in that fold; list and restrict 7.4. | plan edit |
| G2-2 | major | 5.2, sec 2 | Freezing on genes in both datasets with the 1% rule on PBMC drops erythroid/progenitor TFs from bone marrow. | MEASURED: PBMC detection GATA1 0.0015, KLF1 0.0009, TAL1 0.0009, GATA2 0.0013, MEIS1 0.0082, HOXA9 0.003, CEBPE 0.0041, ERG 0.0046, HLF 0.0054; all have JASPAR CORE human motifs. INFERRED: no step trains across datasets. | Apply rule per dataset: separate lists, or union of passers limited to genes in both. | owner decision |
| G2-3 | minor | sec 2 | "No near-twin stays in training" false for ILC: cytotoxic T clusters with NK markers remain. | MEASURED: clusters 11, 16 (917 cells) NKG7 0.93-0.96, GNLY 0.77; TBX21 in 347 training T cells, EOMES 264. | Reword; report each fold separately, never only the average. | plan edit |
| G2-4 | minor | 1.2 | Check misses cluster 9 (436 "monocytes" with CD3E 0.56); Leiden IDs unstable. | MEASURED | Check by stored barcode sets for all three; record Scrublet vs cluster-rule counts. | plan edit |
| G2-5 | minor | 7.4 | "Motif families" level unset; TFClass family for SPI1 (Ets) hits ETS1, ELF1, FLI1, GABPA. | INFERRED | TFClass subfamily or JASPAR 2024 matrix clusters; fix before scoring. | plan edit |
| G2-6 | minor | 7.4 | Uniform MOODS background inflates GC-motif hits. | INFERRED | Background from peak-set nucleotide frequencies; keep p 1e-4 and GC-matched negatives. | plan edit |
| G2-7 | minor | 4.3 vs 5.2 | Midcourse may use draft TF list, final uses frozen. | MEASURED: phase order | 5.2 before 4.3, or state midcourse uses draft. | plan edit |

Checks out: coarse classes ~965 B (~765 without mixed), 3,673 monocytes, 440 NK; monocyte fold trains on 7,722 and keeps DCs (CEBPA, SPI1); TBX21/EOMES trained on T in ILC fold; JASPAR 892/892 latest, 69 dimers; RF 244 bp stride 48; CP10k of summed raw counts sound; bone marrow raw layer and per-batch metacells addressed.

VERDICT: NOT YET
