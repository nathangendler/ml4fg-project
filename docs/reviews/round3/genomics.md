Genomics round 3. No blockers, no majors. 4 minors, 2 nits. Sources: genexplain TFClass Subfamilies/Families pages; g2.out.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| G3-1 | minor | 1.2 | "Mixed lineage markers" rule undefined; check never proves cytotoxic T cells kept. | MEASURED g2.out: clusters 11,16 (917) CD3E 0.59-0.70, NKG7 0.93-0.96, GNLY 0.77; cluster 3 (131) CD3E 0.61, NKG7 0.47; LYZ 0.44-0.51 in all lymphoid clusters (ambient). | Rule = pairs of B, monocyte, T markers; exclude T+NK; exclude LYZ. Store clusters 3, 11, 16 as barcode set; assert retained. | plan edit |
| G3-2 | minor | 1.4, 4.3, 5.2 | Midcourse runs wait on 5.2 (bone marrow) needlessly. | MEASURED | Freeze PBMC list in 1.4; 4.3 depends on 1.4. | plan edit |
| G3-3 | minor | 2, 7.4 | TFClass subfamily undefined for TBX21 (TBrain-related 6.5.2 has no subfamilies). | MEASURED TFClass: Spi-like 3.5.2.5, C/EBP 1.1.8.1 subfamilies; 6.5.2 none. | Group = subfamily, or family when no subfamilies (TBrain-related: TBR1, EOMES, TBX21). Mapping file fixed before scoring. | plan edit |
| G3-4 | minor | 5.3, 7.3, 7.4 | Bone marrow has no untrained-TF list or grouping rule; 7.4 guard PBMC only. | INFERRED: erythroid hold-out may push GATA1/KLF1/TAL1 under 1% of training cells. | Apply 1.6 threshold list to bone marrow fold; record grouping rule and near-twins in DECISIONS.md; extend 7.4 test. | plan edit |
| G3-5 | nit | 7.4 | Subfamily knockout with untrained members unstated. | | State rule. | |
| G3-6 | nit | 5.1 | Bone marrow ATAC handling unstated. | | Counts layer, binarized, 1.2 peak filter. | |

Checks out: 1% threshold (B fold PAX5 0.61%, EBF1 0.66%; TBX21 3.9%, EOMES 2.7% ILC fold; CEBPA 2.7%, SPI1 9.9% mono fold; SPIB 1.8% B fold); per-dataset lists; fold wording; barcode sets regenerable; MOODS background; bone marrow handling.
G3-1: a naive "two lineages > 0.5" rule would remove 1,048 real T cells.

VERDICT: NOT YET
