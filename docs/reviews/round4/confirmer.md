Round 4 eval confirmer. E4-1 PARTIAL, downgraded to minor: section 3's 0.63 already is sqrt(mean SB) (MEASURED rerun: r_half 0.31, mean SB 0.40, sqrt 0.634); only 2.1 wording wrong. Per-region with 20 half-splits: sqrt(max(0,SB)) mean 0.60, median 0.67; 16% regions r_half <= 0; type-mean oracle mean 0.59, median 0.63 (at ceiling). Simulation: corr(truth, observed) 0.944 vs sqrt(SB) 0.943. Contrast uses same sqrt-SB; AUROC uses own-fraction oracle (slightly optimistic, nit). Script probe/ceil.py.
E4-2 CONFIRMED minor: drop 15-cell fallback; 20 repeated half-assignments, bootstrap reuses them; closes E4-4, E4-5.
E4-3 CONFIRMED minor: both lineage and seen-type means cell-weighted, same for predicted and observed.
Judgement: eval nits only after edits.
