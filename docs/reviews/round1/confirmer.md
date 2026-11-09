Round 1 confirmer report (summary of verdicts and consolidated edits).

Verdicts: CONFIRMED E1 E2 E3 E4 E5 E6 E7 E9 C1 C2 C4 C5 C7 C8 G1 G2 G3 G4(dup E5) G5 G6 G7 G8 G9 G10 F2 F4 F5(merge A) F6 F7 F8(dup G10) F10. PARTIAL E8 (bootstrap + one metacell-seed run), C3 (Zenodo weights, TF inference on CPU only, no retraining), F1 (no two-person split; add review time; get dates first), F3 (dup C3), F9 (cut scBasset only). REJECTED C6 (quota already granted).

Consolidated plan edits:
1. Mean baselines = oracle reference on test chromosomes (E1).
2. Metrics: pooled lineage-plus-seen scoring, contrast metric, evaluation-only lineage-differential region set, paired bootstrap intervals, one different-metacell-seed run (E4, E5+G4, E8).
3. RNA-nearest-neighbour baseline (E6).
4. Choices on validation only (E7). Disclose all-cell filters (E9).
5. Cost = FLOPs x epoch cap per dataset and model; AMP; 3-4 TFLOPS; 4.1 gate again on bone marrow (C1, C8).
6. Metacell subset per batch; AMP and fused SDPA; fit test (C2).
7. Parity via Zenodo weights, TF inference only (C3+F3).
8. Replace section 3 throughput rows (C4, F12).
9. 15-minute checkpoints, restart wrapper, resume test (C5).
10. Stronger checks in 2.4/2.5 (C7). Sequence check vs known loci, uppercase (G9+F11).
11. Doublet removal (G3). Bone marrow raw counts layer, per-batch metacells (G6). One motif source (G8).
12. Interpretability: untrained-TF list per fold, family knockouts, receptive-field tokens, per-cell-type attention AUROC (G2, G5, G7, F7).
13. Report: key-count change on metacells (G10+F8); cite Corgi, scooby, Chromnitron (F4, F6).
14. Schedule: review time per phase; synthetic model tests early; scBasset only cut; A and C earlier (F1, F2, F9, F10).

Owner decisions: A scoring; B depth term; held-out label level (G1/E6); TF embeddings for untrained TFs (G2); parity scope (TF inference vs published AUROC).
Conflicts: C3 vs F3 (use C3, published AUROC fallback); E5/G4 vs E9 compatible; F9 vs instructor (cut scBasset only); E8 vs budget (bootstrap free).
