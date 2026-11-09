Genomics lens, round 5. VERDICT: NOT YET (one minor).
| id | severity | step | finding | fix |
|---|---|---|---|---|
| G5-1 | minor | Section 2 Interpretability; 7.3 | Attention-to-motif AUROC scored per single TF key; paralogs (CEBPB vs CEBPA, EOMES vs TBX21, SPIB vs SPI1) share motifs and the more-expressed sibling gets the larger bias, so attention can go to the sibling key. MEASURED round 1 tfcheck.py: CEBPB detected 0.42-0.90 vs CEBPA 0.10-0.54 in monocyte clusters. | Report AUROC for own key and for attention summed over trained group members (TFClass rule as in knockouts). |
| G5-2 | nit | Section 2 held-out lineages | Plasma cells stay in training in the B fold, not named among related types. | Name them; report count in 1.3. |
| G5-3 | nit | 1.2 | Scrublet expected_doublet_rate and threshold not pinned. | Record in DECISIONS.md. |
All round-4 nits handled; stem RF, doublet rule, TF list, MOODS, bone marrow handling unchanged and verified.
