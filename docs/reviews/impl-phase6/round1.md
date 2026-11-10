# Phase 6 review, round 1 (30116a2)

| lens | verdict | findings |
|---|---|---|
| fairness | NOT YET | Oracle caveat, selection-cell caveat, one-seed caveat and the tripwire are all stated. F1 (minor): "only XChrom with TF input" beats the per-region mean on pooled AUROC is wrong; plain XChrom does too. F2 (minor): the draft never states that the transformers also lose to the per-region mean on seen regions with new cells. F3 (minor): the per-region mean's Pearson 0 is by construction; say so. F4 (nit): add "one fold, one seed" to XChrom's win. |
| data | NOT YET | QC, doublet, peak, region, TF, metacell and held-out class counts all match results/phase1; filters disclosure present; no test-grid score (MEASURED). D1 (minor): the cell split and the types without validation metacells are not described. D2 (minor): no owner placeholder for the bone marrow scope gap. D3 (minor): QC thresholds cite qc.json, which lacks them. D4, D5 (nits): filter-leak count; gloss "ILC". |
| record | NOT YET | Gates, tripwire, owner resume, stops, hours and spend all match the record; no names, handles or paths (MEASURED). R1 (minor): XChrom port deviations (no depth input, chr16-BCE selection) missing. R2 (minor): scBasset cut not mentioned. R3 (minor): $66/$136 budget not in any repo file; say it replaces BUDGET's step 4.1 projection once recorded. R4 (minor): "so the GPU runs used all regions" misattributes cause. R5, R6 (nits): label three interpretations INFERRED; note the owner decision to run the other models straight after. |
| loop | NOT YET | All 75 table cells match midcourse_table.tsv; every other number traces and is rounded right (MEASURED). L1 (minor): "only XChrom with TF input" on pooled AUROC is wrong (same as fairness F1). L2 (minor): QC thresholds cited to qc.json, which lacks them (same as data D3). L3 to L5 (nits): show the committed budget range beside the recheck; cite a file for the 13.16 h sum; bracket the design settings. |
| design | NOT YET | All sections and proposal changes present. D1 (major): XChrom does not share the 4-block stem or 28 tokens; it has its own six-block tower and late dot-product fusion. D2 (major): training regimes differ; XChrom has reverse-complement and shift augmentation, dropout and input noise, the transformers have none; add as a candidate cause (INFERRED). D3 (major): tables show pooled AUROC/auPR, which PLAN demotes, and omit the per-region headline metrics. D4 (minor): only the Pearson ceiling is split-half. D5 (minor): planned evaluation grid and endpoint not described. D6 (minor): length near the 5-page cap (INFERRED, NeurIPS geometry). |
| tests | NOT YET | All 75 table cells match; prose numbers trace except below; length MEASURED at 4.1 to 4.7 pages (headless Chrome, Letter, 1 in, 11 pt); figures would likely push past 5 (INFERRED). T1 (minor): pooled AUROC "only" claim wrong (same as fairness F1). T2 (minor): the 300/400/61 TF figures come from bench/facts.json, not results/, with no DEVIATIONS record. T3, T4 (nits): QC threshold citation; pairs per pass trained is 21,962,752. |

# Round 2 (8767516)

| lens | verdict | findings |
|---|---|---|
| data | GOOD TO GO | D1 to D3 and D5 fixed (MEASURED against folds.json, cells.tsv.gz and bench/facts.json); D4 not adopted, acceptable. N1 (nit): mention the 24 excluded cells. N2 (nit): "scoped out of this run" has no DECISIONS record; say "has not been run". |
| design | NOT YET | D1 to D5 fixed. D6 (minor): length about 5.3 to 5.6 pages on a 5.5 in text width, before figures. N1 (minor): claim 2 "every metric" holds only for plain XChrom; XChrom with TF input is below both transformers on per-region auPR mean. Nit: cite the DEVIATIONS XChrom training row. |
| fairness | NOT YET | F1 to F4 fixed. G1 (minor): the per-region auPR reversal for XChrom with TF input against both transformers is unstated. |
| loop | NOT YET | L1 to L4 fixed; 90 table cells match the tsv. N1 (minor): XChrom architecture and regime cite only DECISIONS; the values are in `src/ml4fg/xchrom.py`. N2 (nit): say "per-region auPR" in point 3. L5 (nit): design settings and split rules have no bracket. |
| tests | NOT YET | T1 to T4 fixed; 90 cells match. T5 (minor): 2,931 words, 5 pages in Times and 6 in Arial; cut about 300 to 400 words. T6 (nit): XChrom augmentation values cite DECISIONS, which lacks them. |
| record | NOT YET | R1 to R6 fixed. R7 (minor): the "one exception to results/" line is false (spend is in BUDGET, recheck in no repo file) and sits in DEVIATIONS, which covers reference differences only. R8 (minor): XChrom regime values cite DECISIONS; nothing records that the transformer trainer has no augmentation. |

# Round 3 (209e0ad)

| lens | verdict | findings |
|---|---|---|
| data | GOOD TO GO | N1 and N2 applied correctly; the split counts sum to 10,497; the disclosure, splits and held-out classes are kept; no test score (MEASURED). |
| record | NOT YET | R7 and R8 fixed; no names or paths. R9 (minor): the new DECISIONS line calls $4.73 "the step 4.3 spend"; it is the total so far (step 4.3 plus $0.16 before it). |
| fairness | NOT YET | G1 fixed; the oracle, selection-cell, one-seed and tripwire caveats are kept. H1 (minor): the step 3.2 small-run text drops that the run failed its gate at the best-chr16 checkpoint and that the owner later chose to judge it on the last step. Nit: the training-chromosome sentence on the within-type and neighbour gap was cut. |
| design | GOOD TO GO | N1 and D6 fixed; nothing PLAN phase 6 requires was cut. INFERRED: about 4.2 pages at 5.5 in once the source brackets are removed, with room for about one figure. Nit: the planned-evaluation sentence is looser than PLAN's grid and no longer names the endpoint measure. |
| tests | GOOD TO GO | T5 and T6 fixed. Rendered within 5 pages in all three settings (Times 1.15 about 4.4, Arial 1.15 about 4.8, Times 1.0 about 3.9); 90 table cells match. T7 (nit): the budget bullet lost the "at the pairs cap" and "to convergence" labels on $66 and $136. |
| loop | GOOD TO GO | N1, N2 and L5 fixed; 90 table cells match; new numbers trace. Nits: the 15-cell rule and the 1,344 bp window sit under a folds.json bracket (cite PLAN); "every such number" should read "every measured number". |

# Round 4 (9d9c02c), closing round: the two lenses still open

| lens | verdict | findings |
|---|---|---|
| fairness | GOOD TO GO | H1 fixed: §6 states the gate failure at the best-chr16 checkpoint and the owner's last-step decision. The cut "foreshadowed" line was an INFERRED interpretation, not a caveat. No spin added. |
| record | GOOD TO GO | R9 fixed; the §6 gate caveat agrees with DECISIONS and small_run_fold1.json; PLAN step 1.5 and 1.7 citations and the $66/$136 labels are correct; no names or paths. Nit: the 24-cell exclusion could restore "while their majority-vote label is not". |

All six lenses GOOD TO GO at 9d9c02c.
