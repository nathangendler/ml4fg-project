# Review: midcourse report with `adaln_reg` filled in

The owner decided on 2026-11-11 to add the new results to the midcourse report. `adaln_reg` finished on patience at pass 20 (2de6a5b). This review covers the update that replaces its pending row and adds the comparison of cross-attention with adaLN.

# Round 1 (27e5f30, DECISIONS 0c76095)

| lens | verdict | findings |
|---|---|---|
| design | GOOD TO GO | Everything PLAN phase 6 asks for is still present. `adaln_reg` is described as built (MEASURED, config and code). Nits: an INFERRED line credited "shared regularization" for the lead over XChrom, the 2026-11-11 citation was missing, and the restart-wrapper clause was cut. |
| fairness | NOT YET | F1 (major): finding 2's seed-gap units leaned toward `main_reg`. "20 gaps" rested on a 0.0003 gap on an untabled metric, the BCE lead rested on a one-pass dip, and `adaln_reg`'s leads on all four headline metrics went unstated. F2: the lr-halving caveat named only `main_reg`, although `adaln_reg`'s best was also at the halved rate. |
| loop | GOOD TO GO | Every new number traces (MEASURED): 12 `adaln_reg` cells, 12 lead cells, the ratios, the stop reasons and selection counts, $12.29, and the outage. |
| data | GOOD TO GO | The regularized runs match in data (MEASURED, configs). There is no test-grid number, and no data item was cut. |
| tests | GOOD TO GO | 5 pages under both renderers, last page 0.934 full. 231 numbers trace, and every earlier fix-list item is present (MEASURED). |
| record | NOT YET | R1: DECISIONS 2026-11-11 says the XChrom seed gap is not a noise band for main against adaLN. R2: the regularized-variants line was missing its 2026-11-11 citation. |

# Round 2, closing (513c3a2): fairness and record

| lens | verdict | findings |
|---|---|---|
| fairness | NOT YET | The round 1 fixes are correct (MEASURED). F1 (minor): the training-chromosome sentence dropped the direction, which favours `main_reg` on 5 of 6 tabled metrics. |
| record | GOOD TO GO | The fixes are correct, every number is recomputed, and the report agrees with DECISIONS and BUDGET (MEASURED). |

# Round 3, closing (62edd2d): fairness and loop

| lens | verdict | findings |
|---|---|---|
| fairness | GOOD TO GO | Only the training-chromosome sentence changed. Both grids now state a direction and a size, and every training-chromosome lead is below the XChrom seed gap (MEASURED). |
| loop | GOOD TO GO | The six leads match the tsv, and every number in finding 2 traces. 5 pages under both renderers (MEASURED). |

All six lenses are GOOD TO GO at 62edd2d. Design, data and tests passed at 27e5f30, and the later changes touched only findings 2 and 6 and the citation on the regularized-variants line.
