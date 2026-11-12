# Review: midcourse report with `main_reg` and XChrom seed 1

Owner decision 2026-11-11: add the new results to the midcourse report. The reviews cover `docs/midcourse_report.md` and the DECISIONS lines that list the report's numbers not taken from `results/`. `adaln_reg` was still training, and it appears as a marked pending row.

# Round 1 (bb5a4a7)

| lens | verdict | findings |
|---|---|---|
| design | NOT YET | D1 (major): the tripwire trip, the owner's resume and main's budget stop were cut. D2 (major): the small-run gate failure at the best-chr16 checkpoint and the owner's last-step ruling were cut. D3: the 512-region gate failure was cut. D4: the range for bone marrow run to convergence ($134.56 to $281.14), whose top end exceeds $200, was cut. The regularized variant matches the code (MEASURED). |
| fairness | NOT YET | F1 (major): the lead table showed only the strong metric and said "4 to 6 times". On the per-region AUROC mean, auPR mean and Pearson median the lead is about one XChrom seed gap or less (MEASURED). F2 (major): the tripwire and gate failures were cut. F3: `main_reg` would also have tripped. F4: the BCE tie rests on one pass. F5: the BCE and AUROC leads on the training chromosomes are about half the gap. |
| loop | NOT YET | Every cell traces. L1: `main_reg` used 15 sessions, not 14 (BUDGET undercount). L2: spend about $0.06 low. L3: the DECISIONS list of numbers not taken from `results/` was stale. |
| data | NOT YET | D1 (major): tripwire, as above. D2: the six fine types with no validation metacell were cut. D3: the small-run gate failure was cut. Counts, augmentation and the seed scope are correct; no test-grid number (MEASURED). |
| tests | NOT YET | 114 cells trace (MEASURED). The report is 4.98 pages at Arial 1.15. T1: the DECISIONS list was stale. T2: the tripwire was cut. T3: the small-run failure was cut. |
| record | NOT YET | R1 (major): tripwire, as above. R2: the small-run gate failure was cut. R3: the DECISIONS list was stale. |

The GPU agent corrected BUDGET and DECISIONS to 15 sessions and $9.95 (be386f2).

# Round 2 (a73d72d, DECISIONS b9ea19d)

| lens | verdict | findings |
|---|---|---|
| design | NOT YET | The evaluation-grid clause was dropped without being listed. The "by construction" note and the sentence on who beats the per-region mean were cut, which undoes earlier fixes. The lr schedule was cut: `main_reg`'s best (pass 14) was its first pass at the halved lr. |
| fairness | NOT YET | All round 1 fixes are in (MEASURED). K1: the by-construction note. K2: who beats the per-region mean. |
| loop | GOOD TO GO | All nine fixes trace. Minor: "300 of 409" lost its denominator. |
| data | NOT YET | The evaluation-grid clause was dropped. |
| tests | NOT YET | T1: the report is 6 pages under CommonMark, because the Models list renders as a list. T2: four earlier-required items were cut, including the noise-ceiling definition. |
| record | NOT YET | R1: the by-construction note. R2: who beats the per-region mean. |

# Round 3 (cb306d5)

| lens | verdict | findings |
|---|---|---|
| design | NOT YET | The Spot VM sentence blamed the login for sessions. "auPR" should read pooled auPR. "The stem runs once per region" (PLAN phase 6) was cut. |
| fairness | NOT YET | Same three findings as design. |
| loop | NOT YET | The Spot VM sentence. TF input does beat seed 0 on chr16 pooled auPR, so "in the table" is needed. |
| data | NOT YET | The Spot VM sentence. |
| tests | NOT YET | The Spot VM sentence. Pooled auPR. |
| record | NOT YET | The Spot VM sentence. |

All rounds since then measure 5 pages under both renderers.

# Round 4 (0710ce8, DECISIONS a4d6fb4)

| lens | verdict | findings |
|---|---|---|
| design | GOOD TO GO | The four fixes are correct (MEASURED). The last page is 0.82 full. |
| fairness | GOOD TO GO | The four fixes are correct, and earlier fairness items remain. Nit: the causes named add up to 14 sessions. |
| loop | NOT YET | L1 (minor): the causes listed add up to 14 sessions, not 15. |
| data | GOOD TO GO | The four fixes are correct, and the data checks pass. |
| tests | GOOD TO GO | The four fixes are correct. The last page is 0.816 full under both renderers. |
| record | GOOD TO GO | The four fixes are correct. Nit: 14 against 15 sessions. |

# Round 5, closing (c91cff0, DECISIONS 3cb3898): loop and record

| lens | verdict | findings |
|---|---|---|
| loop | GOOD TO GO | Only the Spot VM sentence changed. 1 + 11 + 2 + 1 = 15 sessions (MEASURED against BUDGET). The outage traces. 5 pages, last page 0.836 full, under both renderers. |
| record | GOOD TO GO | 3cb3898 covers the manual stop and the power-off. The three DECISIONS lines together cover every number not taken from `results/`. No names or paths (MEASURED). |

All six lenses are GOOD TO GO at c91cff0, with DECISIONS at 3cb3898. Design, fairness, data and tests passed at 0710ce8, and only the §6 Spot VM sentence changed after that.
