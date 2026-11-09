Lens: course fit, scope and simplicity. Round 2. Round-1 F2, F4, F6, F7, F8, F10, F11 fixed.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| R1 | major | 7.1-7.5 | Phase 7 (final report + video, ~74% of grade) has no checks and no size estimate, breaking the plan's own rule. | MEASURED: PLAN section 4 preamble vs Phase 7; HANDOFF course rules (cartoon, ~1 fig/page, what you did vs prior work, public repo, Drive folder, video one slide/min). | Checks for 7.2-7.5: every number traces to results/; fig 1 cartoon; prior-work-vs-ours paragraph; repo and Drive links resolve; video <5 min, ~5 slides. | plan edit |
| R2 | major | 2.1, 7.2 | No named headline among 3 region sets x many metrics x 8 models x 3 folds x 2 datasets; picking after test results breaks validation discipline. | INFERRED from 2.1 and section 2; clarity is graded. | Name the headline table now (per-region Pearson and AUROC on test chromosomes and held-out-lineage cells, differential region set, bootstrap CIs); rest to supplementary CSV. | plan edit |
| R3 | minor | 2, 3 order | Phase 3 appears to wait for all of phase 2; 3.2 needs only 2.1 and 2.2. | MEASURED | Phase 3 starts after 2.2; 2.3-2.6 alongside. | plan edit |
| R4 | minor | 2.4 | Published-AUROC half needs XChrom's own data path; fallback has no pass condition. | MEASURED: PLAN 2.4, HANDOFF. | Name Zenodo PBMC data; AUROC half post-midcourse; fallback pass = within 0.01 of published. | plan edit |
| R5 | minor | 6 | Changes list misses: coarse classes, Pearson headline, RNA-NN baseline. | MEASURED: Proposal 4 and 6 vs PLAN 2. | One sentence each. | plan edit |
| R6 | minor | 4.2 | Bit-exact resume test costly with AMP/nondeterministic kernels; gates ~$5-8 of midcourse runs. | INFERRED | Midcourse: checkpoints, resume matches loss within tolerance; full wrapper before phase 7. | plan edit |
| R7 | nit | 0.1, 0.4 | Both write DECISIONS.md. | MEASURED | Merge. | plan edit |
| R8 | nit | day estimates | Working days and 20% uplift conflict with one-session setup. | MEASURED | Relative sizes only. | plan edit |

Cuts in priority: R6; published-AUROC half of parity; merge 0.1/0.4; scBasset fold 1 only (held-out chromosomes do not depend on the lineage fold).

VERDICT: NOT YET
