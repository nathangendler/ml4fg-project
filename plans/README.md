# Final-project implementation plans

Prepared 2026-11-29 against source commit `62f7326` for the four selected report-readiness items. Each numbered plan was saved in its own planning commit; this index accompanied the fourth. Those commits contained plans only. The milestone status below now tracks the subsequently authorized implementation and evaluation.

The active budget is **$30 total on Modal**, supplied by the user during planning. Historical GCP allowances are not additional funding for these plans. Existing processed data and the selected checkpoints have been recovered and verified. Any additional experiments require a bounded budget reservation and predeclared scientific choices.

## Plans and milestones

| Selected bullet | Plan | Priority | Implementation status | Scientific completion gate |
|---|---|---|---|---|
| 1. Final test evaluation | [001: Frozen PBMC test evaluation](001-final-test-evaluation.md) | P1 | DONE — selected snapshot | All three fold-1/seed-0 runs scored; byte-identical regeneration verified; nine-run seed-0 tier completed in Plan 002, other 18 reference entries deferred |
| 2. Uncertainty | [002: Replication and paired uncertainty](002-pbmc-replication-and-uncertainty.md) | P1 | DONE — adopted nine-run tier; six comparisons and exact replay verified | Six new budget-capped runs, saved-prediction bootstrap, 18 deferred reference entries, cumulative Modal cost <=$30 |
| 3. Biological interpretation | [003: Controlled TF interpretation](003-controlled-tf-interpretability.md) | P2 | DONE — final controlled analysis, real figures and exact reporting replay verified | Eligible TF/group effects and motif associations for the completed three-fold selection, with controls, clear exclusions and reproducible figures |
| 4. Realistic scope | [004: Scope and proposal deferrals](004-final-scope-and-deferrals.md) | P1 | DONE — final evidence, scope deviations and writing handoff reconciled | Adopted PBMC tier, explicit bone-marrow/scBasset deferrals, timestamped budget/evidence inventory and truthful final claims |

Use TODO, IN PROGRESS, DONE, or BLOCKED (with the specific reason). Keep intermediate code, run and analysis milestones visible; do not mark an experiment done because its runner or plan exists.

## Current milestone — 2026-12-01

**All four evidence-readiness work items are complete for the adopted budget tier.** The final controlled analysis has 25 eligible interventions and 316 estimates plus 26 structural exclusions per table; two real figures and eight saved output files pass visual/regeneration checks. All paid work is closed and owned volumes removed. Conservative accounted cost is $20.217860758, with protected total $26.40526542 including unused inference allocation and contingency. The next phase is paper writing, confirmed-rubric review and final PDF production. See [the readiness audit](../results/final/readiness-verification.json).

Replication completion update at 08:03 UTC: the selected nine-run tier, all six 10,000-replicate comparisons, byte-identical full replay and owned-volume cleanup are complete. The final figure passed visual review and exact rerender. [Results](../results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/SUMMARY.md) show mixed cross-attention comparisons and weak within-held-out-lineage prediction; the one-seed analysis remains descriptive. Controlled interpretation subsequently completed with 25 eligible interventions, explicit PAX5 exclusions, two reviewed figures and exact reporting replay. Final scope reconciliation is complete; [the writing handoff](../docs/FINAL_SCOPE.md) lists remaining PDF/rubric work.

Historical update at 04:19 UTC: all six new training and inference runs are complete, and folds 2/3 have saved evaluation JSON and score tables. The frozen nine-run selection includes the three original fold-1 predictions reused unchanged. The [414-check audit](../results/phase7/pbmc-replication/recoveries/inference-collection-2026-12-01T0253Z/inference-completion-verification.json) verifies saved arrays, immutable inference receipts, checkpoint/report identities, recovery chains and retained failure costs. Three-fold paired bootstrap, full regeneration and cleanup are running locally; final interpretation remains pending. No paid worker is active. The conservative accounted cost is $19.915190715, with $3.490074705 left in the protected inference/interpretation allocation and $3 contingency; the protected total remains $26.40526542 under the cumulative $30 cap. Earlier dated milestones below are retained as history.

The evaluator is implemented, and all three original fold-1/seed-0 checkpoints (`main_reg`, `adaln_reg`, and `xchrom_tf`) are recovered, verified, and [frozen in snapshot `evaluation-2026-11-29`](../results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json). All three final inference jobs completed; saved prediction hashes, provenance, and exact unit/region IDs were verified. Validation replay exactly matched the historical BCE for each model, and scores regenerated byte for byte from saved logits. All 46 new evaluator tests passed; completed broader checks totaled 227 passed and 13 skipped. The unverified CPU float16 case and environment/raw-data exclusions are recorded in [verification.json](../results/final/verification.json). See [the final evaluation summary](../results/final/SUMMARY.md) and its figure for report-facing results.

The completed snapshot covers **3/27 reference runs**: three models at fold 1, seed 0. Its results remain descriptive. Plan 002 now has a fold-general runner, guarded checkpoint resume, finite single-worker queue, verified result collection, saved-prediction reuse and paired bootstrap. The T4 pilot completed; L4 never obtained a worker and supplied no throughput evidence. The frozen tier selects **all nine seed-0 runs**, reusing the old three and training six on folds 2 and 3; **18 seed-1/seed-2 entries are deferred**. At 05:43 UTC on 30 November, the queue had completed one of 24 chunks and was running `replication-f2-adaln_reg-s0-c01`; finalization was `waiting_for_queue`. At that historical observation, training, new inference and final comparison coverage were not completed; all are now verified as described above.

Plan 003's controlled inference, motif scanning, statistics, reporting and bounded Modal dispatcher are implemented. The separate [validation sanity analysis](../results/interpretability/validation-sanity-v4-2026-11-30/summary.json) covers four validation metacells and 32 chr16 regions; it is an implementation check, not final biological evidence. Versions 3 and 4 retain identical version-2 scan/inference arrays with explicit reporting-only provenance receipts; no checkpoint inference or scientific choices were repeated. The subsequent final interpretation used the completed three-fold selection and passed its final gates. Plan 004 reconciles [the PBMC scope and explicit deferrals](../docs/FINAL_SCOPE.md) against those actual outputs.

The [Modal usage ledger](../results/phase7/modal_usage.json) retains **$0.50 for the earlier evaluation** under the same cumulative $30 cap. The fixed T4 plan has **24 chunks, 18.15 cumulative loop-hours and $19.3321032 in maximum training reservations**; its original admission total was **$28.27399634**, including protected inference and contingency. At 05:43 UTC on 30 November, reconciled bounds and outstanding reservations were **$20.14798637**; adding the protected $5 inference/interpretation and $3 contingency gives **$28.14798637**. The separate [gross workspace observation](../results/phase7/pbmc-replication/billing-observation-2026-11-30.json) increased $1.03049751 from its pre-evaluation baseline and is not a finalized project bill. See [the budget evidence and schedule](../docs/BUDGET.md). Credits do not expand the cap; pending liabilities remain reserved.

## Execution order

The following order and artifact contracts retain the original plan; the milestone above records work already completed for the selected snapshot.

1. **004 initial stage — complete:** inventory artifacts, record the $30 Modal constraint and adopted PBMC scope, and freeze the prospective protocols for each stage.
2. **001 + 002 infrastructure:** evaluator contracts and synthetic split/alignment tests can proceed alongside the fold-general runner, safe resume, Modal adapter and budget ledger. Coordinate their common protocol and artifact schema.
3. **002 pilot and workload selection:** the T4 measurement supports all three lineages at seed 0 with fixed budget caps. This nine-run tier and its finite job list are frozen before new test access; seeds 1 and 2 are deferred. The historical 27-run reference remains visible.
4. **002 training → 001 frozen inference → 002 comparison:** complete the selected workload, freeze an immutable selection snapshot, evaluate once, then bootstrap from saved predictions and exact observed targets. Partial feedback snapshots remain descriptive and reproducible.
5. **003 final analysis:** use the selected frozen checkpoints and a separately frozen interpretation spec. Synthetic and validation sanity checks can start earlier. Reserve final inference/analysis funds before training.
6. **004 reconciliation:** update the evidence inventory and report-facing limitations to match the results actually obtained. The final PDF, video and submission are separate follow-on work.

Dependencies are milestone-based: Plan 001's code supports Plan 002, its final inference needs Plan 002's checkpoints, and Plan 002's statistics follow that inference. This is not a circular requirement that either entire plan be DONE before the other starts.

## Shared artifacts

| Owner | Artifact / contract |
|---|---|
| 004 | `results/final/protocol.json`: versioned prospective scientific settings, reference and budget-selected matrices, resource limits and explicit deferrals |
| 002 | `results/phase7/{experiment_id}/run_manifest.json` and `budget.json`, plus shared `results/phase7/modal_usage.json`: identity, coverage, bounded work and cumulative cost across billing months |
| 002 | `results/phase7/{experiment_id}/pbmc/fold{f}/{model}/seed{s}.json`: validation training report, stopping reason and checkpoint provenance |
| 001 | `results/final/experiments/{experiment_id}/snapshots/{snapshot}/model_selection.json`: immutable checkpoint paths/hashes and complete/partial coverage |
| 001 | `results/final/experiments/{experiment_id}/snapshots/{snapshot}/pbmc/fold{f}/preds/{model}_s{seed}.npz`: ignored logits with ordered unit/region IDs; tracked metadata sidecars, `evaluation.json` and `scores.tsv` live outside `preds/` |
| 002 | `results/final/experiments/{experiment_id}/snapshots/{snapshot}/primary_comparisons.json` and `.tsv`: paired effects/intervals, seeds, coverage and provenance; incomplete snapshots cannot make the full-study claim |
| 003 | `results/interpretability/inputs/manifest.json` plus `results/interpretability/{analysis_id}/analysis_spec.json`, eligibility/effect/attention tables and `summary.json`: bound to one immutable selection snapshot |
| 004 | `docs/FINAL_SCOPE.md`: actual evidence and limits, including the disposition of each proposal commitment |

Within each experiment, `required` means selected-for-budget runs. Selected-tier completion is distinct from full-reference completion: reduced tiers remain descriptive and cannot make the original full-study claim. Pilot mode can use a draft protocol only with verified inputs and a bounded $2 reservation; production requires a frozen protocol.

Use separate snapshot IDs for the feedback draft and final results. Never overwrite an earlier selection, prediction lineage or comparison. Additional already-planned runs can populate a later snapshot; changed scientific choices need a new protocol/experiment version and disclosure.

## Budget and deadline policy

The allocation ceilings remain **$2 pilot/setup + $20 training + $5 final inference/interpretation/export + $3 contingency**, constrained by prior charges and the $30 total. The measured fixed plan allocates $19.3321032 to training and retains the full inference and contingency amounts, for $28.27399634 including prior evaluation and pilot bounds. Include CPU/RAM, storage/egress, failed calls and pending charges. The cap does not reset in December and does not grow with credits. Actual Modal billing/usage and conservative job reservations govern dispatch; a GPU-hours-only estimate is insufficient.

December 2 is the user-stated feedback milestone; December 11 at 11:59 pm is the final deadline. A December 9 evidence freeze is recommended for report QA. Partial drafts must distinguish validation, completed test evidence and pending work; one seed cannot establish seed robustness. Bone marrow and standalone scBasset are adopted deferrals under this budget. The deleted Google rubric leaves exact formatting and ancillary deliverables provisional, without blocking independent implementation or evidence collection.

## Verification and current limits

- Planning checks: source excerpts/paths and recorded run durations inspected; the four plans cross-reviewed; whitespace, local links, required sections and one-plan-per-commit structure checked before delivery.
- A compatible project Python 3.12 environment and all three original processed PBMC folds are restored. Deterministic regeneration and final test verification passed for the completed fold-1 snapshot; the new three-fold comparisons also completed byte-identical full replay.
- The combined focused budget/runner/comparison/Modal/dispatcher/queue/reuse suite passed 113 tests in 30.28 seconds, including 13 queue tests, 11 dispatcher tests, six prediction-reuse tests, 16 finalizer tests and nine summary tests. The full repository suite has not been rerun for this replication milestone.
- Focused interpretation checks passed, including inference parity and mocked budget/collection cases. The validation-only 4 × 32 run retains explicit PAX5 exclusions; a report-regeneration ordering fix has its own regression test and version-4 reuse receipt. All 91 focused checks and both planted-motif gates pass; eight saved JSON/TSV/README/PNG artifacts regenerate byte for byte. That was the validation-only checkpoint. The final three-fold GPU inference, statistics, real figure review and reporting replay subsequently completed; final evidence is in `results/interpretability/pbmc-controlled-2026-11-30/verification.json`.
- All three selected original fold-1/seed-0 checkpoints were restored and verified against remote artifact metadata and historical reports. Saved predictions are tied to frozen checkpoint, protocol, selection, data, and unit/region identities; this does not supply the missing fold/seed replication.
- Assignment-format details in `docs/PLAN.md` remain secondary evidence: the supplied Google rubric returned HTTP 410/deleted on 30 November. The optional replacement request does not block the admitted scientific work.
- Scope of this work: the four selected readiness items, not a full source-security audit or a new review of the report layout.

## Approaches considered and rejected

- Add test cells directly to the existing validation grid: old commands iterate it and would begin scoring tests unexpectedly.
- Reuse nearest-neighbour tuning on test cells: it chooses k on the scored observations; final k must be fixed from validation.
- Infer checkpoint identity from tensor shapes or a score JSON: those cannot establish fold, TF order, data or selected weights.
- Include one-seed RNA XChrom in the primary seed-average dictionary: it silently removes other primary seeds through intersection.
- Promise all 27 reference runs under $30 using old GCP timings: the measured T4 plan instead selects nine seed-0 runs with explicit time caps and defers the other 18 entries.
- Interpret an untrained TF or present raw knockouts without random controls: neither supports the intended biological inference.
- Treat a negative cross-attention result as a failed project: honest, controlled null/inconclusive findings can complete the study.
