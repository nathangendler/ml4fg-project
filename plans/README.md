# Final-project implementation plans

Prepared 2026-11-29 against source commit `62f7326` for the four selected report-readiness items. Each numbered plan is saved in its own planning commit; this index accompanies the fourth. These commits contain plans only, not new experiments or completed implementation.

The active budget is **$30 total on Modal**, supplied by the user during planning. Historical GCP allowances are not additional funding for these plans. Recover and verify existing processed data/checkpoints first; use a small Modal pilot to select affordable matched experiments before opening test results.

## Plans and milestones

| Selected bullet | Plan | Priority | Implementation status | Scientific completion gate |
|---|---|---|---|---|
| 1. Final test evaluation | [001: Frozen PBMC test evaluation](001-final-test-evaluation.md) | P1 | TODO | Frozen model selection; correctly aligned chr8/chr9 and held-out-lineage outputs; declared coverage and no tuning on test results |
| 2. Uncertainty | [002: Replication and paired uncertainty](002-pbmc-replication-and-uncertainty.md) | P1 | TODO | Affordable matched runs, saved-prediction bootstrap, explicit missing coverage, cumulative Modal cost <=$30 |
| 3. Biological interpretation | [003: Controlled TF interpretation](003-controlled-tf-interpretability.md) | P2 | TODO | Eligible TF/group effects and motif associations with controls, clear exclusions, reproducible figures |
| 4. Realistic scope | [004: Scope and proposal deferrals](004-final-scope-and-deferrals.md) | P1 | TODO | Prospective protocol and truthful reconciliation of completed PBMC evidence, deferred bone marrow/scBasset, deadlines and claims |

Use TODO, IN PROGRESS, DONE, or BLOCKED (with the specific reason). Keep intermediate code, run and analysis milestones visible; do not mark an experiment done because its runner or plan exists.

## Execution order

1. **004 initial stage:** inventory missing artifacts, record the $30 Modal constraint and recommended PBMC scope, and draft the prospective protocol.
2. **001 + 002 infrastructure:** evaluator contracts and synthetic split/alignment tests can proceed alongside the fold-general runner, safe resume, Modal adapter and budget ledger. Coordinate their common protocol and artifact schema.
3. **002 pilot and workload selection:** recover checkpoints, measure Modal cost/throughput within the $2 pilot allowance, select a matched budget tier, then freeze scientific choices before test scoring. Aim first for all three lineages at one seed if affordable; three seeds per model/fold are a stretch target, not a promise.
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
| 003 | `results/interpretability/analysis_spec.json`, `tf_motif_map.tsv`, eligibility/effect/attention tables and `summary.json`: bound to one immutable selection snapshot |
| 004 | `docs/FINAL_SCOPE.md`: actual evidence and limits, including the disposition of each proposal commitment |

Within each experiment, `required` means selected-for-budget runs. Selected-tier completion is distinct from full-reference completion: reduced tiers remain descriptive and cannot make the original full-study claim. Pilot mode can use a draft protocol only with verified inputs and a bounded $2 reservation; production requires a frozen protocol.

Use separate snapshot IDs for the feedback draft and final results. Never overwrite an earlier selection, prediction lineage or comparison. Additional already-planned runs can populate a later snapshot; changed scientific choices need a new protocol/experiment version and disclosure.

## Budget and deadline policy

Reserve up to **$2 pilot/setup + $20 training + $5 final inference/interpretation/export + $3 contingency** within the $30 total. These are proposed allocations, not a commitment to spend them. Include CPU/RAM, storage/egress, failed calls and pending charges. The cap does not reset in December and does not grow with credits. Actual Modal billing/usage and conservative job reservations govern dispatch; a GPU-hours-only estimate is insufficient.

December 2 is the user-stated feedback milestone; December 11 at 11:59 pm is the final deadline. A December 9 evidence freeze is recommended for report QA. A coherent partial draft is preferable to mislabelling validation as test evidence or claiming three-seed replication from one seed. Both bone marrow and standalone scBasset are recommended deferrals under this budget, with limitations recorded explicitly.

## Verification and current limits

- Planning checks: source excerpts/paths and recorded run durations inspected; the four plans cross-reviewed; whitespace, local links, required sections and one-plan-per-commit structure checked before delivery.
- The current shell has no `python`; system `python3` is 3.10 and lacks `anndata` and the installed `ml4fg` package. No ML suite was run and no new scientific result is claimed. The plans specify Python >=3.12 environment restoration and meaningful test commands.
- No local `data/` or checkpoints were found. Saved JSON metrics do not prove that weights are recoverable; restore originals and verify data identity before reusing them.
- Assignment-format details in `docs/PLAN.md` remain secondary evidence while the Google rubric requires sign-in.
- Scope of this work: the four selected readiness items, not a full source-security audit or a new review of the report layout.

## Approaches considered and rejected

- Add test cells directly to the existing validation grid: old commands iterate it and would begin scoring tests unexpectedly.
- Reuse nearest-neighbour tuning on test cells: it chooses k on the scored observations; final k must be fixed from validation.
- Infer checkpoint identity from tensor shapes or a score JSON: those cannot establish fold, TF order, data or selected weights.
- Include one-seed RNA XChrom in the primary seed-average dictionary: it silently removes other primary seeds through intersection.
- Promise all 27 reference runs under $30 using old GCP timings: no Modal pilot supports that promise, and historical T4-hour arithmetic exceeds the cap.
- Interpret an untrained TF or present raw knockouts without random controls: neither supports the intended biological inference.
- Treat a negative cross-attention result as a failed project: honest, controlled null/inconclusive findings can complete the study.
