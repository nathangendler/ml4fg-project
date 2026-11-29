# Plan 004: Freeze a feasible final scope and explain proposal deviations

## Status

- **Status:** TODO; the recommendation below is not a claim that a prior owner/instructor approved these final deferrals.
- **Priority / effort / risk:** P1 / S (roughly half a day for scope/protocol/inventory; optional extensions are much larger) / LOW for documentation.
- **Category:** direction / documentation.
- **Active constraint:** the user specified **$30 on Modal** on 2026-11-29; treat this as one cumulative project usage cap, not $30 per month or extra funding alongside GCP.
- **Planned at:** `62f7326`, 2026-11-29.
- **Depends on:** none for the initial scope and prospective protocol. Final evidence reconciliation follows Plans 001–003. Execute this initial stage first even though it is the fourth selected bullet.
- **Workspace:** `/home/davidx/Downloads/ml4fg-project`; commands run from the root.

## Why this matters

The original proposal includes bone marrow and a standalone scBasset benchmark, but the implemented experiments cover PBMC only. Starting both extensions before the core evaluation is complete risks missing a defensible report. Recommend a focused PBMC submission, documenting the omitted commitments and the limits they impose, while keeping optional extensions behind concrete readiness gates.

## Current state and evidence

- `README.md:3` describes comparisons "on PBMC 10k multiome and bone marrow (GSE194122)"; the latter has no pipeline/result in this checkout. The original proposal's data/evaluation sections commit to bone marrow and scBasset on held-out chromosomes. `docs/midcourse_report.tex` already states bone marrow has no recorded results.
- `data_manifest.tsv` lists PBMC, reference and XChrom inputs, not GSE194122. `src/ml4fg/paths.py:5` fixes the processed root to PBMC:

  ```python
  PROCESSED = ROOT / "data" / "processed" / "pbmc"
  ```

- `src/ml4fg/folds.py:59` groups metacells by `["split", "cell_type"]`, while the planned bone-marrow analysis also requires grouping within batch. It cannot be obtained safely by pointing this loader at a new file.
- The reused scBasset stem in `src/ml4fg/model.py` and XChrom's `_scbasset_utils.py` are not a trained standalone scBasset baseline. The scBasset cut in `docs/DECISIONS.md` was explicitly for the midcourse, not the final.
- `README.md:50` records logit parity within 1.5e-5 and an outstanding published-AUROC reproduction check. These are separate claims; do not describe the second as passed.
- `results/phase4/fold1/` contains fold-1 validation reports. `results/phase1/folds.json` contains 260/191/265 training metacells. `docs/BUDGET.md` records 12.0000/6.6812/1.2036 training hours for main_reg/adaln_reg/xchrom_tf, with main_reg budget stopped. Historical repository decisions set $200 on GCP and retained an $80 review threshold; the user's new **$30 Modal budget supersedes those for this work**. Keep those old decisions as history, not active constraints or available funds.
- Local data/checkpoints are absent. `docs/DECISIONS.md` records using Mac-produced preprocessing because platform-dependent numerical libraries can change clusters/metacells. Recover those artifacts and hashes; do not silently rebuild a different dataset on Linux for old checkpoints.
- The Google assignment document could not be read in the preceding review because it required sign-in. Course-format details recorded in `docs/PLAN.md:116` are a secondary record, not a newly verified rubric. The user supplied December 2 for feedback and December 11 at 11:59 pm as the deadline.

## Recommended scope

| Item | Recommendation for the final report | Consequence for claims |
|---|---|---|
| PBMC core | Recover fold-1 models first; target one matched seed across three lineage folds if the Modal pilot fits $30; further matched seeds are stretch work; test scoring and paired uncertainty remain core | Supports only the measured chromosome/lineage generalization within this PBMC dataset |
| Regularized primary models | Prospectively amend original main/adaLN naming to main_reg/adaln_reg because of validation findings, before test scoring | Transparent validation-informed amendment, not a claim that the original proposal preselected these exact variants |
| RNA-input XChrom | Contextual baseline, seed 0 on each fold where completed; existing extra seed shown separately | Its seed spread is not uncertainty for the primary trio |
| Bone marrow | Explicitly defer from submission unless a separate bounded extension meets all gates below | No external-dataset, donor, or developmental-lineage transfer claim |
| Standalone scBasset | Explicitly defer unless the narrower known-cell/new-region extension meets its gates | No claim of superiority to scBasset; stem reuse does not count as benchmarking it |
| Different metacell seed | Optional robustness extension, excluded from primary endpoint | Training-seed replication does not measure sensitivity to metacell construction |
| Single-cell training / chromVAR oracle | Retain stretch/deferred status | Metacell predictions scored on member-cell labels are not independently predicted single-cell profiles; target-derived chromVAR remains a discussion caveat |
| Interpretation | Focused eligible TF/group perturbations with controls, plus motif association | Model sensitivity and association, not causal regulation or physical binding |

These recommendations do not guarantee that the instructor accepts reduced scope. Record what was actually adopted and completed without manufacturing approval history. The planning request alone starts no paid work or submission.

## Scope and git boundary

Create `docs/FINAL_SCOPE.md` and the prospective `results/final/protocol.json`. Update the overview/status in `README.md`, append a dated final-scope amendment to `docs/PLAN.md` and `docs/DECISIONS.md`, and add a dated feasibility section to `docs/BUDGET.md` after Plan 002 produces its inventory. Update the plan index as milestones complete.

Do not rewrite the historical proposal or `docs/midcourse_report.*`, alter historic results, implement bone marrow/scBasset, start cloud resources, publish data/code, or create the final PDF under this plan. A new branch uses `codex/`; keep the scope work in its own commit, e.g. `Final scope: prioritize PBMC and document deferred comparisons`.

## Steps

### 1. Record a commitment and evidence inventory

In `docs/FINAL_SCOPE.md`, make one row per item above, with promised scope, current status, actual evidence paths, remaining work, final-report wording, and a completion criterion. Distinguish `recommended`, `adopted`, `complete`, `deferred`, and `blocked`. Saved metrics, code, recoverable weights, and rerunnable results are different readiness states. Do not state the old numerical experiments never happened merely because their local weights are missing.

Verify the gaps with read-only commands:

```bash
git rev-parse --short HEAD
rg -n 'Bone marrow|scBasset|parity|Modal|30|200|80' docs/PLAN.md docs/DECISIONS.md README.md
git ls-files scripts src results | rg -i 'marrow|gse194122|scbasset'
```

Expected at the planning base: no standalone bone-marrow/scBasset pipeline or result; the final search returns no matches (exit 1 is expected here). Recheck if source has changed, rather than preserving a stale deferral rationale.

### 2. Write the prospective scientific protocol before test access

Create a small versioned JSON document at `results/final/protocol.json` with these required groups:

- `schema_version`, `experiment_id`, `status` (`draft` then `frozen`), timestamp and source revision; `amendment` explicitly identifies the validation-informed choice of regularized models.
- Dataset/preprocessing fingerprints and TF order; lineage folds 1 B cells, 2 Monocytes, 3 ILC; test chromosomes chr8/chr9, validation chr16, fixed data/metacell seeds.
- Primary models `main_reg`, `adaln_reg`, `xchrom_tf`; a reference matrix of three folds × seeds `[0,1,2]`; a separately budget-selected matched matrix and explicit `deferred_budget` entries; separately listed optional/contextual runs. Select the affordable tier from checkpoint recovery and a bounded Modal pilot before test scoring. Define `required` as that selected matrix; record selected-tier completion separately from full-reference completion. Automatically require descriptive-only reporting and no overall claim whenever the reference matrix is incomplete.
- Validation-only checkpoint selection, existing augmentation/dropout/optimizer schedules and patience 10; finite backstop and per-run resource caps once budgeted; a clear completion rule. Prefer training to patience, flag budget/backstop runs as censored, and never silently equate those stops with convergence. If a bounded-training study is adopted instead, state that before scoring and report it as an amendment.
- The two independent primary comparisons; existing cross-fit seeds 0..19, noise-ceiling seeds 100..119, bootstrap seed 0, 10,000 replicates, top 2,000 differential regions, paired-difference CI >0 and two-of-three-fold rule. No new multiplicity-wide claim.
- Exact legacy reuse conditions, matched failed-seed handling, partial-feedback rules, artifact schema versions, interpretation scope and deferrals.
- Resource/budget metadata separate from scientific identity: provider `modal`, cumulative usage ceiling USD 30, reservations of $2 pilot/setup + $20 training + $5 final inference/interpretation/export + $3 contingency, selected-run limits and measured/current-price sources when available. The ledger spans the November/December boundary and includes CPU/RAM/storage/transfer/retry charges; credits or a monthly reset do not expand it. Resource-limit extensions within the declared rule must be auditable without rewriting a frozen scientific experiment.

Unknown data hashes or limits stay explicitly unresolved in a draft; do not invent values to make a gate pass. Plans 001/002 validate the protocol and refuse production execution with unresolved required fields. The explicit Plan 002 pilot mode is allowed with a draft only after input identity, scratch destinations and the $2 pilot/resource/time bounds are resolved; it never reads test targets. This pilot precedes final matrix selection and protocol freeze. Once frozen and used for any test scoring, keep it immutable. A genuine scientific amendment gets a new experiment ID/version and a distinct protocol path, such as `results/final/protocols/{experiment_id}.json`, preserving the previous document and claims. Reports/checkpoints use an experiment-specific root; the cumulative $30 ledger does not reset.

Selections and downstream outputs use immutable snapshots, for example `results/final/experiments/pbmc-final/snapshots/feedback-2026-12-02/` and `results/final/experiments/pbmc-final/snapshots/final-2026-12-09/`. A partial snapshot may later be complemented by planned runs in a new snapshot without tuning from its test outcomes. Both snapshots retain their own selected checkpoints, predictions, metadata and comparisons.

**Verify:** `python3 -m json.tool results/final/protocol.json` succeeds. Once the new CLIs exist, `python -I scripts/final_runs.py --protocol results/final/protocol.json --check-manifest` and Plan 001 preflight either validate the declared inventory or enumerate specific unresolved fields. JSON parsing alone is not evidence that a draft protocol is ready.

### 3. Set deadlines using a measured inventory rather than the old projection

Use December 2 as the feedback draft milestone; show exactly which validation/test/replication results exist then. Recommend December 9 as an evidence freeze, leaving report and figure QA before December 11 at 11:59 pm. This December 9 freeze is a planning recommendation, not an assignment rule.

For an initial scenario, recompute from existing records without ML dependencies:

```bash
python3 - <<'PY'
import json
from pathlib import Path
models = ('main_reg', 'adaln_reg', 'xchrom_tf')
hours = [json.loads(Path(f'results/phase4/fold1/fold1_{m}.json').read_text())['training_loop_hours'] for m in models]
scale = (260 + 191 + 265) / 260
for seeds in (1, 3):
    total = sum(hours) * scale * seeds
    print(seeds, round(total, 2), round(total - sum(hours), 2))
PY
```

Expected approximately `1 54.76 34.87` and `3 164.28 144.39` (rounding should follow the recorded floats). Columns are matched seeds, total projected training hours, and additional hours **conditional on verified reuse** of the three existing seed-0 checkpoints. Counts come from `results/phase1/folds.json`; verify them before reusing this formula after any preprocessing change. Main_reg stopped by budget, so these are stopping-length scenarios, not convergence estimates or bounds. They exclude recovery, engineering, evaluation, bootstrap, further convergence, capacity outages, and report production. Without reusable weights, subtract nothing.

Use Plan 002's Modal pilot, run manifest and cumulative ledger for the actual execution forecast. Its cost example puts the 34.87 additional T4-hour one-seed scenario around $26 before overhead, already above the $20 training reservation; neither one-seed three-fold coverage nor a faster L4 configuration is guaranteed. Recover existing weights before spending. Preserve old GCP estimates as dated history, append the user's $30 Modal constraint, and defer unaffordable bundles without treating the old $80 threshold as a new approval requirement. No paid run occurs while writing these plans.

**Verify:** run the standard-library calculation above; record assumptions and labels next to the figures. Later `--check-budget` must identify missing current Modal price/usage or insufficient reserved headroom rather than substituting old GCP numbers. Use the official [Modal pricing](https://modal.com/pricing) and [budget documentation](https://modal.com/docs/guide/budgets), checked for planning on 2026-11-29 and to be rechecked at execution.

### 4. Apply optional-extension gates and reconcile documents

Default to completing the PBMC core first. At $30, recommend deferring both extensions. Reconsider only if restored/versioned inputs, reproducible core results, a separate bounded extension plan and a measured budget/elapsed-time forecast fit within the same cap while preserving final-evaluation reserves and the evidence freeze. Passing a gate is readiness evidence, not proof the extension was run.

- **scBasset extension:** fold 1, training metacells only; fit on training chromosomes, select on chr16, score chr8/chr9 once. Verify fractional-target loss and external split/checkpoint behavior in the pinned scvi-tools version first, including N-base handling documented in `docs/DEVIATIONS.md`. Measure runtime; the old "under $1" figure was not measured. It must not be used for unseen-cell claims.
- **Bone-marrow extension:** a separate implementation plan must identify exact source/layers/hashes, raw RNA and binary ATAC handling, donor/site/QC summaries, dataset-specific TFs, lineage grouping fixed before training, batch-contained metacells and split leakage tests, followed by a measured timing gate. Do not modify the PBMC loader opportunistically or describe this as just another fold.

If these gates fail, record the deferrals explicitly and complete the PBMC report. Adjust the README overview from an apparent completed two-dataset study to the actual PBMC result and future/deferred scope. Append amendments instead of erasing old decisions. Preserve the distinction between successful logit parity and the outstanding published-AUROC check; either complete that separate fidelity task or disclose its status before claiming reference-model reproduction.

**Verify:** `git diff --check` exits 0; `git diff --name-only` shows only the listed scope files; `git diff --exit-code -- docs/midcourse_report.md docs/midcourse_report.tex results/phase1 results/phase2 results/phase3 results/phase4 results/trackM` exits 0. No test suite is needed solely for prose changes.

### 5. Reconcile final wording with the completed evidence

After Plans 001–003 finish or reach their declared cutoff, update the inventory with exact artifacts and coverage. Suggested wording, with tenses adjusted to actual work: "We evaluated chromosome and lineage generalization within PBMC. Bone-marrow replication and the standalone scBasset comparison were deferred to complete the matched PBMC comparisons. These results do not establish transfer across datasets or superiority to scBasset." Do not claim a complete three-fold/three-seed study if coverage is partial.

Keep existing limitations visible: metacell resolution, noisy TF-mRNA activity proxy, all-cell peak/TF filtering, unseen TF embeddings, one PBMC donor/dataset, validation-informed model amendment, censored training if applicable, and oracle versus competitor baselines. A lack of cross-attention advantage is scientifically reportable.

**Verify:** resolve every linked local artifact, compare coverage to the frozen snapshot and final comparison inventory, and run `git diff --check`. Confirm the accessible assignment rubric before stating course compliance; if still inaccessible, keep that uncertainty in the submission checklist. Final report/video production and upload are separate work.

## Done criteria

- [ ] Initial milestone: commitment inventory and prospective protocol are written, with explicit unresolved fields and new amendments distinguished from historical decisions.
- [ ] Readiness milestone: actual data/provenance/resource fields pass Plans 001/002 preflight; scientific protocol is frozen before test scoring.
- [ ] Final milestone: every included/deferred item and claim matches the final artifacts; no instructor acceptance or missing baseline result is invented.
- [ ] README and dated plan/decision notes agree; historical reports/results remain intact.
- [ ] Budget/time scenarios are reproducible and labelled inferred; the active cap is $30 cumulative Modal usage, with no borrowed GCP allowance, assumed credit reset or convergence guarantee.
- [ ] Plan index distinguishes scope chosen from study complete; no paid run, publication or submission is performed by this documentation plan.

## STOP conditions and maintenance

Run `git diff --stat 62f7326..HEAD -- README.md docs/PLAN.md docs/DECISIONS.md docs/BUDGET.md data_manifest.tsv src/ml4fg/folds.py src/ml4fg/paths.py` first. Reconcile newer decisions rather than overwriting them. If the actual rubric requires an omitted deliverable, revise the scope before claiming submission readiness. If data identity, current spending or scope acceptance is unresolved, label that precise gap while continuing independent documentation; do not treat uncertainty as permission to fabricate completion. Any extension or changed scientific claim requires an explicit dated update and its own evidence.
