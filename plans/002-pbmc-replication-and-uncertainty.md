# Plan 002: Complete PBMC replication and paired uncertainty estimates

## Status

- **Status:** DONE for the adopted nine-run, seed-0 tier at 2026-12-01 08:03 UTC. All six new runs, test evaluations, six 10,000-replicate comparisons, byte-identical full replay and owned-volume cleanup are complete. The final figure passed visual review and exact rerender. Eighteen additional-seed entries remain deferred and all full-study claims remain null. See `results/final/REPLICATION.md` and `results/final/replication-completion-verification.json`; the focused-test scope and unverified full-suite target are explicitly recorded below.
- **Priority / effort / risk:** P1 / L (roughly 1–2 engineering days plus budget-limited compute) / HIGH scientific and schedule risk.
- **Active budget:** $30 total Modal usage for this work, supplied by the user on 2026-11-29; this supersedes the old GCP budget for these plans.
- **Category:** direction / reproducibility.
- **Planned at:** `62f7326`, 2026-11-29.
- **Depends on:** Plan 004's scope/protocol and Plan 001's prediction artifact contract. Develop training independently; final comparison follows Plan 001's real inference. Do not wait for both entire plans to be DONE before starting.
- **Workspace:** `/home/davidx/Downloads/ml4fg-project`; run commands from the root.

## Why this matters

One seed of each transformer on one validation fold cannot distinguish an architectural benefit from seed variation. Complete the declared PBMC run matrix and compare cross-attention with both the cheaper adaLN model and XChrom given the same TF input. A negative or inconclusive result is a completed experiment, not a reason to add favourable seeds or change the endpoint.

## Current state and constraints

Execution update (2026-11-29): the three original fold-1/seed-0 checkpoints and all three processed folds have been recovered and verified from GCS. Plan 001's test predictions already exist and are reused without another inference pass. New work uses `results/final/protocol-replication.json` and the `pbmc-replication` namespace; the original `protocol.json` and frozen selection remain immutable. The historical observations below describe the starting point.

The completed ten-step T4 pilot measured representative training, full chr16 validation and checkpoint persistence for all three models. L4 never obtained a worker; its failed attempt supplies no throughput measurement and remains in the cost ledger. The frozen tier is now **nine seed-0 runs across all three folds**, with the three old runs reused and six new runs selected. **All 18 seed-1/seed-2 reference runs are deferred.** The finite queue is running; selected coverage is not completed coverage, and no additional seed uncertainty has yet been measured.

The six new runs have **24 bounded jobs and 18.15 cumulative training-loop hours**. Per-run caps are fold-2/fold-3 cross-attention **4.50/6.25 h**, adaLN **2.55/3.65 h**, and TF-input XChrom **0.60/0.60 h**. Transformer chunks add at most 0.85 h to fixed cumulative targets; XChrom uses one chunk per run. The exact finite timeout/reservation schedule is in [the active budget](../docs/BUDGET.md). Training reserves **$19.3321032**; prior evaluation and all pilot bounds plus **$5 inference/interpretation and $3 contingency** total **$28.27399634**, leaving **$1.72600366** below the $30 ceiling. These are prospective bounds, not final billed charges or convergence claims. Selection used timing and coverage only.

- `scripts/fold1_runs.py:44,70,95–96` ties the runner to one fold:

  ```python
  FOLD, DATA_SEED, PATIENCE = 1, 0, 10
  name = f"fold1_{args.model}" + (f"_s{args.seed}" if args.seed else "")
  # Production runs also assert the fold-1 oracle BCE is 0.2355.
  ```

- `train.fold_data` and `train_xchrom.gate_data` already accept a loaded fold. Reuse these and the trainers rather than duplicating optimization code. Set the seed before constructing weights, as the current runner does.
- Resume guards are incomplete identities: `src/ml4fg/train.py:196` uses only `lr`, `warmup_steps`, `seed`, `pairs_shape`; `src/ml4fg/train_xchrom.py:106` uses only `lr`, `batch`, `seed`, `y_shape`. Separate directories currently distinguish augmentation/dropout. A new runner must also reject wrong fold, TF order, preprocessing, or model even if tensor shapes match.
- `metrics.py:374–379` silently intersects seeds across every supplied model:

  ```python
  seeds = sorted(set.intersection(*(set(d) for d in logits_by_model.values())))
  assert seeds, "no seed shared by every model"
  return {m: np.mean([sigmoid(d[s]) for s in seeds], 0)
          for m, d in logits_by_model.items()}
  ```

  Keep the one-seed RNA-input XChrom outside this call for the primary trio, or it drops the extra primary seeds.
- `metrics.paired_bootstrap` already implements the registered cross-fitted contrast, resampling metacells within held-out/seen strata and resampling regions jointly for both models. Defaults are 10,000 replicates, seed 0, 20 fixed cross-fit assignments, and 2,000 selected differential regions. `fold_win` requires the paired-difference CI lower bound >0; `overall_claim` requires wins in at least two of three PBMC folds. Preserve these definitions and report the two comparisons separately, without a family-wise claim.
- Saved fold-1 reports show `main_reg` at 12.0000 training hours, budget stopped at 22 passes; `adaln_reg` at 6.6812 hours, patience stopped at 20; `xchrom_tf` at 1.2036 hours, patience stopped at 40. `xchrom_s1` is RNA-input XChrom, not TF-input seed 1. Their selected checkpoints and all three processed folds are now restored locally.
- Use the restored `.venv/bin/python` (Python 3.12) for the scientific commands below. The separate Modal CLI runs under Python 3.10; its hashing compatibility regression is covered. The original implementation steps below remain a reference; current completion is recorded above and in the checklist.

## Scope and git boundary

Create `scripts/final_runs.py`, `scripts/final_compare.py`, a thin `scripts/modal_final.py` adapter, a pinned `env/modal-requirements.txt`, `tests/test_final_runs.py`, `tests/test_final_compare.py`, and, only if needed for shared pure functions, `src/ml4fg/final_runs.py`. Produce `results/phase7/{experiment_id}/run_manifest.json`, `results/phase7/{experiment_id}/budget.json`, a cumulative `results/phase7/modal_usage.json`, per-run reports, and final comparisons. Update `docs/BUDGET.md`, final-run instructions in `README.md`, and this plan's index status.

Keep `scripts/fold1_runs.py`, historical result files, `scripts/phase4_budget.py`, existing trainer behavior, and statistical definitions unchanged. Do not implement bone marrow/scBasset or a general cloud job framework here. Use existing checkpoint copying/resume utilities with explicit identity checks. A new implementation branch uses `codex/`; keep this work in its own logical commit, e.g. `PBMC replication: run matched folds and quantify uncertainty`. No push is implied.

The implemented orchestration additionally uses `scripts/replication_queue.py` for the immutable finite job list, `scripts/replication_dispatch.py` for verified result/checkpoint collection, and `scripts/reuse_final_predictions.py` for byte-identical transfer of the old saved logits into a new frozen selection. Reuse requires matching checkpoint, ordered data, registered endpoint/inference configuration and source evidence; it performs no scoring or inference and preserves source artifacts.

## Steps

### 1. Materialize the protocol as a run manifest

Plan 004 defines `results/final/protocol.json`. The original target is folds 1,2,3 × `main_reg`, `adaln_reg`, `xchrom_tf` × training seeds 0,1,2: **27 runs**, which is a stretch target, not a $30 commitment. Enumerate all 27 as the reference matrix, but distinguish `selected_for_budget` from `deferred_budget` before test scoring. Default priority is recovered fold-1 seed-0 checkpoints, then one matched trio on folds 2 and 3, then additional matched seeds if the measured Modal pilot admits them. If all-fold coverage cannot fit, use a matched fold-1 seed-1 trio when affordable to study seed sensitivity, label the study partial, and make no three-fold claim. Never start a bundle unless its whole matched trio plus reserved evaluation costs fit. Choose the tier using cost/coverage, never test performance. Optional RNA-input XChrom and metacell-seed robustness come after the core and are excluded from primary averaging. Data/metacell splits stay fixed across training seeds.

Write `results/phase7/{experiment_id}/run_manifest.json` with schema/protocol hash and one unique `(dataset, fold, model, seed, data_identity)` entry per run. Here required entries are those selected for the budget; the 27-entry reference inventory remains visible for claim coverage. Each entry records required/optional/deferred status, immutable scientific settings, mutable resource limits, input/TF fingerprints, intended paths, run status, actual stop reason, checkpoint/report hashes, and reuse provenance. Separate planned settings from measurements. Use states such as `planned`, `running`, `complete`, `budget_stopped`, `failed`, and `reused`; do not mark a missing checkpoint complete because its JSON report exists.

These are **new CLI contracts to implement**:

```bash
python -I scripts/final_runs.py --protocol results/final/protocol.json --dry-run
python -I scripts/final_runs.py --protocol results/final/protocol.json --check-manifest
python -I scripts/final_runs.py --protocol results/final/protocol.json --check-budget
```

Dry-run writes/validates plans only, not models; check modes are read-only. Repeating them must not discard existing measured statuses. Missing protocol inputs or conflicts fail clearly.

**Verify:** `python -m pytest -q tests/test_final_runs.py -k manifest`; expected: 27 distinct reference entries with explicit selected/deferred statuses; selected bundles are matched across the trio; duplicates, incompatible protocol changes and accidental inclusion of RNA XChrom in the primary trio fail; no trainer/test-scoring function is called.

### 2. Add an explicit final-run path and safe resume

Implement `python -I scripts/final_runs.py --protocol results/final/protocol.json --fold 2 --model main_reg --seed 1` with resource limits read from the protocol/manifest. It must require all production inputs; missing limits or an incomplete budget gate fail before training. Use `T.fold_data`, `tx.gate_data`, `T.Trainer`, `tx.train`, and `Checkpoints` with the existing patience 10, validation-metacells × chr16 checkpoint selection, optimizer schedules, and regularized settings. Compute the selected fold's baseline rather than asserting 0.2355. Training never invokes the final evaluator.

Paths are `results/phase7/{experiment_id}/pbmc/fold{f}/{model}/seed{s}.json` for reports and `data/processed/phase7/{experiment_id}/pbmc/fold{f}/{model}/seed{s}/` for checkpoints. Add an identity sidecar checked **before** the trainers can load/save: protocol experiment ID, fold, model, seed, processed-data/TF fingerprints, architecture, augmentation/dropout/input kind, and code provenance. Resource-limit extensions permitted by the frozen protocol do not change the scientific identity; changed scientific settings require a new run ID.

Use the atomic existing checkpoint writer. A corrupt newest file may fall back to a valid previous file only within the same verified run. If a manifest says resume but all files are missing/corrupt, fail rather than silently restarting. Record mirror-copy failures and never call a local-only checkpoint mirrored. Legacy import requires exact checkpoint/report/code/data provenance; keep the original reports immutable and record imported source paths. Restored `main_reg` needs continuation if the chosen protocol requires patience completion; its current budget stop is not convergence.

A `--smoke STEPS --dir <temporary-directory>` mode must use CPU synthetic fixtures or explicitly declared small validation inputs, never production result paths. Preserve training seed effects on weights, sampling and augmentation while keeping preprocessing fixed.

The Modal adapter only supplies a pinned Python/CUDA image, verified source and processed-artifact mounts, explicit GPU/CPU/RAM limits, bounded task duration and a persistent checkpoint Volume; it invokes the same runner. Restore artifacts outside a paid GPU call, avoiding billing GPU time for downloads. No GCP VM provisioning or restart loop is needed. Persist checkpoints to the Volume explicitly at checkpoint boundaries and verify recovery in a separate short invocation; local `fsync` alone is not a remote durability guarantee. Use one active worker and no automatic unbounded retries. Add offline adapter tests for budget reservation, timeout, failure accounting and checkpoint-commit callbacks; a remote smoke/pilot is the execution-stage check. Consult the current [Modal GPU](https://modal.com/docs/guide/gpu) and [Volume](https://modal.com/docs/guide/volumes) documentation when implementing the pinned SDK adapter.

**Verify:** `python -m pytest -q tests/test_final_runs.py tests/test_train.py tests/test_train_xchrom.py tests/test_checkpoint.py`; expected: cross-fold path isolation, same-shape wrong-identity rejection, reproducible interruption/resume, missing-checkpoint failure, and smoke isolation pass. Use existing deterministic resume tests as exemplars rather than asserting only config strings.

### 3. Recalculate time and spending before any paid execution

Populate `results/phase7/{experiment_id}/budget.json` from the actual manifest, measured report durations, remaining steps, and verified reuse. Preserve stop reasons. The active ceiling is **$30 total Modal usage**, including GPU, CPU, RAM, storage, transfers, failed calls and retries. Keep a cumulative project ledger across November and December; monthly credit resets do not expand this user budget. Historical GCP billing and its $80/$200 rules do not govern or add funding to this plan.

Proposed reservations are **$2 pilot/setup, $20 training, $5 final inference/interpretation/export, $3 contingency**. These are maxima, not spending targets; unused funds remain unspent. Do unit tests, data inspection, table generation and feasible bootstrap on local CPU. Debit every Modal task from the same ledger across Plans 001–003. Reconcile billed/estimated usage before admitting another job and reserve its full timeout cost plus remaining export/checkpoint overhead; training-loop `max_hours` alone excludes paid loading/scoring and is insufficient. Start no new work after $27 committed/estimated usage; preserve the final $3 for pending charges/recovery, with $30 the absolute ceiling.

The official [Modal pricing page](https://modal.com/pricing), checked 2026-11-29, lists T4 at $0.5904/GPU-hour and L4 at $0.7992, plus CPU $0.04716/physical-core-hour and RAM $0.007992/GiB-hour. As a sizing example, 2 physical CPU cores + 8 GiB add $0.158256/hour: T4 then costs about $0.748656/hour and L4 $0.957456/hour before other charges or higher actual resource use. Recheck rates and measured allocation at execution time. Do not assume higher-priced GPUs are faster for this model without a pilot.

The implemented pilot entrypoint is `modal run scripts/modal_final.py --job <reserved-job.json>` with `mode: "pilot"`; this keeps GPU dispatch and reservation validation together instead of duplicating them in the local training CLI. It may use a draft protocol only after data identity, scratch destinations, resource/timeout bounds and the $2 reservation are resolved. It requires neither the final selected matrix nor final training caps. Production training, selection freezing and test access require the fully frozen protocol. Pilot outputs go to ignored scratch paths plus tracked timing/cost metadata, never production checkpoints. Use at most $2 to measure short representative T4/L4 training steps, validation, memory and load/checkpoint overhead; use scratch checkpoints and fixed validation inputs, never test scores. Select by projected **cost per complete matched comparison**, not raw throughput alone. With the $20 training reservation, the sizing example buys about 26.7 T4 hours or 20.9 L4 hours; actual capacity depends on the measured workload. Explicitly defer work beyond that measured envelope rather than consuming the inference reserve.

Modal's [budget documentation](https://modal.com/docs/guide/budgets) distinguishes monthly workspace usage caps before credits from net-spend limits; environment caps are plan-dependent and compute-only. Inspect the available workspace controls when execution begins, but do not rely on credits, a monthly cap, or a compute-only environment cap as the entire project ledger, and do not change a shared workspace limit unilaterally.

For scale only, extrapolating the recorded fold-1 stopping lengths across 260/191/265 training metacells yields approximately **164.3 training hours** for the 27-run trio, or **144.4 additional hours** if the three existing seed-0 runs qualify for reuse. This is an inferred scenario, not convergence timing: main_reg was budget stopped, and preparation/inference/bootstrap/preemptions are excluded. A convergence scenario may require more time. Do not promise the full matrix by December 2 on one serial T4.

At those illustrative T4 resources, 144.4 additional historical T4 training hours would cost about $108 before overhead, so the full reference matrix does not fit $30 at the previously observed throughput. A faster measured Modal configuration could change this estimate; do not assume a speedup. Select and record the feasible tier before test scoring. Planning and dry-run do not launch compute; a later execution request can use the already-stated $30 cap without re-asking for that same budget.

**Verify:** `--check-budget` exits nonzero with missing current price/usage or insufficient reserved headroom; fixtures credit reuse only for verified checkpoints and account for GPU+CPU+RAM, retries, timeout reservations, and the month boundary without resetting the $30 cap. Completing one budget tier must not silently authorize the next.

### 4. Complete the declared runs, then hand off to final inference

Once execution and its budget are authorized, run one declared entry at a time or through an existing bounded driver. Record validation curves and stop reasons. No extra seeds chosen after inspecting test performance. If a seed fails, rerun it; any unavoidable matched seed reduction follows an explicit prospective protocol amendment and affects all primary models equally. An incomplete feedback snapshot remains incomplete.

The same experiment ID namespaces the manifest, report and checkpoint roots so a scientific amendment cannot collide with old runs. The cumulative ledger `results/phase7/modal_usage.json` stays above those roots and is never reset for a new experiment. After the inventory passes checks, Plan 001 freezes `results/final/experiments/{experiment_id}/snapshots/{snapshot}/model_selection.json` and produces saved logits at `results/final/experiments/{experiment_id}/snapshots/{snapshot}/pbmc/fold{f}/preds/{model}_s{seed}.npz` with ordered unit/region IDs and tracked hash/provenance sidecars. Do not start the bootstrap from validation metrics or from per-seed summary scores.

**Verify:** `--check-manifest` reports every required entry either verified complete/reused under the completion rule or explicitly missing/incomplete. Complete-study mode additionally requires the entire reference matrix; completing a smaller budget tier alone never enables the full-study claim. Plan 001's freeze refuses inconsistent checkpoint metadata.

### 5. Bootstrap paired comparisons from frozen predictions

Implement the import-safe command:

```bash
python -I scripts/final_compare.py --protocol results/final/protocol.json --selection results/final/experiments/pbmc-final/snapshots/final-2026-12-09/model_selection.json
```

Read Plan 001's exact NPZ and metadata contract: finite logits, unit/region IDs, column split map, fold/model/seed, data/TF identities and checkpoint/selection/protocol hashes. Reject reordered IDs or conflicting hashes rather than trusting equal shapes. Load the exact hash-verified processed fold via `load_fold`, reuse Plan 001's combined-grid builder for observed fractions and unit metadata (`cell_type`, `heldout`, `n_cells`), and verify their IDs/fingerprints against the predictions. Select **combined seen and held-out test metacells × chr8/chr9** in the registered order. Validate the primary seed set before `metrics.seed_average`; average sigmoid probabilities, never logits, correlations, or seed p-values. Ordinary RNA-input XChrom remains descriptive.

Call `paired_bootstrap` for `main_reg − xchrom_tf` and `main_reg − adaln_reg`, preserving the existing constants and cross-fit/statistic. Time a 100-replicate diagnostic in a separate scratch output, estimate runtime, then run each registered 10,000-replicate comparison. Diagnostic output must never become a final result. Surface undefined replicates and fail complete-study claims if the endpoint/CI is nonfinite.

Write `results/final/experiments/{experiment_id}/snapshots/{snapshot}/primary_comparisons.json` and `.tsv`: experiment/protocol/selection hashes, model pair, fold, lineage, point estimates, paired-difference CI, per-model descriptive intervals, included/excluded seed IDs and reasons, replicate/cross-fit parameters, undefined counts, fold win and overall outcome. The full study has six pairwise rows. Compute overall claims separately for each comparison using exactly three distinct folds. Zero CI lower bound is not a win.

Default mode refuses missing budget-selected seeds/folds. A completed reduced tier is accepted but automatically **descriptive only** because the reference matrix is incomplete. `--allow-incomplete` additionally permits missing selected entries and emits explicitly descriptive results for available subsets, with `overall_claim: null`, the exact shared seeds and missing inventory; it must not silently promote an intersection to a complete experiment. An input selection already marked descriptive remains so in every comparison, even when its available files share seeds. This is conservative relative to the original allowed matched seed-dropping rule and prevents accidental undercoverage.

**Verify:** `python -m pytest -q tests/test_final_compare.py tests/test_metrics.py`; expected: identical-artifact regeneration, probability averaging, paired resampling, missing/duplicate/reordered IDs, absent seed, extra RNA-XChrom seed, shape-compatible wrong targets/metacell weights, immutable snapshot preservation and incomplete-mode no-claim checks pass. Use the independent bootstrap-copy and paired-difference tests already in `tests/test_metrics.py`.

## Done criteria

- [x] Runner and synthetic integration checks passed before paid execution; the latest combined focused budget/runner/comparison/Modal/dispatcher/queue/reuse suite passed 113 tests in 30.28 seconds.
- [x] Those focused checks include 13 queue tests, 11 dispatcher tests, six prediction-reuse tests, 16 finalizer tests and nine summary tests. The full repository suite has not been rerun for this replication milestone.
- [x] T4 pilot measured and the fixed nine-run tier frozen using cost/coverage: six new runs, 24 chunks, 18.15 loop-hours, with the other 18 reference entries explicitly deferred. The finite queue launched against the frozen protocol and matching ledger reservations.
- [x] Existing fold-1 predictions produced two registered 10,000-replicate comparisons; independent full replay reproduced JSON/TSV byte for byte. Results and verification are in the snapshot's `uncertainty/` appendix.
- [x] The finite finalizer and guarded recovery collected all six new models' outputs and scored folds 2/3. Nine saved arrays, six immutable receipts and recovery/cost links pass the 414-check audit. All six comparisons, full regeneration, summary and owned-volume cleanup subsequently completed at 08:03 UTC on December 1.
- [x] The selected $30 workload is completed or precisely accounted for; all 27 reference entries retain explicit completed/deferred/failed coverage, and no partial study is labelled full replication.
- [x] All available matched comparison rows use the registered 10,000 replicates; the full three-fold/three-seed claim is enabled only with six complete rows and the full declared seed set. Reduced-budget analyses remain descriptive.
- [x] The cumulative Modal ledger, including reserved/pending costs, is <=$30; no extra GCP budget or monthly credit was assumed.
- [x] Frozen predictions reproduce the scientific comparisons exactly, excluding elapsed-time metadata.
- [ ] Original full-suite target remains unverified: `python -m pytest -q -m 'not slow' tests/` has not been rerun. Completion uses the recorded 113 focused checks, three deterministic resume/budget tests, 25 + 34 recovery checks, nine figure tests, actual inference/provenance audits and full comparison replay. The earlier broader evaluation record and environment exclusions remain in `results/final/verification.json`; no full-suite pass is asserted. This artifact-only completion makes no scientific source changes.
- [x] `git diff --exit-code -- results/phase1 results/phase2 results/phase3 results/phase4 results/trackM` exits 0; no legacy data/result has been overwritten.
- [x] Plan index records runner, training and comparison milestones separately until all are complete.

## STOP conditions and maintenance

First run `git diff --stat 62f7326..HEAD -- scripts/fold1_runs.py src/ml4fg/train.py src/ml4fg/train_xchrom.py src/ml4fg/checkpoint.py src/ml4fg/metrics.py docs/DECISIONS.md docs/BUDGET.md` and reconcile changed assumptions. Stop the affected execution if processed artifacts cannot be recovered, provenance cannot be established, the budget gate is unresolved, or test scores have influenced a training choice. Continue synthetic development while awaiting external inputs. Do not recompute Mac-produced metacells on Linux and call them the same run. Keep new run-identity checks at the runner boundary unless a demonstrated defect requires a separately reviewed trainer change. Future seeds or models require protocol/version updates before comparison, not silent directory discovery.
