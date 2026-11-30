# PBMC replication and uncertainty

The fold-1 paired bootstrap is complete using the existing saved predictions, and a second full replay reproduced its JSON and TSV byte for byte. New fold-2/3 training started on 29 November 2026 at 23:46 UTC. **At this implementation milestone, training and the subsequent three-fold evaluation are still in progress.** No existing model inference is being repeated. The [finalization journal](../phase7/pbmc-replication/finalization.json) records subsequent progress and completion. The first fold-2 cross-attention chunk completed 0.850015 training hours and its checkpoints were downloaded and verified. Sleep followed by a host reboot interrupted upload of the next job before any GPU dispatch; the [reconciliation record](../phase7/pbmc-replication/reboot-reconciliation.json) preserves that evidence. The original queue resumed on 30 November at 05:25 UTC with temporary idle/sleep inhibition for its finite lifetime; shutdown or reboot will still interrupt the local controllers.

The [bootstrap appendix](experiments/pbmc-final/snapshots/evaluation-2026-11-29/uncertainty/README.md) reports 10,000 paired replicates per comparison. Cross-attention minus adaLN has a 95% interval of [0.008683, 0.213798]; cross-attention minus TF-input XChrom has [-0.041957, 0.558966]. These are conditional on one fitted seed and one fold. They do not establish training-seed robustness or general superiority.

## Fixed workload

The [frozen protocol](protocol-replication.json) selects nine runs: the three original fold-1/seed-0 models plus six new seed-0 models. All 27 reference entries remain visible in the [manifest](../phase7/pbmc-replication/run_manifest.json); eighteen additional-seed entries are explicitly deferred. No test result determined the workload or training limits.

| New run | Cumulative training-loop cap | Bounded jobs | Maximum reservation |
|---|---:|---:|---:|
| Fold 2 cross-attention | 4.50 h | 6 | $4.804951 |
| Fold 2 adaLN | 2.55 h | 3 | $2.627072 |
| Fold 2 TF-input XChrom | 0.60 h | 1 | $0.688527 |
| Fold 3 cross-attention | 6.25 h | 8 | $6.593766 |
| Fold 3 adaLN | 3.65 h | 5 | $3.929260 |
| Fold 3 TF-input XChrom | 0.60 h | 1 | $0.688527 |
| **Total** | **18.15 h** | **24** | **$19.332103** |

The measured T4 pilot determines these prospective time limits. An L4 capacity attempt failed before obtaining a worker and is conservatively accounted for. Each production call requests one T4, two CPU cores and 8 GiB RAM. Transformer calls add at most 0.85 hours toward their fixed cumulative cap; XChrom receives one 0.60-hour call per fold. Each timeout includes 540 seconds beyond its planned training increment, and each reservation also includes 120 seconds startup, 10 seconds shutdown and $0.10 overhead. Existing patience 10, maximum 50 passes, training settings and validation-BCE checkpoint selection are unchanged. A time limit may end training earlier than patience; it does not establish convergence.

This tier provides about 57–58% of the original fold-1 stopping effort under the pilot extrapolation. The new models may be undertrained, and their training duration differs from the reused fold-1 models. Actual validation curves and stop reasons must accompany any cross-fold comparison. One seed per fold cannot measure training-seed variation. Completing this reduced tier will not enable the full 27-run study claim.

The [prospective budget](../phase7/pbmc-replication/budget.json) accounts for **$28.273996** including the prior evaluation allowance, all pilot bounds, all training reservations, $5 for final inference and $3 contingency. That leaves $1.726004 below the cumulative $30 ceiling. These are reservations, not measured charges. The [live ledger](../phase7/modal_usage.json) reconciles each completed call; freed reservations do not automatically authorize more work.

## Execution and collection

The finite [job plan](../phase7/pbmc-replication/job_plan.json) was admitted in full before dispatch. `scripts/replication_queue.py` executes it sequentially, checks frozen source/data/protocol identity, and resumes only verified checkpoints. Checkpoints are committed to the Modal volume during training. After each job, `scripts/replication_dispatch.py` downloads and verifies the latest two checkpoints and the report, preserves an immutable per-job report, updates the manifest and reconciles the ledger. Training and finalization run from local processes; keeping this machine available is necessary for later dispatches, collection and CPU analysis. Frozen scientific source and driver files must remain unchanged until completion.

The ignored local queue journal is `data/recovery_reports/replication-<job-plan-sha256-first20>.queue.json`; the launch record and top-level log are `data/recovery_reports/replication-queue-launch.json` and `replication-queue.log`. These identify the current process and job. Do not launch a duplicate queue. An ambiguous or failed dispatch stops the queue and retains its reservation for explicit reconciliation; no automatic retry occurs.

`scripts/replication_finalize.py` waits for this exact finite queue, with a 48-hour maximum wait. It then checks all terminal job receipts and each final cumulative run cap or valid patience/backstop before freezing a new selection. An intermediate budget-stopped checkpoint alone cannot pass this completion gate. The original three prediction arrays are copied through the verified reuse helper, and the old fold-1 evaluation remains referenced unchanged. Only the six new models use GPU inference, with a combined $1.885193 reservation inside the protected $5 allocation.

After inference, the finalizer scores folds 2 and 3 locally, runs all six registered paired comparisons, and performs a second complete CPU bootstrap to verify byte-identical JSON/TSV regeneration. It produces `results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/SUMMARY.md`, with training stop reasons, conditional intervals, artifact fingerprints and a cost snapshot. These later results are not yet available at this milestone. After rechecking the local checkpoints and predictions, it removes only the two task-owned temporary Modal volumes. Any failure retains the relevant artifacts and budget liability for explicit reconciliation.

## Verification

### Interrupted-call recovery, 30 November 2026

After 13 of 24 chunks completed, the host suspended at 15:58:47 UTC. Modal cancelled fold-3 adaLN chunk 3 after the local client disconnected; both controllers stopped. The original call is retained as cancelled, with its full $0.8756908 reservation accounted for. Its failed CLI record is preserved unchanged; it is not a completed training chunk.

The independently retrieved durable checkpoint `ckpt-000011.pt` passed run-identity, configuration, optimizer/scaler/RNG payload, history-prefix, step and cumulative-hour checks against the previously acknowledged checkpoint. It restores step 131160 and 1.857432912 training-loop hours. Work after that saved state is not restored progress. A separately identified recovery job resumes it to the unchanged 2.55-hour chunk cap, with a 3034-second timeout and $0.75798544 reservation. At recovery launch, all accounted/reserved costs plus the protected $5 inference and $3 contingency total $27.577695157. These remain conservative bounds, not a finalized invoice.

The [recovery plan and original evidence](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/recovery-plan.json) preserve the original attempt, source and driver hashes, stopped-app proof, budget and checkpoint provenance. The [recovery journal](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/status.json) records current progress. The bounded continuation verifies the new report and checkpoints before linking the cancelled plan entry to its separate recovery receipt and restarting the original queue at index 14. No original job outcome or checkpoint acknowledgement is invented. **Recovery and the remaining study are not complete at this commit.**

The unchanged drivers now receive `scripts/modal_detached.sh` through their existing `--modal` option. It adds Modal's documented `--detach` flag to `run`, so a local disconnect does not cancel the already bounded remote call; volume commands pass through unchanged. Function timeouts, one-worker accounting and no retries remain enforced. The local controller still has to return to collect results and launch subsequent chunks, and collection failure still stops progress for reconciliation. Argument-boundary checks, real CLI help and independent recovery review passed. The frozen scientific source and driver files are unchanged.

The [verification record](../phase7/pbmc-replication/verification.json) records 113 passing focused tests for the runner, budget, comparison, Modal adapter, dispatcher, finite queue and prediction reuse. Three existing deterministic resume/budget-stop tests also passed. This is not a full-suite pass claim. The original evaluation's broader test record remains in [verification.json](verification.json).
