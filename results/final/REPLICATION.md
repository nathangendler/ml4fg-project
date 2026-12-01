# PBMC replication and uncertainty

**All six new inference runs completed and were collected by 03:36 UTC on 1 December 2026.** The nine-run [selection](experiments/pbmc-replication/snapshots/replication-2026-11-30/model_selection.json) is frozen, original fold-1 predictions were reused unchanged, and folds 2/3 have saved evaluation JSON and score tables. The [414-check audit](../phase7/pbmc-replication/recoveries/inference-collection-2026-12-01T0253Z/inference-completion-verification.json) verifies all nine saved prediction arrays, six new inference receipts, checkpoint/report identities, recovery links and retained failure costs. Three-fold paired comparisons, full regeneration verification and volume cleanup are still running locally; inference completion alone is not finalization completion. The [finalization journal](../phase7/pbmc-replication/finalization.json) records current progress.

All six new training runs reached their declared limits, and the 24-entry queue completed at about 00:54 UTC. Training began on 29 November at 23:46 UTC; its reboot interruption and later cancelled-call recovery remain preserved in their separate records below. Five new validation replays match the recorded historical BCE exactly; fold-3 adaLN differs by 2.98e-8. All six pass the frozen 0.001 tolerance; the largest FP32 difference is 4.43e-6. The earlier fold-1 paired bootstrap and byte-identical replay remain complete.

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

The new `scripts/plot_replication_evaluation.py` renderer passed nine focused tests and synthetic visual review. It reads only saved JSON and requires the completed finalization index, verified comparison replay and owned-volume cleanup before producing a three-fold paired-interval/Pearson figure. It preserves undefined results and labels the single seed, conditional intervals, unequal training durations and budget stops. No final figure has been rendered yet. After finalization, run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -I scripts/plot_replication_evaluation.py \
  --selection results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/model_selection.json
```

Outputs are PNG, SVG and a deterministic provenance receipt under `figures/final/replication-2026-11-30/`. Final visual review and byte-identical regeneration remain required; the synthetic check is not a final result. See [renderer verification](replication-figure-verification.json).

### Collecting completed inference, 1 December 2026

The retry completed remotely and saved predictions, metadata and validation replay at about 02:14 UTC. Its local client then failed to deserialize the returned `torch.__version__` object because the isolated CLI lacked PyTorch. The [collection recovery](../phase7/pbmc-replication/recoveries/inference-collection-2026-12-01T0253Z/README.md) preserves the code-1 CLI traceback and previous failed attempt. Downloaded outputs passed the unchanged finalizer validator against the frozen selection and checkpoint; historical-precision validation BCE matches exactly. **This inference will not be repeated.**

The isolated client now includes CPU PyTorch, with an offline reproduction of the missing-module failure and passing return-deserialization, JSON and round-trip checks afterward. No scientific source or remote environment changed. `scripts/replication_collect_finalization.py` passed 34 focused tests, independent review and read-only admission, then launched at 03:06 UTC. It collects the existing artifacts and retains the retry's full $0.3141988 cost, then permits only the five untouched original reservations and the existing CPU finalization sequence. The new admission links the earlier recovery and both failed CLI records; successful artifact collection does not erase the return code. No additional GPU reservation is needed, so the protected total remains $26.40526542 before the remaining calls reconcile. The recovery's `status.json` and the canonical finalization journal distinguish collection, continuing evaluation and actual completion.

### Inference client recovery, 1 December 2026

The first new inference call, fold-2 cross-attention, failed locally with a Modal client `_transport` error at 01:02:52 UTC. Its detached remote input was subsequently cancelled and the app stopped at 01:04:26 UTC. The validation replay passed exactly at historical precision, but no test predictions or metadata survived. The [recovery evidence](../phase7/pbmc-replication/recoveries/inference-client-2026-12-01T0102Z/README.md) preserves the original failed journal, CLI/remote logs and partial validation artifact. Only that partial remote validation file was removed after archival; no completed inference was discarded.

Released Modal 1.6.4 includes the closed-connection fix reproduced by five offline regression checks. It is installed in a separate command-line environment, with package/source hashes and read-only authentication checks recorded. The original scientific environment, frozen selection, drivers and image package settings remain intact. The historical failure's exact keepalive trigger is inferred because its CLI did not retain a full traceback.

The separate guarded continuation `scripts/replication_resume_finalization.py` passed 25 focused tests and read-only admission. At 02:04 UTC it started one uniquely identified 900-second retry for the missing new-model output, followed by the five untouched reserved jobs and the original local scoring/bootstrap/replay/cleanup sequence. It retains the failed call's full **$0.3141988** liability and reserves another **$0.3141988** for that retry; no automatic retry is enabled. Its exclusive recovery journal, process record and six-hour outer limit prevent duplicate or indefinite continuation. The protected total at admission is **$26.40526542**, including the remaining inference allocation and $3 contingency, under the same cumulative $30 cap across months. This is conservative accounting, not a finalized invoice.

This recovery is not a completed three-fold result. Original fold-1 model inference remains excluded, and final interpretation still waits for verified evaluation completion.

### Interrupted-call recovery, 30 November 2026

After 13 of 24 chunks completed, the host suspended at 15:58:47 UTC. Modal cancelled fold-3 adaLN chunk 3 after the local client disconnected; both controllers stopped. The original call is retained as cancelled, with its full $0.8756908 reservation accounted for. Its failed CLI record is preserved unchanged; it is not a completed training chunk.

The independently retrieved durable checkpoint `ckpt-000011.pt` passed run-identity, configuration, optimizer/scaler/RNG payload, history-prefix, step and cumulative-hour checks against the previously acknowledged checkpoint. It restores step 131160 and 1.857432912 training-loop hours. Work after that saved state is not restored progress. A separately identified recovery job resumes it to the unchanged 2.55-hour chunk cap, with a 3034-second timeout and $0.75798544 reservation. At recovery launch, all accounted/reserved costs plus the protected $5 inference and $3 contingency total $27.577695157. These remain conservative bounds, not a finalized invoice.

The [recovery plan and original evidence](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/recovery-plan.json) preserve the original attempt, source and driver hashes, stopped-app proof, budget and checkpoint provenance. The [recovery journal](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/status.json) records current progress. The bounded continuation verifies the new report and checkpoints before linking the cancelled plan entry to its separate recovery receipt and restarting the original queue at index 14. No original job outcome or checkpoint acknowledgement is invented. **Recovery completed at 17:40:45 UTC and the original queue resumed at index 14 (the fifteenth planned chunk).** The [completion receipt](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/completion.json) and [independent verification](../phase7/pbmc-replication/recoveries/cancellation-2026-11-30T1600Z/completion-verification.json) link the cancelled entry, separate recovery dispatch, immutable outcome, report and checkpoint. The restored run reached 2.550007803 cumulative hours; its final run cap remains 3.65 hours. The cancelled attempt retains its full cost, while recovery accounts for $0.638606474 pending final billing. At 17:48 UTC the protected total was $27.458316191. The remaining training, final test analyses and interpretation are still in progress.

The unchanged drivers now receive `scripts/modal_detached.sh` through their existing `--modal` option. It adds Modal's documented `--detach` flag to `run`, so a local disconnect does not cancel the already bounded remote call; volume commands pass through unchanged. Function timeouts, one-worker accounting and no retries remain enforced. The local controller still has to return to collect results and launch subsequent chunks, and collection failure still stops progress for reconciliation. Argument-boundary checks, real CLI help and independent recovery review passed. The frozen scientific source and driver files are unchanged.

The [verification record](../phase7/pbmc-replication/verification.json) records 113 passing focused tests for the runner, budget, comparison, Modal adapter, dispatcher, finite queue and prediction reuse. Three existing deterministic resume/budget-stop tests also passed. This is not a full-suite pass claim. The original evaluation's broader test record remains in [verification.json](verification.json).
