# Budget

## 2026-12-01 interpretation completion

The final controlled interpretation completed one T4 job in 531.826 remote seconds, and all three folds were collected and independently verified. Its conservative accounted cost is **$0.302670043**, reconciled within the original $0.8756908 reservation. The owned interpretation volume is deleted; no paid worker or pending dispatch remains. The cumulative ledger now accounts for **$20.217860758**, retains **$3.187404662** in the inference/interpretation allocation and **$3** contingency, for the unchanged **$26.40526542** protected total under $30. Reporting and regeneration ran locally. These are conservative bounds pending final billing; the remaining money does not reopen deferred experiments. See [the inference audit](../results/interpretability/pbmc-controlled-2026-11-30/inference-verification.json).

## 2026-12-01 replication finalization

The selected nine-run tier, six paired comparisons and full CPU replay completed at 08:03 UTC. Both task-owned replication/evaluation volumes were deleted after local artifacts were reverified. The [completion cost snapshot](../results/final/experiments/pbmc-replication/snapshots/replication-2026-11-30/cost_at_completion.json) retains **$19.915190715** accounted, **$3.490074705** protected for inference/interpretation and **$3** contingency: **$26.40526542** in total under the same cumulative $30 cap. The planned bounded interpretation job is the next paid step; no additional training or reference seeds are admitted. These remain conservative bounds pending billing.

## 2026-12-01 inference completion update

All six new inference jobs were collected by 03:36 UTC. At 04:19 UTC, the [verified ledger snapshot](../results/phase7/pbmc-replication/recoveries/inference-collection-2026-12-01T0253Z/inference-completion-verification.json) accounted for **$19.915190715**: earlier evaluation allowance $0.50, pilots $0.44189314, training $17.46337228 and inference $1.509925295. This includes the separate failed inference attempt and collected retry at their full $0.3141988 bounds each. No paid worker is active; CPU comparisons and replay run locally.

The unspent protected inference/interpretation allocation is **$3.490074705**. Including it and $3 contingency gives the unchanged **$26.40526542** protected total, leaving $3.59473458 outside those protections under the cumulative $30 ceiling. The planned $0.8756908 interpretation job fits within the protected allocation but has not yet been dispatched. These remain conservative accounted bounds, not a finalized invoice; deferred work is not reopened by released bounds.

## 2026-12-01 inference recovery update

At 02:58 UTC, the retry's three saved outputs passed local verification. Remote inference had completed successfully; its CLI failed afterward while decoding a PyTorch version object. The [collection continuation](../results/phase7/pbmc-replication/recoveries/inference-collection-2026-12-01T0253Z/README.md) closes that existing reservation at its full $0.3141988 bound without another inference call or reservation. Only the five untouched reservations remain for GPU evaluation. The previous failed-call liability remains separate; collection changes no allocation or protected total below.

The 24-entry training queue is complete. The first new inference call failed in the local Modal client and was subsequently cancelled remotely before publishing test predictions. Its entire $0.3141988 reservation remains accounted for. A distinct 900-second recovery call reserves another $0.3141988; the five untouched inference reservations remain intact. The original fold-1 predictions continue to be reused without model inference.

At recovery admission (02:04 UTC), conservative costs and outstanding reservations total **$20.60465702**: prior allowance $0.50, pilots $0.44189314, training $17.46337228 and inference $2.19939160. The remaining inference allocation is $2.80060840. Including that allocation and $3 contingency gives **$26.40526542**, leaving $3.59473458 outside these protections. The planned $0.8756908 interpretation bound fits inside the remaining inference allocation, subject to its completion and budget gates. All amounts include failed attempts and remain bounds pending final billing; December credits do not replenish the cumulative $30 cap.

Official rates were rechecked on December 1 and match the existing budget model. The [admitted recovery plan](../results/phase7/pbmc-replication/recoveries/inference-client-2026-12-01T0102Z/plan.json) binds these inputs to the exact stopped-app evidence, frozen selection and isolated, verified Modal 1.6.4 client. The continuation permits one active worker, no automatic retry, and a six-hour outer limit. See [the replication record](../results/final/REPLICATION.md) for actual progress; this admission is not evidence of completed final inference.

## Active final-project budget — 2026-11-29

The user authorized **$30 cumulative Modal usage** for the final-project work. The historical GCP amounts below do not extend this allowance. The project ledger is `results/phase7/modal_usage.json`; credits and a new billing month never reset it.

Replication uses at most $2 for pilots, $20 for training, and $5 for final inference/interpretation, while retaining $3 for pending charges and recovery. These are ceilings, not spending targets. The earlier evaluation's $0.50 allowance is retained until billing settles, so the remaining allocations are also constrained by that prior expense. The budget gate admits one active GPU worker, reserves each full timeout plus startup, shutdown, and transfer/storage overhead, and retains failed-call liability. No new work starts above $27 committed or estimated usage.

Current [Modal prices](https://modal.com/pricing), checked 2026-11-29, are $0.000164/second for T4 and $0.000222/second for L4, plus $0.0000131/physical-core-second and $0.00000222/GiB-second. Jobs cap CPU at two cores and RAM at 8 GiB, making the compute rates $0.748656/hour and $0.957456/hour respectively. Each reservation also includes 120 seconds startup, 10 seconds shutdown, and at least $0.10 for storage/transfer overhead. Workspace counters are observations, not a finalized project invoice.

The matched three-model T4 pilot completed ten scratch training steps and full chr16 validation. The first T4 attempt failed locally before inference; the L4 attempt never obtained a GPU worker and supplies no throughput measurement. All three attempts retain conservative charge bounds. Pilot weights are never final checkpoints. The fixed workload below uses timing and coverage only, before new test access. Bootstrap calculations run locally on saved predictions.

### Fixed T4 replication workload

The frozen tier selects all nine seed-0 runs across three models and three PBMC folds. Reuse the three verified fold-1 checkpoints and saved predictions without reevaluation; train the six fold-2/fold-3 entries below. The 18 seed-1/seed-2 reference entries remain explicitly deferred. The finite queue launched at 23:46 UTC on 2026-11-29; training and new test comparisons are not completed.

The [T4 pilot](../results/phase7/modal_jobs/replication-pilot-t4-2.json) measured median training steps after the first step of 0.08060 seconds for cross-attention, 0.05104 for adaLN, and 0.13300 for XChrom. Fold-1 projected full training passes were 1,728.74, 1,094.64 and 87.78 seconds respectively; these are projections from ten steps, not measured convergence times. Preparation took about 5–8 seconds per model, full validation 0.81–2.86 seconds, and checkpoint persistence about 4–5 seconds. Transformer fold sizing accounts for the recorded 191 and 265 training metacells on folds 2 and 3. XChrom receives no assumed cell-count speedup.

| New seed-0 run | Cumulative loop cap | Finite function timeouts | Maximum reservation |
|---|---:|---|---:|
| Fold 2 cross-attention | 4.50 h | 5 × 3,600 s + 1,440 s | $4.8049512 |
| Fold 3 cross-attention | 6.25 h | 7 × 3,600 s + 1,620 s | $6.5937656 |
| Fold 2 adaLN | 2.55 h | 3 × 3,600 s | $2.6270724 |
| Fold 3 adaLN | 3.65 h | 4 × 3,600 s + 1,440 s | $3.9292604 |
| Fold 2 TF-input XChrom | 0.60 h | 2,700 s | $0.6885268 |
| Fold 3 TF-input XChrom | 0.60 h | 2,700 s | $0.6885268 |
| **Total** | **18.15 h** | **24 jobs; 78,300 s** | **$19.3321032** |

Every job reserves `(function timeout + 120 startup seconds + 10 shutdown seconds) × $0.00020796/second + $0.10 overhead`, including one T4, two physical CPU cores and 8 GiB RAM. Transformer chunks increase the cumulative cap by at most 0.85 hours; each XChrom run has one 0.60-hour cap. Each function timeout includes an additional 540 seconds for preparation, sampler replay, checkpoint/validation work and stop-boundary overshoot. Caps are fixed cumulative targets, never a fresh allowance added to already overshot checkpoint hours. The original patience-10 and maximum-50-pass rules may stop a run sooner. Unused reservations do not authorize another tier.

The caps target proportionate fractions of the historical 22/20/40-pass workloads, approximately 57–58% using pilot timing. Actual pass counts and convergence are unknown. Budget-stopped runs must be labelled as such, and the nine-run tier remains descriptive: it cannot support the full three-seed claim.

| Cumulative allocation | USD |
|---|---:|
| Earlier evaluation allowance | 0.500000000 |
| First T4 attempt, retained upper bound | 0.107492743 |
| Completed T4 pilot, retained upper bound | 0.122606496 |
| Unallocated L4 attempt, retained upper bound | 0.211793901 |
| All 24 training reservations | 19.332103200 |
| Retained final inference/interpretation | 5.000000000 |
| Retained contingency | 3.000000000 |
| **Planned total** | **28.273996340** |
| **Unallocated under $30** | **1.726003660** |

This is a prospective ceiling, not a finalized bill or a claim of completed training. The ledger reconciles each invocation, retains ambiguous failures, and permits only one active worker. Historical GCP figures below remain a record of earlier work, not the basis of this allocation.

The finite finalizer reserves six 900-second T4 inference calls only after verified training completion: **$1.8851928 combined**, within the protected $5 allocation. It never repeats inference for the old fold-1 models. CPU scoring and two full bootstrap passes run locally. Both task-owned temporary Modal volumes are deleted only after all required local checkpoints and predictions are reverified; failures preserve artifacts and pending liability.

### Scope and accounting amendment — 2026-11-30

The adopted final scope is the nine-run, one-seed PBMC tier plus controlled interpretation of its three selected cross-attention models. **Bone marrow, standalone scBasset and the other 18 training-seed entries are deferred from this submission.** They have no measured, admitted extension within this budget. Recovered PBMC inputs and historical checkpoints are verified; missing local data is no longer the scope constraint. The original proposal and historical cost estimates below remain intact.

At **05:43 UTC on 2026-11-30**, the queue journal recorded one completed chunk out of 24 and active job `replication-f2-adaln_reg-s0-c01`; finalization remained `waiting_for_queue`. The live ledger recorded:

| Conservative cumulative accounting | USD |
|---|---:|
| Earlier evaluation allowance | 0.50000000 |
| Pilot attempts, retained bounds | 0.44189314 |
| Completed/active/remaining training liabilities | 19.20609323 |
| **Accounted or reserved** | **20.14798637** |
| Protected future inference/interpretation | 5.00000000 |
| Protected contingency | 3.00000000 |
| **Total including protected allocations** | **28.14798637** |
| **Outside those allocations under $30** | **1.85201363** |

The [sanitized billing observation](../results/phase7/pbmc-replication/billing-observation-2026-11-30.json), captured at **05:44:09 UTC**, reports November workspace gross metering of **$13.89481575**, compared with the **$12.86431824** pre-evaluation baseline: an increase of **$1.03049751**. Workspace totals include older/unrelated activity, and metering may lag; this difference is an observation, not a finalized attributable project bill. Modal displays $0 billed after credits/adjustments, but the user's ceiling applies to gross usage. Do not replace the conservative reservation total with that lower displayed bill or reset the allowance in December.

The official price record was refreshed on 30 November in `results/interpretability/pricing-2026-11-30.json`, with unchanged T4/CPU/RAM rates, $0.09/GiB-month volume storage and $0.04/GiB egress. The implemented interpretation dispatcher can admit **one 3,600-second T4 job at $0.8756908**, within the protected $5 inference/interpretation allocation, only after replication finishes and the final analysis spec is frozen. This is a prospective bound, not an existing reservation or a completed analysis. Its source-bound inputs, exact ledger guard, one-worker rule, receipt/array checks and cleanup are tested; local validation does not incur Modal charges. Final biological results remain pending.

Reconcile these timestamped observations when jobs close. Freed bounds do not automatically reopen deferred datasets, baselines or seeds. The [adopted scope](FINAL_SCOPE.md) limits claims to the evidence actually collected.

## Historical GCP budget (step 4.1)

Recomputed on 2026-11-09 from the T4 timing in `results/phase4/timing_t4.json` (`scripts/phase4_timing.py`) by `scripts/phase4_budget.py`, which writes `results/phase4/budget.json`. It replaces the INFERRED estimates in PLAN section 5.

The timing JSON came from a `git archive` of `aba28b5` plus `scripts/phase4_timing.py` with sha256 `37e8df51…` (the file committed in `c53f483`). Later versions of the script also record the git HEAD and a dirty flag in the runtime.

Owner decision (2026-11-09): the midcourse fold 1 runs go ahead inside the $10 cap. After step 4.3, the full-project projection is recomputed from the measured passes to convergence, and the owner is asked again.

## Prices

From Google's pricing pages, read on 2026-11-09 with the us-central1 (Iowa) region selected.

| Item | Price | Source |
|---|---|---|
| T4 GPU, spot | $0.208 per hour | cloud.google.com/spot-vms/pricing, "Current Spot GPU pricing" |
| n1-standard-4, spot | $0.102295 per hour | cloud.google.com/spot-vms/pricing, N1 standard machine types |
| VM running (sum) | $0.310295 per hour | |
| pd-balanced boot disk, 100 GiB | $0.000136986 per GiB-hour, so $0.0137 per hour or $0.33 per day, running or stopped | cloud.google.com/compute/disks-image-pricing |

## Measured on the T4

MEASURED, `results/phase4/timing_t4.json`, fold 1, 260 training metacells x 84,473 train-chromosome regions (21,962,980 pairs per pass), evaluation on 31 validation metacells x 3,635 chr16 regions. Main and adaLN run under fp16 autocast; XChrom and XChrom with TF input run in fp32, as the step 4.3 runs do. scBasset is not timed, because it is cut for the midcourse (DECISIONS line of 2026-11-09, commit `19502ab`).

| Model | Training pairs per second | Peak allocated, GB | Peak reserved, GB | One chr16 evaluation, s |
|---|---|---|---|---|
| main | 12,129 | 1.48 | 1.68 | 3.20 |
| adaLN | 19,084 | 1.43 | 1.54 | 2.65 |
| XChrom | 219,291 | 2.53 | 2.73 | 0.91 |
| XChrom with TF input | 214,332 | 2.63 | 2.88 | 0.91 |

For main and adaLN, peak memory covers one full training step (forward, backward, optimizer step) on a batch padded to 368 keys, the fold's maximum of 367 expressed TFs plus the null key. For the XChrom models, it covers one full training epoch. Every peak is far under the 14 GB limit.

An earlier run ended at about the time the spot VM was preempted, 15 minutes after start. Its JSON was overwritten on the VM by the rerun above, and its per-model log lines are kept in `results/phase4/timing_t4_preempted_run.json`. It ran an earlier version of the timing script (sha256 `52ab6766…`), which wrote its JSON only at the end and used larger smoke sizes. Its GPU path was the same. Its throughputs were 11,933, 18,407, 212,501 and 206,778 pairs per second, within 4% of the run of record. MEASURED.

## Cost per pass

One pass is one pass over the training pairs plus the chr16 evaluation that follows it (step 4.3).

| Model | T4 hours per pass | $ per pass | Passes assumed | $ per run |
|---|---|---|---|---|
| main | 0.504 | 0.156 | 15 to 30 | 2.35 to 4.69 |
| adaLN | 0.320 | 0.099 | 15 to 30 | 1.49 to 2.98 |
| XChrom | 0.028 | 0.009 | 15 to 100 | 0.13 to 0.87 |
| XChrom with TF input | 0.029 | 0.009 | 15 to 100 | 0.13 to 0.89 |

The main model's 3-evaluation tripwire costs 1.51 T4 hours, or $0.47. The hours fall inside the plan's inferred 1.2 to 1.6. The cost is above the plan's $0.25 to $0.35 because the measured price is $0.310 per hour, not the assumed $0.20.

## Projection

INFERRED. Ranges run every model from the low to the high end of its pass range.

| Item | T4 hours | $ |
|---|---|---|
| Midcourse step 4.3 (main, adaLN, XChrom, XChrom with TF input) | 13.2 to 30.4 | 4.10 to 9.44 |
| Phase 7.1 PBMC (3 folds, plus 1 extra main run) | 114.4 to 250.9 | 35.51 to 77.86 |
| Phase 7.2 bone marrow, 10 runs at the 3e8-pair cap (length rule open) | 35.3 | 10.94 |
| Knockouts and attention inference (PLAN section 5, not measured) | | 3.00 |
| Boot disk for 30 days | | 9.86 |
| **Project** | **162.9 to 316.6 (6.8 to 13.2 serial GPU days)** | **63.42 to 111.10** |
| Deferred, not in the total: scBasset, fold 1 (PLAN section 5, not measured) | | under 1 |
| Alternative: bone marrow runs to convergence instead of the cap | 264.5 to 583.2 for bone marrow | project 134.56 to 281.14 |

The step 7.2 length rule is open. PLAN 7.2 still says "at the pairs cap", while step 4.3 now trains to convergence. The total uses the cap. The alternative row runs each bone marrow model to convergence at about 1.5e8 pairs per pass. That pass size comes from PLAN section 5, which puts about 2 passes in the 3e8 cap.

Assumptions:
- Passes to convergence, counting the 10-evaluation patience tail, are 15 to 30 for main and adaLN and 15 to 100 for XChrom. The XChrom range is wider for a stated reason. In the step 2.5 gate (512 regions, 4 steps per epoch), XChrom's best chr16 BCE came at epochs 30 and 50, which is 120 to 200 steps. That is under one full-data pass of 660 steps, but the gate's chr16 BCE never settled over 600 epochs (`results/phase2/xchrom_fold1_val.json`).
- Folds 2 and 3 run at fold 1's pairs per second and evaluation time. Their passes scale with their training metacells (191 and 265, against fold 1's 260).
- Phase 7.1 runs 3 seeds each of main, adaLN and XChrom with TF input, and 1 of XChrom, per fold. It adds 1 extra main run in fold 1, and reuses no midcourse run.
- Bone marrow runs at PBMC fold 1 speed.
- scBasset is deferred at its PLAN section 5 estimate of under $1 and is left out of the totals.
- There are no preemption losses.
- Bucket storage, under 10 GB at $0.02 per GB-month, is left out.

## Stop conditions

| Condition | Value | Holds |
|---|---|---|
| Full-project projection over $80 | $63.42 to $111.10 | **yes**, at the upper end |
| One main run to convergence over the $10 midcourse cap | $2.35 to $4.69 | no |
| Midcourse step 4.3 over the $10 cap | $4.10 to $9.44 | no |
| Peak memory 14 GB or more | 2.63 GB at most | no |

The owner decided on 2026-11-09 to run the midcourse inside the $10 cap. The projection is recomputed after step 4.3 from the measured passes. PLAN section 5 sets the cut order as seeds first, then bone marrow folds.

## Measured in step 4.3

MEASURED from the step 4.3 reports in `results/phase4/fold1/` (`training_loop_hours` and `history`) at the step 4.1 price of $0.310295 per VM hour. A pass is one evaluation for main and adaLN and one epoch for XChrom. Training-loop hours count steps, evaluations and checkpoint saves across resumes, and leave out data loading, final scoring, boots and work lost to a preemption.

| Model | Stopped by | Passes to best | Passes run | Training-loop hours | Hours per pass | Cost |
|---|---|---|---|---|---|---|
| main | budget (owner's 6.5 h) | 3 | 12 evaluated, plus up to about 0.75 unevaluated before the budget stop | 6.50 | 0.510 (a) | $2.02 |
| adaLN | patience | 3 | 13 | 4.46 | 0.343 (b) | $1.38 |
| XChrom | patience | 24 | 34 | 1.00 | 0.029 (b) | $0.31 |
| XChrom with TF input | patience | 30 | 40 | 1.20 | 0.030 (b) | $0.37 |
| **Total** | | | | **13.16** | | **$4.08** |

The main model's tripwire tripped at its third evaluation, and the owner chose to resume it without the tripwire for about 5 more hours (DECISIONS lines of 2026-11-10). Hours per pass: (a) the training and evaluation seconds of the 12 evaluated passes in the history, 6.115 h over 12, which leaves out checkpoint saves; the remaining 0.385 h of the 6.50 went to checkpoint saves and to part of a 13th pass that was never evaluated. (b) Training-loop hours over passes run, which includes checkpoint saves.

Spend. INFERRED from VM uptime and the step 4.1 prices: 13.98 hours of VM uptime over 7 sessions (two preemptions, two 4-hour run-limit stops, and three power-offs at the end of a driver) at $0.310295 per hour is $4.34. The boot disk from the first start of step 4.3 to the final stop, 16.9 hours at $0.0137 per hour, is $0.23. With the $0.16 spent before step 4.3, the total is $4.73, under the $10 midcourse cap. Uptime beyond the training-loop hours (0.82 h) is data loading, scoring, boots, idle time before and after the drivers, and work lost when the VM stopped between checkpoints.

## Measured for main_reg

MEASURED from `results/phase4/fold1/fold1_main_reg.json` and the instance's start and stop times (`gcloud compute instances describe` and `operations list`), code `55f2991`. Costs are INFERRED at the step 4.1 prices.

| Model | Stopped by | Passes to best | Passes run | Training-loop hours | Hours per pass | VM uptime | Cost |
|---|---|---|---|---|---|---|---|
| main_reg | budget (`--max-hours 12`) | 14 | 22 evaluated | 12.00 | 0.538 (a) | 13.81 h over 15 sessions | $4.29 VM + $0.35 disk = $4.64 |

(a) The training and evaluation seconds of the 22 evaluated passes, 11.83 h over 22. The other 0.17 h of the 12.00 went to checkpoint saves and the start of a 23rd pass. Patience could not have stopped the run first: its last new best was pass 14, so patience 10 needed pass 24.

The 15 sessions ended in: one manual stop after a failed code copy (0.29 h, $0.09), two 4-hour run-limit stops, 11 spot preemptions, and the driver's power-off at the end. Nine preemptions came within 30 minutes of a start (1.44 h of uptime, $0.45). Uptime beyond the training-loop hours (1.81 h) is boots, data loading, final scoring, and work lost between checkpoints at each preemption. The disk cost covers the 25.85 hours from main_reg's first start (03:18 UTC on 2026-11-11) to its final stop (05:09 UTC on 2026-11-12).

Spend. INFERRED: the $4.73 of step 4.3, plus 13.81 VM hours at $0.310295 ($4.29), plus the boot disk from step 4.3's last stop to main_reg's final stop, 31.3 hours at $0.0137 ($0.43), is $9.44 at the end of main_reg. That is under the $19 spend guard and the owner's $20 midcourse cap.

## Measured for XChrom seed 1

MEASURED from `results/phase4/fold1/fold1_xchrom_s1.json`, code `dc6d46d`. The run shared one VM session with `adaln_reg`; its uptime runs from the instance start (05:11:43 UTC on 2026-11-12) to the driver's end-of-run line (06:45:52 UTC). Costs are INFERRED at the step 4.1 prices.

| Model | Stopped by | Passes to best | Passes run | Training-loop hours | Hours per pass | VM uptime | Cost |
|---|---|---|---|---|---|---|---|
| XChrom, seed 1 (`xchrom --seed 1`) | patience | 40 | 50 | 1.54 | 0.031 (b) | 1.57 h, one session | $0.49 VM + $0.02 disk = $0.51 |

(b) Training-loop hours over passes run, which includes checkpoint saves. Patience fired at pass 50, the same pass as the 50-pass backstop; the report names patience. No interruption. Spend at the end of the run, INFERRED as above: $9.95.

## Measured for adaln_reg

MEASURED from `results/phase4/fold1/fold1_adaln_reg.json` and the instance's start and stop times, code `dc6d46d`. Its uptime starts at the driver's start line (06:45:52 UTC on 2026-11-12), when XChrom seed 1 ended in the same session. Costs are INFERRED at the step 4.1 prices.

| Model | Stopped by | Passes to best | Passes run | Training-loop hours | Hours per pass | VM uptime | Cost |
|---|---|---|---|---|---|---|---|
| adaln_reg | patience | 10 | 20 | 6.68 | 0.331 (c) | 6.94 h over 4 sessions | $2.15 VM + $0.18 disk = $2.33 |

(c) The training and evaluation seconds of the 20 evaluated passes, 6.61 h over 20. The other 0.07 h of the 6.68 went to checkpoint saves.

The 4 sessions ended in: a 4-hour run-limit stop, a spot preemption 3 minutes after a start (0.05 h), a spot preemption after 3.0 h at 12:38 UTC, and the driver's power-off at the end. gcloud auth expired at about 10:48 UTC and was renewed at about 18:30 UTC. The 12:38 preemption fell in that gap, so the VM stayed stopped until 18:28 UTC. Uptime beyond the training-loop hours (0.26 h) is boots, data loading, final scoring and work lost between checkpoints. The disk cost covers the 13.13 hours from the end of XChrom seed 1 to adaln_reg's final stop.

Spend. INFERRED: $4.73 for step 4.3, plus 22.33 VM hours since at $0.310295 ($6.93), plus the boot disk from step 4.3's last stop to adaln_reg's final stop, 46.0 hours at $0.0137 ($0.63). That is $12.29 at the end of adaln_reg, under the $19 spend guard and the owner's $20 midcourse cap. The VM is stopped.
