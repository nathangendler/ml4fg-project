# Budget (step 4.1)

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
