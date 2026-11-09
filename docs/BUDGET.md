# Budget (step 4.1)

Recomputed on 2026-11-09 from the T4 timing in `results/phase4/timing_t4.json` (`scripts/phase4_timing.py`) by `scripts/phase4_budget.py`, which writes `results/phase4/budget.json`. It replaces the INFERRED estimates in PLAN section 5.

## Prices

From Google's pricing pages, read on 2026-11-09 with the us-central1 (Iowa) region selected.

| Item | Price | Source |
|---|---|---|
| T4 GPU, spot | $0.208 per hour | cloud.google.com/spot-vms/pricing, "Current Spot GPU pricing" |
| n1-standard-4, spot | $0.102295 per hour | cloud.google.com/spot-vms/pricing, N1 standard machine types |
| VM running (sum) | $0.310295 per hour | |
| pd-balanced boot disk, 100 GiB | $0.000136986 per GiB-hour, so $0.0137 per hour or $0.33 per day, running or stopped | cloud.google.com/compute/disks-image-pricing |

## Measured on the T4

MEASURED, `results/phase4/timing_t4.json`, fold 1, 260 training metacells x 84,473 train-chromosome regions (21,962,980 pairs per pass), evaluation on 31 validation metacells x 3,635 chr16 regions. Main and adaLN run under fp16 autocast; XChrom and XChrom with TF input run in fp32, as the step 4.3 runs do.

| Model | Training pairs per second | Peak allocated, GB | Peak reserved, GB | One chr16 evaluation, s |
|---|---|---|---|---|
| main | 12,129 | 1.48 | 1.68 | 3.20 |
| adaLN | 19,084 | 1.43 | 1.54 | 2.65 |
| XChrom | 219,291 | 2.53 | 2.73 | 0.91 |
| XChrom with TF input | 214,332 | 2.63 | 2.88 | 0.91 |

For main and adaLN, peak memory covers one full training step (forward, backward, optimizer step) on a batch padded to 368 keys, the fold's maximum of 367 expressed TFs plus the null key. For the XChrom models, it covers one full training epoch. Every peak is far under the 14 GB limit.

A first run was preempted after 15 minutes of uptime and its JSON was lost, but its log has all four models. Its throughputs were 11,933, 18,407, 212,501 and 206,778 pairs per second, within 4% of the run of record. MEASURED, VM log.

## Cost per pass

One pass is one pass over the training pairs plus the chr16 evaluation that follows it (step 4.3).

| Model | T4 hours per pass | $ per pass | 15 passes, $ | 30 passes, $ |
|---|---|---|---|---|
| main | 0.504 | 0.156 | 2.35 | 4.69 |
| adaLN | 0.320 | 0.099 | 1.49 | 2.98 |
| XChrom | 0.028 | 0.009 | 0.13 | 0.26 |
| XChrom with TF input | 0.029 | 0.009 | 0.13 | 0.27 |

The main model's tripwire runs 3 evaluations, so it costs 1.51 T4 hours or $0.47. That is above the plan's inferred $0.25 to $0.35, because the measured throughput is lower than the plan assumed.

## Projection

INFERRED. These figures rest on the assumptions listed under Assumptions.

| Item | T4 hours | $ |
|---|---|---|
| Midcourse step 4.3 (main, adaLN, XChrom, XChrom with TF input) | 13.2 to 26.4 | 4.10 to 8.20 |
| One main run to convergence | 7.6 to 15.1 | 2.35 to 4.69 |
| Phase 7.1 PBMC (3 folds, plus 1 extra main run) | 114.4 to 228.9 | 35.51 to 71.03 |
| Phase 7.2 bone marrow (one fold, 10 runs at 3e8 pairs) | 35.3 | 10.94 |
| Knockouts and attention inference (PLAN section 5, not measured) | | 3.00 |
| Boot disk for 30 days | | 9.86 |
| **Project** | **162.9 to 290.6 (6.8 to 12.1 serial GPU days)** | **63.42 to 103.03** |

Assumptions:
- Every model converges in 15 to 30 passes, counting the 10-evaluation patience tail.
- Folds 2 and 3 run at fold 1's pairs per second. Their passes scale with their training metacells (191 and 265, against fold 1's 260).
- Phase 7.1 runs 3 seeds each of main, adaLN and XChrom with TF input, and 1 of XChrom, per fold. It adds 1 extra main run in fold 1, and reuses no midcourse run.
- Bone marrow runs at PBMC fold 1 speed, with each run stopped at the PLAN step 7.2 pairs cap of 3e8.
- There are no preemption losses.
- Bucket storage, under 10 GB at $0.02 per GB-month, is left out.

## Stop conditions

| Condition | Value | Holds |
|---|---|---|
| Full-project projection over $80 | $63.42 to $103.03 | **yes**, at the upper end. The total crosses $80 at about 21 passes per run. |
| One main run to convergence over the $10 midcourse cap | $2.35 to $4.69 | no |
| Peak memory 14 GB or more | 2.63 GB at most | no |

The first condition holds, so the projection goes to the owner. Reusing the four midcourse runs as phase 7 fold 1 seed 0 would save $4.10 to $8.20, which still leaves the upper end at about $95. INFERRED. PLAN section 5 sets the cut order as seeds first, then bone marrow folds.
