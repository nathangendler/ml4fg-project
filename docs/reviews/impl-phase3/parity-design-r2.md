# Parity A review, round 2 (HEAD 5602e6b)

## Round 1 findings

| id | status | evidence |
|---|---|---|
| P1 sampler state not resumable | Fixed | `Trainer.state_dict` carries the optimizer, scheduler, scaler and counters, and `load_state_dict` replays `step` batches from the seed. MEASURED: on CPU, `test_resume_equals_uninterrupted` and the other 7 selected sampler, schedule, patience and tripwire tests pass. |
| P2 fp16 validation on CUDA | Open by recorded decision, nit | DECISIONS now records fp16 training and validation on CUDA for the transformer models. |

## Still matching

Training still calls `build_keys` per batch (null key first, padded to 8). adaLN still gets the dense vector, the stem runs once per region (also in `predict_logits`), BCE is fp32, and batches are 16 x 64 from the permutation streams. INFERRED from code. `recompute_bn` touches only the stem BatchNorms on training regions and is recorded. The tripwire trips when none of the first n evaluations is strictly below the threshold as decided.

The step 3.2 record is honest. MEASURED by reading the result JSON against DECISIONS. The JSON says `pass: false` at the best-chr16 checkpoint (step 560: 0.2259 and 0.7611 against 0.1998 and 0.8345). DECISIONS names FAIL as the result of record and keeps the rising chr16 curve. The owner's last-step basis (0.1884 and 0.8702) is recorded separately.

## Findings

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| P3 | major | `src/ml4fg/train.py` `Trainer`, `warmup_cosine` | Warmup is 5% of the ceiling, and the cosine spans the whole ceiling. So the "backstop" ceiling sets the LR at every evaluation. That contradicts the step 4.3 rules "only a backstop" and "10 evaluations are equal training". XChrom's decay does not depend on the ceiling. | MEASURED by evaluating the `warmup_cosine` formula per pass (table below). | Decouple the schedule from the ceiling (fixed warmup steps, then constant LR or decay on plateau). Or fix the ceiling in passes as part of the schedule, equal for the main model and adaLN, before 4.3 uses the tripwire. Record the choice in DECISIONS. |

LR factor at pass p, for a ceiling of C passes:

| C | warmup passes | p = 1 | p = 3 | p = 10 | p = 20 |
|---|---|---|---|---|---|
| 10 | 0.5 | 0.99 | 0.84 | 0.00 | n/a |
| 20 | 1 | 1.00 | 0.97 | 0.54 | 0.00 |
| 40 | 2 | 0.50 | 1.00 | 0.89 | 0.54 |
| 100 | 5 | 0.20 | 0.60 | 0.99 | 0.94 |

**P3.** With a 100-pass ceiling, all three tripwire evaluations fall inside warmup, at 20% to 60% of peak LR. The tripwire could then stop the main model for a reason the design does not intend. With a ceiling of 10 to 20 passes, the LR reaches 0 before patience can act, so the ceiling ends the run, not convergence. Different ceilings train differently.

VERDICT: NOT YET
