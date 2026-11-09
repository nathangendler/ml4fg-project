# Phase 3 review round 2: runtime loop (HEAD 5602e6b)

All four round 1 findings are fixed. One new major is open.

| id | status | evidence |
|---|---|---|
| R1, lag in the BN running statistics | Fixed. `recompute_bn` runs before every evaluation over 1,024 fixed training regions, and `best_state` keeps the statistics. | MEASURED. The test passes, and the chr16 curve is smooth (0.277 to 0.299). |
| R2, resume | Fixed. The Trainer state_dict holds the full state, and the sampler is replayed from the seed. | MEASURED. test_resume_equals_uninterrupted passes. |
| R3, stem ran once per unit chunk | Fixed. All units go through each forward. | MEASURED. |
| R4, logged lr | Fixed. `lr_used` is the rate actually applied. | MEASURED. |

Tests: 21 passed and 2 deselected on CPU (MEASURED).

## New finding
**N1 (major).** In `Trainer.__init__`, `warmup_cosine(self.steps)` spans `max_pairs`. In step 4.3 that is the per-model ceiling. So the schedule horizon depends on the ceiling, which the decision log calls only a backstop. The table gives the lr factor at evaluation k, with one evaluation per pass of 21,448 steps and a ceiling of C passes:

| C | k=1 | k=2 | k=3 | k=10 | k=15 | k=20 |
|---|---|---|---|---|---|---|
| 20 | 1.00 | 0.99 | 0.97 | 0.54 | 0.16 | 0 |
| 40 | 0.50 | 1.00 | 1.00 | 0.89 | 0.74 | 0.54 |
| 80 | 0.25 | 0.50 | 0.75 | 0.98 | 0.95 | 0.89 |

Consequences (INFERRED):
- The model of record depends on the ceiling.
- With a generous ceiling the model never anneals.
- At C = 80 the tripwire evaluations fall inside warmup.

Fix: make the schedule independent of the ceiling, and record the choice in DECISIONS.

## Nits
- `.item()` runs on every step.
- The resume test only checks at an evaluation boundary.
- The JSON says `pass` false while the PLAN says the step passed under the owner rule. The difference is explained.

VERDICT: NOT YET
