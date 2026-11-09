# Phase 3 review round 3: parity of design (dde8aca)

P3 is fixed.
- The lr is `peak x min(1, (step+1)/1000) x scale` and does not depend on `max_pairs`. Halving happens at a plateau of 3, with a floor of MIN_LR/peak, and the count resets on a new best and after each halving. The tripwire evaluations run at peak lr. INFERRED from code.
- 10 of 10 selected tests pass on CPU. MEASURED.

The records are correct: DECISIONS and PLAN 4.3 describe the shared schedule, 3.2 is pinned to 5602e6b, the XChrom BN gap is recorded, and there are no leftover references. MEASURED.

## Nits
- N1. DECISIONS still says "scheduler".
- N2. `patience` defaults to None, so the step 4.3 script must pass 10.

VERDICT: GOOD TO GO
