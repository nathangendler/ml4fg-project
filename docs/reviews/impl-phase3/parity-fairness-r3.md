# Phase 3 review round 3: fairness between models (dde8aca)

- R2-F5 is fixed. DECISIONS records that XChrom keeps its running BN statistics, and records the gap. MEASURED.
- R2-F6 is fixed. The lr no longer depends on the ceiling, and main and adaLN share warmup, halving, floor and patience. MEASURED.

The schedule is implemented correctly, from reading the code. Nine parity tests pass on CPU. The step 3.2 record is honest about the old schedule.

## Nits
- The DECISIONS loop row still says "scheduler".
- The XChrom BN row says "stem", but `dense_norm` also applies.
- One sentence could say that XChrom keeps its Keras decay while main and adaLN use plateau halving.

VERDICT: GOOD TO GO
