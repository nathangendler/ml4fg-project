# Phase 3 review round 2: data path (HEAD 5602e6b)

All three round 1 findings are fixed (MEASURED):
- **D1.** Best-chr16 is the result of record (FAIL, margins -0.0261 and -0.0735). The last step is a diagnostic (+0.0114 and +0.0357).
- **D2.** The rising chr16 curve is recorded against the per-region-mean, within-type-mean and constant baselines.
- **D3.** One region set is scored.

## Data path in the new code (MEASURED)
- `small_run_data` gives each split its own TF inputs, and a fixture test covers it.
- The BN recompute uses 1,024 training regions only.
- `predict_logits` runs in eval mode, so each unit is predicted independently, and a test covers it.
- Rescored on CPU, the last checkpoint gives 0.188387 / 0.870243 / 0.45301 and the best gives 0.225882 / 0.761058 / 0.17415. Both match the JSON.
- The tripwire uses `best >= threshold`, which matches the decision.
- phase3_debug.py uses training metacells only.

The gate is recorded honestly.

## Nits
- N1. The results JSON has no pointer to the owner decision on the last step.

VERDICT: GOOD TO GO
