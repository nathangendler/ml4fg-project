# Phase 3 review round 2: fairness between models (HEAD 5602e6b)

All four round 1 findings are fixed (MEASURED). F1: every model gets the same patience of 10 evaluations, one evaluation per pass, and XChrom has optional patience. F2: weight decay skips norms, biases and embeddings, and the test passes. F3: fp16 against fp32 is recorded. F4: each model trains to its own chr16 convergence. Six parity tests pass on CPU.

## New findings
- **R2-F5 (minor).** `train_xchrom.train` does not recompute the stem BN statistics, while `Trainer` does. This is not recorded. MEASURED effect on the XChrom TF chr16 BCE: best checkpoint 0.2814 stored against 0.2834 recomputed, last checkpoint 0.2850 against 0.2825. The gap is small. Fix: record it, or apply the same recompute.
- **R2-F6 (minor).** The cosine schedule spans the per-model ceiling, so main and adaLN could get different schedules (INFERRED). Fix: one shared ceiling, or a schedule independent of the ceiling.

The tripwire leaves the comparison unbiased. The 3.2 gate is recorded honestly.

VERDICT: GOOD TO GO
