# Tests that alone catch a broken build (sampler, training loop, small run)

Harness: `/Users/nathangendler/.claude/jobs/74e9180a/tmp/review/tests/harness.py` copies commit 74a2ff4, links `data/`, forces CPU, applies one mutation and runs `pytest -x tests/test_train.py` (10 pass unmutated). 25 mutants: 12 killed, 13 survived (MEASURED, `harness.log`).

**Killed:** stem per metacell or per pair; metacells fixed across batches; skewed unit weights (stand-in for uniform-by-type, since `batches` gets no types); warmup dropped; best state by reference or without `.clone()`; best state on training BCE; steps doubled; per-batch pairs halved; eval left in train mode (only because the stem hook counts training-mode calls).

**Survived:** schedule not stepped; constant LR; clip before unscale; clip removed; loss on probabilities (training step, and in `model.loss`); TF rows rolled in the training step; TF rows flipped in `predict_logits`; `AdaLNModel` aliased to `CrossAttnModel`; `model.train()` not restored after evaluation; in the script, validation metacells in the sampler, misaligned TF rows, adaLN swapped, scoring on training metacells.

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| T1 | major | tests/test_train.py | Nothing ties `y[u, r]` to `expr[u]` in training or `predict_logits`, or checks the loss takes logits. | MEASURED: four survivors | Tiny CPU model where y depends only on expr: assert it beats the per-region mean; assert `predict_logits` row j equals `forward` on unit j alone. |
| T2 | minor | src/ml4fg/train.py `train` | The AMP path runs only on CUDA, so no Mac test sees a reordered or missing clip. | MEASURED: both clip mutants survive | Make `amp` an argument; test with CPU autocast and an enabled GradScaler that gradients at `opt.step` are unscaled with norm at most `CLIP_NORM`. |
| T3 | minor | tests/test_train.py | The schedule is tested as a function, not as applied. | MEASURED: two survivors | Assert `history` lr equals `LR * warmup_cosine(steps)(step)`. |
| T4 | minor | tests/test_train.py | Training after an evaluation can run in eval mode. | MEASURED: survivor | Evaluate every step; assert training-mode stem calls each step. |
| T5 | minor | tests/test_train.py | The adaLN case never checks it ran adaLN. | MEASURED: survivor | Assert `model.cond` gets gradients. |
| T6 | minor | scripts/phase3_small_run.py | No test runs the script; its four mutants pass and leave the `config` counts unchanged. | MEASURED | Move data assembly into a tested function checking which units feed `data`, `val` and `score_on`. |

**T1.** The plan's Check holds: stem-once, type coverage and the real-size batch each kill their mutants. The cell-conditioning path, the point of the model, has no guard. A one-line misalignment in the training step or `predict_logits` passes every test and would surface only as a weak GPU run with no pointer to the cause. The small run beating the per-region mean suggests the current code is right (INFERRED), but it is not a regression test.

VERDICT: NOT YET
