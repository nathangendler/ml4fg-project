# Phase 3 review rounds 2 and 3: tests that alone catch a broken build

Round 2 ran 33 mutants on 5602e6b and killed 32 (MEASURED).

| Round 1 finding | Status |
|---|---|
| Major: TF row alignment, and the loss taking logits | Fixed. Misalignment in training and in prediction, and the loss on probabilities, are all killed by `test_learns_tf_dependence`. |
| AMP clip off CUDA | Fixed. |
| Schedule as applied | Fixed. That schedule is replaced in dde8aca. |
| Train mode left on eval after evaluation | Fixed. |
| adaLN never checked | Fixed. |
| Small-run script untested | Mostly fixed through the `small_run_data` test. |

Mutants on BN recompute, decay groups, patience, the tripwire, resume, the pairs cap and the best-state copy were all killed.

Survivor (nit): `script_pass_on_last_checkpoint`. The JSON stores per-checkpoint `beats`, so a wrong flag would contradict them on the page.

Round 3 spot-check on dde8aca, 4 schedule mutants:
- Killed: plateau not reset on a new best, floor ignored, plateau not restored on resume.
- Survived (nit): lr written after `scaler.step`. The effect is a one-step lag. Fix: assert the lr at the moment of `opt.step`.

dde8aca adds no blocker or major.

VERDICT: GOOD TO GO
