# Review lens: tests that alone catch a broken build (d5f99ce, a4a5255)

I applied 18 mutants one at a time to a scratch copy and ran `-m "not slow"` on the two files that import the changed modules. No other test imports them. Each mutant ran with and without the archive weights. The unmodified fast suite passes (MEASURED).

| Mutant | With weights | Without weights |
|---|---|---|
| scvi pool pad on the first block | survives | survives |
| pool pad on every block | killed | killed |
| channel off by one (289 or 255) | killed | survives |
| tower or dense batch norm removed from forward | survives | survives |
| conv kernel cin/cout swapped (square block) | survives | survives |
| dense kernel reshaped instead of transposed | survives | survives |
| RC removed from inputs, applied to labels | killed (augment test) | killed |
| labels flipped only, inputs intact | survives | survives |
| loss on probabilities | survives | survives |
| optimizer missing `cell.*` parameters | survives | survives |
| `model.eval()` dropped from `predict_logits` | killed | killed |
| TF input misaligned in `cell_inputs` (two variants) | killed | killed |
| validation cells misaligned in `scripts/xchrom_fold1.py` | survives | survives |
| val BCE computed on training data | killed | killed |
| early stopping that selects on train BCE | survives | killed |

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| T1 | major | tests/test_xchrom.py | No test runs the port's numbers. `test_recorded_parity_passes` only reads a committed JSON. The weight-load test checks shapes only and skips silently without the archive. Six port mutants survive. | MEASURED, harness table | Add a test that loads the weights and compares against a small committed TF-logit fixture. Run against the stored TF outputs on 64 sequences, it killed all 8 port mutants. The real port passed at 1.1e-5 (MEASURED). |
| T2 | major | tests/test_train_xchrom.py | No test proves that the loop learns. Loss on probabilities, a missing optimizer group and corrupted labels all pass. | MEASURED | Add a toy where the target depends on the cell input. Assert that it beats the region mean and that every parameter moves. |
| T3 | minor | tests/test_train_xchrom.py | `tx.build(30)` is unseeded, so catching the train-BCE early-stop mutant depends on earlier tests' RNG use. | MEASURED, outcome flips between modes | Seed it. Make validation targets anti-correlated with training. |
| T4 | minor | scripts/xchrom_fold1.py | The script's metacell indexing is untested. | MEASURED | Move it into a tested function. |

**T1.** `keras_block` reuses `ml4fg.model.ConvBlock`, which later steps will change. A broken pool pad, batch norm or kernel would pass every fast test and silently invalidate the 2.4 parity claim.

**T2.** Commit a4a5255 records a failed gate that must be debugged next. These tests cannot rule out three loop bugs that would cause it.

VERDICT: NOT YET

## Round 2 (8dddd54)

I reran the harness on a `git archive` snapshot of 8dddd54. It ran on the CPU, one pytest process at a time, on the two XChrom test files. I ported the 20 mutants to the new code, including two `gate_data` misalignments. The snapshot baseline passes 12 of 12 (MEASURED).

| Result | With weights | Without weights |
|---|---|---|
| killed | 19 | 14 |
| survives | `eval_never_set` | `eval_never_set`, scvi pool pad, two channel, two transpose |

The golden, learning, gate, patience and best-state tests close T1 to T4. The rewritten best-state test kills the train-BCE early-stopping mutant in both modes (MEASURED).

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| T5 | major | tests/test_train_xchrom.py | Deleting `model.eval()` from `predict_logits` now passes. It failed in round 1. The best-state and patience tests use `Bias`, which has no train-mode behaviour. The learning test still beats the region mean when prediction runs in train mode. The implementer's statement that every mutant except the train-BCE one dies does not hold. | MEASURED, harness results | Put a built `XChrom` in train mode and call `predict_logits` twice. Assert that both calls are equal, equal the eval-mode forward, and leave the batch-norm running stats unchanged. |

**T5.** Without eval mode, validation BCE and gate scores come from augmented, noisy, dropout outputs. Batch norm also updates its running stats on the validation data. Nothing in the fast suite would catch it.

**Survivors without weights.** These are acceptable. INFERRED from reading the code: the weights are pinned by SHA-256 in `xchrom.py` and installed by `fetch_data.py`, and the golden test names its skip reason. Port changes happen where the weights exist. The other port mutants still die without the weights.

VERDICT: NOT YET

## Round 3 (196bda1)

The full harness ran on a `git archive` snapshot of 196bda1. It used the CPU and one pytest process at a time. Results are MEASURED.

| Run | Killed | Survives |
|---|---|---|
| baseline, with weights | | 13 passed |
| baseline, without weights | | 12 passed, 1 skipped |
| 20 mutants, with weights | 20 | none |
| 20 mutants, without weights | 15 | scvi pool pad, two channel, two transpose |

`test_predict_logits_runs_a_training_model_in_eval_mode` kills `eval_never_set` with and without the weights. That closes T5. The survivors without weights are the five port mutants accepted in round 2. The golden test catches them when the pinned weights are present. No new findings.

VERDICT: GOOD TO GO
