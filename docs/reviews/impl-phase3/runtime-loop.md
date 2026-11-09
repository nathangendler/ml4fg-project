# Runtime A review: training loop (8519d40, 74a2ff4)

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| R1 | major | `train.py` `val_bce`, `train` | Eval uses stem BatchNorm running statistics that lag the moving weights. Chr16 BCE is inflated and unstable, the pilot spike comes from this, and the lagged statistics go into `best_state`. | MEASURED, pilot rerun (below) | Before each eval, recompute the stem BN statistics over a fixed set of about 1,000 training regions (reset, momentum None, stem in train mode, no_grad). Save them in `best_state`. |
| R2 | minor | `train.py` `train` | Resume cannot be added from outside. The optimizer, scheduler, scaler, `draws`, `best_state`, `bad` and `history` are locals with no hook. | MEASURED (read). Sampler state is recoverable by replay from the seed, 10.5 s for 292,968 batches. | In 4.2, keep the loop state in an object with `state_dict`. Restore the sampler by replay. Checkpoint `best_state`, `bad` and `history`. |
| R3 | nit | `train.py` `predict_logits` | The stem reruns for every 64-unit chunk. | MEASURED (read) | Run the stem once per region chunk. |
| R4 | nit | `train.py` `train` | The scheduler steps even when the scaler skips a step. The logged `lr` is the next step's rate. | MEASURED (read) | Note it. |

**R1.** Pilot rerun (fold 1, chr21, seed 0, MPS), validation metacells x chr16 BCE:

| step | lr | running stats (as coded) | recomputed stats | batch stats | mean logit (as coded) |
|---|---|---|---|---|---|
| 200 | 8.9e-4 | 0.323 | 0.282 | 0.296 | -3.29 |
| 400 | 5.4e-4 | 0.381 | 0.292 | 0.295 | -3.73 |
| 600 | 1.6e-4 | 0.331 | 0.283 | 0.291 | -1.75 |

With recomputed statistics the curve is flat. As coded it swings by up to 0.1. At step 600 the mean logit jumps by 2, which is the spike's signature: BCE near 0.7 means predictions near 0.5 when 10% of pairs are open. The original pilot read 0.324, 0.339 and 0.739.

The choice of training batches is not the cause. At the final 3.2 checkpoint (lr 0), five rerolls of the running statistics gave 0.299 to 0.304, and recomputed statistics gave 0.303 (MEASURED). So the cause is lag while the weights move (INFERRED).

A constant prediction scores 0.322 here (MEASURED). The lag error is as large as the model's whole margin over a constant. Step 4.3 early stopping would therefore pick checkpoints by BatchNorm lag. The 3.2 `best_chr16` checkpoint (lr 3.8e-4) was chosen and scored this way.

**Checked and correct (MEASURED, read or run).**
- Optimizer and schedule.
- AMP order (unscale, clip, step, update).
- Mode switching.
- `best_state` is a real copy.
- The pairs cap and seeding.
- The non-real-size tests: 8 passed.

**T4 fit (INFERRED).** Data held on the device is about 0.56 GB. Activations at 1,024 pairs are at most about 4 GB by the section 3 bound. The total is well under 14 GB. Step 4.1 measures it.

VERDICT: NOT YET
