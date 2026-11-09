# Runtime A: training loop and the failed step 2.5 gate

## Overfit experiment (MEASURED)
Fold 1, 256 train-chromosome regions x 260 training metacells, MPS, 400 steps of 128 regions (200 passes per region). Training-pair BCE is measured in eval mode. Per-region mean 0.206, floor 0.171. Validation metacells on the same regions score 0.208 with the per-region mean.

| Run | step 100 | step 200 | step 400 | val metacells, step 400 |
|---|---|---|---|---|
| lr 0.01, augmentation, dropout and noise off | 0.212 | 0.198 | 0.191 | not run |
| lr 0.01, port defaults | 0.231 | 0.222 | 0.207 | 0.209 |
| lr 0.001, all off | 0.197 | 0.191 | 0.189 | 0.197 |

There is no training bug. Every parameter gets a gradient. CPU and MPS losses agree to 1e-7. The "slow learning" claim holds. At XChrom's settings the model needs about 200 passes per region to tie the mean on validation metacells. The failed run gave each region at most 20 passes. A learning rate of 0.001 learns much faster per step.

Checked against `train_XChrom`, `Generator` and `XChrom_model`, all matching (MEASURED by reading):
- Adam with betas 0.95/0.9995, eps 1e-7, and lr 0.01 decayed by 0.9^(step/10000).
- Per-tensor clipnorm.
- Mean BCE over all (cell, region) pairs.
- Batches of 128 regions x all training metacells.
- One augmentation draw per batch, reverse complement by `flip(1, 2)`, shift ±3 with 0.25 padding.
- Truncated he_normal and glorot_uniform initializers.
- BatchNorm momentum 0.1 (Keras 0.9) and eps 1e-3.
- Dense block order dense, BatchNorm, dropout, GELU. Noise before the LayerNorm.
- Correct train/eval switching. float32 throughout.

## Findings
| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| T1 | major | `scripts/xchrom_fold1.py`, `train_xchrom.LR` | The step 2.5 Check fails from undertraining (at most 20 passes per region where about 200 are needed), not from a code defect. | MEASURED, table and `results/phase2/xchrom_fold1_val.json` | Rerun with about ten times more passes per region (for example 1,024 regions for 150+ epochs). Test lr 0.001 with regularization on, and record it as a deviation if adopted. |
| T2 | minor | `train_xchrom.train` | Early stopping uses unseen-region chr16 BCE, but the gate scores seen regions. In the RNA run, chr16 BCE flattened after epoch 10 while training BCE kept falling. | MEASURED history; effect on the gate INFERRED | Also report the gate at the last epoch, or extend the patience. |
| T3 | nit | `xchrom.XChrom.forward` | XChrom's ±15 logit clip and NaN guard are missing. Keras places eps after bias correction. | MEASURED by reading | Record in `DEVIATIONS.md`. |
| T4 | nit | `train_xchrom.train` | `load_state_dict(None)` crashes if every validation BCE is NaN. | INFERRED | Assert that `best_state` is set. |

**T1.** The gate is unmet. The fix is configuration plus a rerun.

VERDICT: NOT YET

## Round 2 (8dddd54)

The six `tests/test_train_xchrom.py` tests pass in 10 s (MEASURED).

| id | Status | Evidence |
|---|---|---|
| T1 | Fixed | 600 passes per region. Both inputs beat the per-region mean at the last epoch (MEASURED, `results/phase2/xchrom_fold1_val.json`). |
| T2 | Fixed | Both checkpoints are scored and disclosed (MEASURED). |
| T3 | Clip and NaN guard recorded | Keras applying Adam's eps after bias correction is still unrecorded. Nit. |
| T4 | Fixed | `assert best_state is not None` (MEASURED). |

**Gate.** The gate meets the Check's wording only at the last epoch, and that is recorded honestly. Both checkpoints and the losses are written down: on unseen train-chromosome regions both models lose (BCE 0.256 to 0.267 against 0.212), and neither beats the within-type mean. What the pass proves is that the port learns cell-dependent accessibility on regions it trained on. It does not show XChrom beating the mean on new regions, which is where the primary endpoint (test chromosomes) lives.

**chr16 early stopping on the GPU.** Epochs 30 to 50 do not predict the GPU stopping point (INFERRED). With 512 training sequences the tower cannot learn features that carry over to other regions. So chr16 BCE flattens by epoch 30 to 50 (best 0.286 to 0.287) and stays flat for 550 epochs (MEASURED). At full region count, chr16 BCE should keep improving for much longer (INFERRED). chr16 is still the right criterion, since the endpoint is on unseen regions.

The risk is noise. After epoch 100, chr16 BCE has an SD of 0.005 to 0.007. Single jumps between evaluations reach 0.027, and the lowest epochs scatter widely (RNA 30, 40, 460, 500) (MEASURED from history). A small patience can therefore stop on a noise spike. For step 4.3 I recommend patience of at least 10 evaluations, together with the per-model ceiling, or smoothing the chr16 BCE before testing for a new best.

A chr16-selected checkpoint will understate the train-chromosome (seen-region) column. At 512 regions the gap measured 0.244 against 0.202.

VERDICT: GOOD TO GO
