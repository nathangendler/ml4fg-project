# Review: XChrom port architecture and weight loading (steps 2.4, 2.5)

Lens: parity A. Reference: `XChrom_model`, `conv_block`, `conv_tower`, `dense_block`, `GELU`, `StochasticReverseComplement`, `StochasticShift` at commit 78cd2a9, plus `xchrom/tr/train.py` at that commit (fetched for the training settings).

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| P1 | nit | `scripts/xchrom_parity.py` | Parity is recorded in eval mode only. | MEASURED. I ran the Keras sequence branch with `training=True` through `batch_normalization_8` against the port in train mode on 128 PBMC sequences, augmentation off. Max abs difference was 8.3e-5 at output scale 5.18 (relative 1.6e-5, float32 level). | Optional. Record a train-mode case. |

No blocker, major or minor findings.

## Layer check (MEASURED, by reading both sources)

| part | reference | port |
|---|---|---|
| block | GELU, conv (`same`, no bias), BN, pool | same order |
| channels | 288 (k17, pool 3); 6 tower blocks (k5, pool 2) from a running float times 1.122; 256 (k1) | 288, 323, 363, 407, 456, 512, 256 |
| pooling | `padding="same"`. 1344/3/2^6 = 7 exactly, so no padding | unpadded `MaxPool1d`, 7 positions |
| BN | eps 1e-3, momentum 0.9 | eps 1e-3, torch momentum 0.1 (equivalent) |
| GELU | `sigmoid(1.702x)*x` | same |
| dense | GELU, flatten (position-major), Dense 32 no bias, BN, Dropout 0.2, GELU | same, flattened after the (L, C) transpose |
| cell branch | train-only noise 0.01, LayerNorm eps 1e-3, Dense 64 ReLU, Dense linear | same |
| output | cell x peak dot product plus Dense(1) on depth, with no region bias | same. Depth dropped in the grid; clip and NaN guard left out. Both recorded |
| weights | conv kernel (k, in, out) to (out, in, k); Dense transposed; BN moving statistics copied; names match the Keras layer list | same |
| augmentation | one draw per batch. RC when uniform > 0.5, then shift in [-3, 3] padded 0.25 | `flip(1,2)` on ACGT one-hot, same shift |
| optimizer | Adam 0.01, betas 0.95/0.9995, per-tensor clipnorm 1, non-staircase decay 0.9 per 10k steps, BCE | same |

## Gate failure in step 2.5

No architecture difference explains it. The train-mode check above rules out the batch-norm statistics, the transpose and the flatten order.

The likelier causes are INFERRED from `results/phase2/xchrom_fold1_val.json` and `train.py`:

- **Training budget.** The run made about 640 optimizer steps (20 epochs x 32 batches). XChrom trains up to 1000 epochs with patience 50. Training BCE was still falling at the last epoch.
- **The gate's bar.** XChrom has no per-region parameter, so on seen regions it must rebuild each region's mean from sequence alone. The baseline is a direct lookup.

Both sit outside this lens.

VERDICT: GOOD TO GO

## Round 2 (commit 8dddd54)

Everything ran on CPU, one python process at a time, with no training.

| check | result | evidence |
|---|---|---|
| Eval path | No architectural change. Eval still computes `self.cell(cells) @ peaks.T`. The constructor now fixes the embedding size, noise and dropout as constants with the same values | MEASURED, diff of `src/ml4fg/xchrom.py` |
| Cell noise | Noise of 0.01 is drawn with shape (R, M, n_in) and added before the LayerNorm. The logits come from `einsum("rmd,rd->mr")`. This matches Keras, which broadcasts the cell input to (batch peaks, cells, features) and then adds noise of that shape | MEASURED, read against `XChrom_model` and `add_noise`. With augmentation and dropout off, train-mode noise moved the logits by up to 0.081, and the output shape was (64, 4) |
| Fixture provenance | The 64 fixture rows equal the original TF parity outputs exactly (`array_equal`) | MEASURED, `data/processed/xchrom_parity/{random,pbmc}_tf.npz` |
| Eval parity | Max abs logit difference against the fixture is 1.05e-5, below the 1e-4 gate and no worse than the recorded 1.53e-5 | MEASURED, CPU |
| Tests | `tests/test_xchrom.py` passed 6 of 6, including the golden test and the per-region noise test | MEASURED, CPU |
| Clip and NaN guard | Both are recorded in DEVIATIONS.md as weightless ops absent from the checkpoint graph | MEASURED, read |

| id | severity | finding | fix |
|---|---|---|---|
| R2-1 | nit | The golden test skips when the weights are absent. CI without data therefore checks only shapes and noise | Optional. None needed for the midcourse report |

No parity regression. Nothing in this lens blocks.

VERDICT: GOOD TO GO
