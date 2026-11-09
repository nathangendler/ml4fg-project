# Review: XChrom parity harness (steps 2.4, 2.5), lens parity B

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| P1 | minor | `src/ml4fg/xchrom.py` `XChrom.cell_embedding` | Train-mode cell noise is one draw per (metacell, feature), shared by every region in the batch. Keras adds noise after broadcasting cells to (peaks, cells, vec), so each peak gets its own draw. `DEVIATIONS.md` says noise "follows XChrom". | MEASURED: `XChrom_model` lambda on `cell_input`, `Generator.create_dataset` broadcast; `train_xchrom.train` passes (M, n_in). INFERRED: small effect at 0.01. | Draw noise of shape (R, M, n_in), or record the deviation. |
| P2 | minor | `scripts/xchrom_parity.py`, `scripts/fetch_data.py` | Both sides load the extracted `E1000best_model.h5`. Only the zip is hash-checked, and `fetch_data.py` skips extraction if the folder exists, so a stale or edited checkpoint would pass unnoticed. The JSON records the path but not a hash. | MEASURED: extracted file sha256 `e398eee9...` equals the zip member's today. | Check the h5 sha256 (or the zip member CRC) in the parity script, and write it into the JSON. |
| P3 | nit | `docs/DEVIATIONS.md` | The checkpoint graph uses `expand_dims`/`squeeze` on the depth branch. Source at `78cd2a9` uses `Reshape` and adds the NaN guard and clip. All of these ops have no weights, but only the guard and clip are recorded. | MEASURED: `layer_names` attr of the h5. | Add one clause. |

## What holds (MEASURED)
- Both sides read one `.npz`: the same one-hot arrays (ACGT, forward strand), the same 64 x 32 cells and the same depth. The TF side broadcasts per peak exactly as XChrom's `Generator` does. The PBMC arm takes 1,000 rows from `load_sequences()` (`sequences.h5`). Reverse complement is train-only on both sides.
- The TF side runs the hashed original `_utils.py` and `_scbasset_utils.py` (stubbing only a callback import), and loads the weights with Keras topological loading. The port loads them by layer name. These two independent paths agree.
- The check compares the output of the add before the sigmoid. That is the right comparison, because the port has no clip. The TF output is (peaks, cells) and the port's output is transposed to match. Running inference twice gives identical results, which shows that noise is off.
- The tolerance discriminates. On the saved TF logits, the committed port's maximum difference is 6.7e-6. Each of these changes fails the check: scvi pool padding (1.31), BatchNorm eps 1e-5 (1.3e-3), a reverse-complemented input (3.29), and swapped C and G channels (4.79).
- The re-run (`conda run -n xchrom-tf`, about 26 minutes on CPU) reproduced `results/phase2/xchrom_parity.json` byte for byte.
- A fresh clone can reproduce this. The Zenodo URL returns 200 with content-length 135,291,940. Both GitHub source URLs at `78cd2a9` hash to the manifest values. The zip's top folder is `2_cross_samples/`, which matches the rename in `fetch_data.py`.

## Coverage limit (INFERRED)
Parity runs in inference mode only. Augmentation is unit-tested against the Keras semantics. Noise (P1) and dropout are not covered.

VERDICT: GOOD TO GO

## Round 2 (commit 8dddd54)

| id | status | evidence |
|---|---|---|
| P1 | fixed | MEASURED: `XChrom.forward` in train mode draws noise of shape (R, M, n_in) before `self.cell` (LayerNorm first, as in Keras) and contracts with `einsum("rmd,rd->mr")`. In eval mode there is no noise. `test_train_mode_cell_noise_is_drawn_per_region` gives two identical sequences different logits in train mode and equal logits in eval mode, and it would fail on the old shared draw. INFERRED: the extra memory at batch 128 x 260 metacells x 406 inputs is about 54 MB, which is safe on the Mac. |
| P2 | fixed | MEASURED: `checked_weights()` asserts sha256 `e398eee9...` in the parity script (at import) and in `fetch_data.py` (also when the folder already existed). `weights_sha256` is in the JSON. |
| P3 | fixed | MEASURED: `DEVIATIONS.md` now records the depth-branch `expand_dims`/`squeeze` vs `Reshape` difference, and cites the h5 `layer_names`. |

New checks (MEASURED, CPU only, one process at a time, no TF re-run):
- `tests/data/xchrom_tf_logits.npz` is byte-identical to my independent round 1 TF run. Its seq, cells and depth match the first 32 random and first 32 PBMC inputs, and its logits match the TF logits for those rows. The fixture therefore comes from the original model and not from the port.
- `tests/test_xchrom.py` gives 6 passed on CPU. `test_port_matches_committed_tensorflow_logits` now runs real parity in the suite on every machine that has the weights.

New findings:

| id | severity | file | finding | fix |
|---|---|---|---|---|
| P4 | nit | `src/ml4fg/xchrom.py` `WEIGHTS_SHA256` | The checkpoint hash lives in code, not in `data_manifest.tsv` with the other hashes. | Optional: add a manifest row with no URL, or leave it. |

VERDICT: GOOD TO GO
