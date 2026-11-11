# Review: regularized main model `main_reg`

Owner decision 2026-11-10: add XChrom's augmentation and dropout to the main model and rerun it alone on fold 1, with no tripwire and at most 12 training-loop hours.

# Round 1 (0a397cd)

| lens | verdict | findings |
|---|---|---|
| fairness | GOOD TO GO | Same data, batch order, starting weights, selection, patience and scoring as main (MEASURED); evaluation never sees augmentation or dropout. Nits: F1 note `stopped_by` for both runs; F2 lead with the train-chromosome table; F3 `train_bce` is not comparable across the two; F4 check the torch version and GPU match the midcourse runs. The reviewer's first report stated its init-check output before the check had run; the orchestrator reran `review/fairness/reg/init_check.py` under the lock: same init, same RNG after init, equal eval logits (MEASURED). |
| design | GOOD TO GO | Dropout on the three residual branches, train mode only; `flip(1, 2)` is the true reverse complement for the (R, 1344, 4) ACGT input the stem takes; the switch is minimal and defaults off (MEASURED, read). Nits: D1 resume guard omits augment and dropout (separate directory covers it); D2 `forward` docstring says uint8; D3 `augment` and `dropout` keys also appear in main and adaLN configs; D4 one docstring line over 120 characters. |
| data | GOOD TO GO | Augmentation reaches training batches only (spy: 6 calls, all in train steps); stored sequences unchanged; `flip(1, 2)` decodes to the true reverse complement with N kept; regions and targets stay aligned over 50 draws; no test-grid number (MEASURED). Nit: the reverse-complement test uses the same flips as the code; assert one case against a decoded string. |
| loop | GOOD TO GO | Resume stays exact with augmentation (CPU generator) and dropout (CUDA generator), both saved and restored; a mutant skipping the CPU generator restore failed the resume test; fsync order is right and a mutant with fsync after the rename failed; `main_reg` cannot touch `fold1_main` paths (MEASURED). Nits: N1 resume guard omits the switches; N2 parent directory not fsynced after mkdir; N3 total spend about $8.9 at midcourse overhead, so keep the spend tally stop. |
| record | NOT YET | Switches, paths, the bit-for-bit claim and the fsync line match the code; no names or paths. R1 (minor): DECISIONS says 65 of 78 state tensors; the trajectory model has 77, and the line names no reproducing script. R2 (minor): the owner-decision line omits the 12-hour cap, the cost and the unchanged patience, selection and seed. |
| tests | NOT YET | All 5 mutants killed (dropout in eval, augmenting the BatchNorm recompute, no reverse complement, `main_reg` writing `fold1_main`, fsync after the rename); the bit-for-bit check is sound for the cross-attention model in deterministic CPU mode (MEASURED). T1 (minor): the report's `augment` and `dropout` come from the `reg` dict, not from what ran; record `run.augment` and the blocks' dropout p. T2 nit: the trainer test cannot see a missing reverse complement (XChrom's test does). T3 nit: the bit-for-bit check omits adaLN. |

# Round 2 (a4ea7ce), closing round: the two lenses still open

| lens | verdict | findings |
|---|---|---|
| record | GOOD TO GO | R1 fixed: 67 of 77 tensors, source named (the count varies by pair; the reviewer's pair gave 65). R2 fixed: 12 h cap, about $3.70, total about $8.45, patience, selection and seed unchanged. No names or paths; commit message matches. Nit: say the count varies between runs. |
| tests | GOOD TO GO | T1 fixed: config takes `augment` from the trainer and `dropout` from the blocks; a mutant passing `augment=False` fails the smoke test (MEASURED); the reverse-complement assertion is right. |

All six lenses GOOD TO GO at a4ea7ce.
