# Phase 3 review round 2: simplicity and record

All nine round 1 findings are fixed. The new commits (235b69c, 965ec87, fea674e, 5602e6b) add no blocker or major.

| id | round 1 issue | status | evidence |
|---|---|---|---|
| R1 | Open issues not recorded | fixed | MEASURED. The step 3.2 line records the chr16 curve (0.277 to 0.299) against the chr21 gate BCE (0.226 down to 0.188), the per-region-mean oracle (0.2355), the within-type oracle (0.2226), and that the best-chr16 checkpoint fails. All match the results JSON and baselines_fold1.json. |
| R2 | Contended throughput not labelled | fixed | MEASURED. 742 to 1,027 pairs/s is labelled as contended, and train_seconds and wall_seconds match the text. |
| R3 | "Two hours" arithmetic | fixed | MEASURED. The text now gives about 1.9 s per step and 87 min. |
| R4 | Pilot number not in results | fixed | MEASURED. 0.2034 is removed. |
| R5 | Pearson checkpoint unnamed | fixed | MEASURED. Last step, Pearson 0.453. |
| R6 | No committed command | fixed | MEASURED. `make small-run`, with no arguments. |
| S1 | Duplicate score block | fixed | MEASURED. One score block. |
| S2 | Unused pass-through options | fixed | MEASURED. Now constants. |
| S3 | Two clocks in the history | fixed | MEASURED. train_seconds and eval_seconds are recorded separately. |

## Owner decisions recorded honestly (MEASURED)
- **3.2 gate.** Recorded as "Result of record: FAIL" with margins of -0.0261 and -0.0735. It counts as passed only as a last-step sanity check, and the failure and the rising chr16 curve stay in the record. The JSON `pass` is false.
- **Labelling.** The cause is labelled as inferred and not tested.
- **Tripwire.** Recorded in DECISIONS and in PLAN step 4.3. `Trainer.evaluate` sets `tripped = best >= threshold` at the n-th evaluation. Its cost of about 6.6e7 pairs, or $0.25 to $0.35, follows from the rates in section 5.
- **Debug numbers.** They match small_run_debug.json.
- **Commits and names.** The commit messages match their diffs, and the files contain no names and no absolute paths.

## Nits
- N1. The `fraction_open` import in train.py is not used.
- N2. DECISIONS cites the phase 3 review, which has not been committed yet.
- N3. phase3_debug.py has no Makefile target.
- N4. `small_run_data` sits in the library module. This is acceptable.

VERDICT: GOOD TO GO
