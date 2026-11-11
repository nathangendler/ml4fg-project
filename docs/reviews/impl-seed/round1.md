# Review: `--seed N` and `adaln_reg`

Owner decisions 2026-11-11: the midcourse-phase cap is $20 and the total budget $200. Under that cap the orchestrator chose to run XChrom with seed 1 and then `adaln_reg`.

# Round 1 (cf46766, 7bd2594)

| lens | verdict | findings |
|---|---|---|
| record | NOT YET | Owner lines match; the `--seed` line matches the code; PLAN wording accurate; no names or paths (MEASURED). R1 (minor): the `--seed` reason says "owner decision"; it was the orchestrator's choice. R2 (minor): the runs line lost the stated purposes (seed-to-seed spread; does cross-attention add anything once both are regularized). R3 (minor): no hour cap or cost recorded for either run. Nits: R4 the Compute row in DECISIONS also says $100, and the $80 trigger is unaddressed; R5 docstring says a driver "logs" to the `_s<N>` name; R6 leave history alone. |
| data | GOOD TO GO | Full-run regions identical at seeds 0 and 1 for both `fold_data` and `gate_data` (every region, in order); `DATA_SEED = 0` keeps smoke subsets fixed; metacells, BatchNorm regions and scoring do not depend on the run seed; no test-grid number (MEASURED). Nit: the seed test stubs the Trainer, so a seed leaking into the BatchNorm draw would not be caught. |
| fairness | NOT YET | XChrom seed 1 differs from seed 0 only in randomness (same arrays, patience, epoch cap; 11 of 33 tensors differ); adaln_reg matches main_reg on arrays, first 5 batches, patience, tripwire, augment and dropout (MEASURED). F1 (minor): no `--max-hours` recorded for either run; equal hours buy unequal passes. Nits: F2 one seed pair is one XChrom difference, not a noise band for main against adaLN; F3 the report records "cuda" but not the GPU model. |
| loop | GOOD TO GO | Resumes stay exact at seed 1 for main and adaLN trainers, XChrom and the whole script; `_s<N>` paths stay separate; a seed 1 run refuses seed 0 checkpoints ("does not match") (MEASURED). Nits: L1 the next VM driver must build its log and report names with the `_s<N>` suffix; L2 the docstring's GCS copy path should read `fold1_<model>[_s<N>]`. |
| design | GOOD TO GO | `--seed` is minimal; seed 0 reports identical to 55f2991 for main, xchrom and adaln at smoke 2 in deterministic mode; `adaln_reg` has p = 0.2 in all 4 blocks and shares `main_reg`'s entry; fixing the data seed is right (MEASURED). Nits: D1 reject negative seeds; D2 record `data_seed` in the config; D3 print the run name at startup. |
| tests | GOOD TO GO | 5 targeted tests pass; 4 mutants killed (seed leaking into data, seed not reaching batch order, seed 1 sharing seed 0 paths, `adaln_reg` without regularization) (MEASURED). Nits: T1 pin one seed-0 weight checksum against earlier code; T2 BatchNorm draw not covered (constant seed, untouched). |

# Round 2 (b5f94e6): the two lenses still open

| lens | verdict | findings |
|---|---|---|
| record | NOT YET | R1 to R5 fixed; no names or paths. New minor: the stopped_by sentence is unclear (replace with "The midcourse report's comparison of `main_reg` with `adaln_reg` gives each run's `stopped_by` side by side."); the $80 ask-the-owner rule is in PLAN step 4.1, and section 5's $80 rule is cut seeds first. Nit: say where the $19 spend guard comes from. |
| fairness | GOOD TO GO | F1 to F3 fixed: caps and costs recorded, the one-seed framing kept, `runtime.gpu` recorded; seed 0 training unchanged; 3 targeted tests pass, including the xchrom case of the seed 0 test (MEASURED). |

# Round 3 (dc6d46d): record only

| lens | verdict | findings |
|---|---|---|
| record | GOOD TO GO | All three wording fixes in; no names or paths; the commit message matches. |

All six lenses GOOD TO GO at dc6d46d.
