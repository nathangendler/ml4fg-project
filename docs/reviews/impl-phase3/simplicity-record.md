# Steps 3.1 and 3.2 review: simplicity and record

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| R1 | major | DECISIONS.md, step 3.2 line | No open issue is recorded. Chr16 validation BCE (0.282 to 0.320) sits above the chr16 per-region mean reference (0.236). It rises after step 1,680. The best-chr16 checkpoint is worse on the gate than the last step. | MEASURED: small_run_fold1.json `history`; baselines_fold1.json `val_metacells_x_chr16` region_mean bce | Record all three for 4.3. |
| R2 | minor | same | "About 2 s per step on MPS" is a contended rate but is not labelled as one. | MEASURED: `train_pairs_per_s` 499 to 634 | Label it. |
| R3 | minor | same | "Two hours allow about 37 visits" is wrong. Two hours at 2 s per step is about 47 visits; the run took 87 min. | MEASURED: `steps`, `train_seconds` | State the real budget. |
| R4 | minor | same | The pilot BCE (0.2034) is in no file under `results/`. | MEASURED: ls-tree | Commit the pilot or drop the number. |
| R5 | minor | same | "The model's 0.463" names no checkpoint. It is the last step; best-chr16 is 0.360. | MEASURED: JSON | Name it. |
| R6 | minor | README.md, Makefile | No committed command for step 3.2. | MEASURED | Add one. |
| S1 | minor | phase3_small_run.py `--n-regions`, `sets` | The recorded run does not use this option, yet it makes the JSON hold every score twice (`fit_regions` = `chrom_regions`). | MEASURED: 1,225 = 1,225, identical blocks | Drop the option. |
| S2 | nit | phase3_small_run.py | `--models adaln`, `--patience`, `--lr` and `--weight-decay` go unused. | MEASURED: config | Keep only if 4.3 uses this script. |
| S3 | nit | train.py `train` | History `seconds` includes evaluation; `train_pairs_per_s` does not. Two clocks. | MEASURED: code | Use one clock. |

**R1.** Step 4.3 early-stops on this chr16 BCE. In this run, chr16 selection picked a checkpoint that does worse on the gate (BCE 0.1971 against 0.1874). Nothing records this, so 4.3 inherits it unseen.

**Clean.** The sampler change from independent draws to permutation streams is recorded, with the right miss probability (0.085). The 2n - 1 coverage bound holds. The recorded run size is right (2,800 steps, 2,867,200 pairs, 36.6 visits, 9.0 passes). AdamW at lr 1e-3 is recorded. The gate numbers match the JSON. Commit messages match their diffs. No names, no absolute paths, no data files; `.pt` files go to ignored `data/`. Script defaults reproduce the run. train.py has no inline comments, reuses `device`, `cell_inputs`, `loss`, `score` and `grid_cell`, and differs enough from `train_xchrom.train` to stand alone.

VERDICT: NOT YET
