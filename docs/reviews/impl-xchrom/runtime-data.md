# Runtime B review: XChrom fold 1 data path, leakage and scoring (d5f99ce, a4a5255)

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| R1 | minor | `scripts/xchrom_fold1.py` (argparse defaults) | The defaults (16,384 regions, 15 epochs, patience 3) are the abandoned first run, not the recorded one (4,096, 30, 10). A plain rerun overwrites the gate result with another config. | MEASURED. Defaults against `config` in the results JSON and the `DECISIONS.md` step 2.5 line. | Set the defaults to 4096/30/10, or store `sys.argv` in `config`. |
| R2 | minor | `scripts/xchrom_fold1.py` | It builds its own indices and calls only `metrics.score`. The decision line says `grid.grid_cell` builds every validation cell "for this script, phase 4 and XChrom". The baselines still match `baselines_fold1.json` within 1e-9. | MEASURED | Use `grid_cell` plus `M.evaluate`, subset to `fit_regions` for the gate. Or amend the decision line. |
| R3 | minor | `scripts/xchrom_fold1.py` (`report.update`) | `--kinds rna` keeps a stale `xchrom_tf` entry from an older config under the new `config`. | INFERRED from the code | Write only the current run's models, or put the config in each entry. |

## Checked and clean

All MEASURED, by rescoring the saved checkpoints on CPU.

- **RNA PCs.** HVGs and PCA are fit on training cells only. The z-score uses training metacells only, and training columns come out mean 0 and SD 1.
- **TF input.** It is `log1p(CP10k)` over 406 TFs, as the main model's inputs. Rows follow the fold's metacell order.
- **Labels and order.** Fraction open is in [0, 1]. Region columns and sequence rows follow `regions` order. Every member cell's split equals its metacell's split.
- **Splits.** Validation has 31 metacells, none from the held-out lineage. The 4,096 fit regions (seed 0) come only from train chromosomes. Early stopping uses validation × chr16. No chr8, chr9 or test metacell is touched.
- **Gate.** The model and `region_mean` are scored on the same 31 × 4,096 matrix.
- **Reproduction.** Every reported value reproduces within 5e-9.

| model | val BCE (fit regions) | pooled AUROC | best chr16 BCE |
|---|---|---|---|
| xchrom_rna | 0.248375 | 0.77075 | 0.27066 |
| xchrom_tf | 0.243747 | 0.77630 | 0.26790 |

## Why it loses (not a data defect)

Both models also lose to the per-region mean on their own training metacells × fit regions (MEASURED).

| model | train BCE | per-region mean BCE | train pooled AUROC | per-region mean AUROC | mean prediction | observed mean |
|---|---|---|---|---|---|---|
| xchrom_rna | 0.249 | 0.217 | 0.775 | 0.843 | 0.109 | 0.085 |
| xchrom_tf | 0.245 | 0.217 | 0.778 | 0.843 | 0.103 | 0.085 |

Shuffling the validation cells raises BCE by only 0.006 (RNA) and 0.002 (TF). The models underfit and are miscalibrated on their own training data, so the data path is not the cause. A likely cause is the small training budget, about 800 optimizer steps where XChrom runs up to 1,000 epochs (INFERRED). Debug the training budget before step 4.3.

VERDICT: NOT YET

## Round 2 (8dddd54)

Round 1 fixes, all MEASURED.

- **R1, fixed.** The defaults are 512 regions, 600 epochs and evaluation every 10 epochs. They match `config` and the decision line.
- **R2, fixed.** `train_xchrom.gate_data` builds the data from `grid_cell` for validation × train chromosomes and validation × chr16. The baselines equal `baselines_fold1.json` exactly on all train chromosomes.
- **R3, fixed.** Each entry carries its own config, and `same_protocol` drops mismatched entries.
- **Merge.** Against the pre-rerun file `rna_only.json`, the RNA entry, the baselines, `earlier_runs`, `config` and `runtime` are identical. `earlier_runs[0]` equals a4a5255's entry. `earlier_runs[1]` holds a4a5255's two histories and scores.

**Leakage.** The 512 fit regions are all on train chromosomes. Scoring uses only validation metacells, and training uses only training metacells. The training targets equal `obs_train[:, fit]`. Checkpoint selection uses validation × chr16, and no test unit or chromosome is touched.

**Reproduction.** On CPU, from the four saved checkpoints:

| model | checkpoint | fit BCE | pooled AUROC | chr16 BCE |
|---|---|---|---|---|
| rna | last | 0.201880 | 0.87990 | |
| rna | best | 0.244440 | 0.77293 | 0.277046 |
| tf | last | 0.204570 | 0.87908 | |
| tf | best | 0.236784 | 0.79812 | 0.283037 |
| region_mean | | 0.214102 | 0.84561 | |

Every value matches the JSON within 1e-8.

| id | severity | finding | fix |
|---|---|---|---|
| N1 | nit | `all_train_chroms` includes the 512 fit regions, but the decision line reads it as unseen regions. Unseen-only BCE would shift by about 0.0004, so the conclusion holds (INFERRED, arithmetic). | Rename it, or score `all_train_chroms` minus `fit`. |
| N2 | nit | The top-level `runtime` comes from the TF rerun. The RNA run shared the MPS. The values are the same. | Move `runtime` into each entry. |

VERDICT: GOOD TO GO
