# Runtime B review: step 3.2 data path, leakage and scoring (8519d40, 74a2ff4)

A scratch script (repro) reloaded both saved checkpoints (`data/processed/phase3/`, git-ignored) on CPU and rescored them.

| Check | Result | Evidence |
|---|---|---|
| Training units / regions | 260 metacells, all split `train`; 1,225 regions, all chr21, region split `train` | MEASURED, repro |
| Checkpoint units / regions | 31 metacells, all `val`; 3,635 regions, all chr16 | MEASURED, repro |
| Test cells, test chromosomes, held-out lineage | none in train or val units; `heldout` false in both; chr8, chr9 not touched | MEASURED, repro |
| Labels vs regions and units | `cell.obs`, `cell.obs_train` match counts / n_cells, max diff 1.1e-16 | MEASURED, repro |
| TF inputs vs units | `expr[cell.units]` equals TF input built from the val metacells alone, diff 0; 406 TFs | MEASURED, repro |
| Baselines | per-region mean 0.19980 / 0.83452, within-type mean 0.18540 / 0.87950, via `baselines.region_mean`, `baselines.type_mean`, `metrics.score` on the same 31 x 1,225 | MEASURED, repro equals JSON |
| Last step | BCE 0.187368, pooled AUROC 0.872413, chr16 BCE 0.29724 | MEASURED, repro equals JSON to 1e-8 |
| Best-chr16 (step 1,680) | BCE 0.197064, pooled AUROC 0.854690, chr16 BCE 0.28246 | MEASURED, repro equals JSON and history |

The data path is clean. The script asserts chr21 is a train chromosome. Model and baselines are scored by the same `metrics.score` on the same units and regions. It is the `all` block of `metrics.evaluate`, as for the committed baselines.

## Findings

| id | sev | file | finding | evidence | fix |
|---|---|---|---|---|---|
| D1 | minor | `docs/DECISIONS.md` (3.2 line), commit message | Both checkpoints are reported as passes, last step first. Under the step 4.3 selection rule the result of record is best-chr16, with a thin margin (0.0027 BCE, 0.020 AUROC, one seed, no interval). Here the rule did not pick the last step. | MEASURED, JSON and repro | Name best-chr16 as the gate result. Call the last-step numbers diagnostic. State the margin. |
| D2 | minor | `docs/DECISIONS.md` (3.2 line) | Not recorded: on chr16 the model's BCE (0.282 to 0.320) is worse than the per-region mean (0.2355) and within-type mean (0.2226), and near a single global mean (0.3224). After step 1,680, chr16 BCE rises while the chr21 gate improves, so selection picks the checkpoint that is worse on the gate. Phase 4 relies on this signal. | MEASURED, JSON history, `results/phase2/baselines_fold1.json`, repro. Cause INFERRED: too few regions or eval-mode normalization. | Record it. Before 4.3, check chr16 tracks the gate on a larger run. |
| D3 | nit | `scripts/phase3_small_run.py` | With default arguments, `fit_regions` and `chrom_regions` are identical. | MEASURED, JSON | Emit `chrom_regions` only when `--n-regions` is set. |

D1 and D2 are record points. The gate passed: both checkpoints beat the per-region mean on both metrics, and the numbers reproduce exactly.

VERDICT: NOT YET
