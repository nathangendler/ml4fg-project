Phase 1 review, test-validity lens. VERDICT: NOT YET (one major).
MEASURED: phase 1 tests 49 passed; full suite 80 passed, 1 skipped; full suite rewrites tracked results/trackM files (Track M issue). Mutations caught: 1 bp window shift, val->test cell move, NK markers in cluster rule, any->all. Survived: adjacent one-hot row swap, train/val metacell membership swap, PCA fit on all cells, shuffled cell labels, Scrublet threshold 0.12, dimer rule any, cluster rule >=.
| id | sev | finding | fix |
|---|---|---|---|
| T1 | major | Marker test reads a table written by the labelling script; stored labels never checked (label shuffle passes). | Recompute means from rna.h5ad obs.cell_type in test. |
| T2 | minor | No pinned counts or Scrublet settings. | Assert settings and retained counts. |
| T3 | minor | Metacell sums checked for one metacell only. | All metacells from cells.tsv. |
| T4 | minor | PCA-on-held-out leak untested. | Assert PCA mean equals training-cell HVG mean. |
| T5 | minor | Only 5 sequence rows checked. | var_names[atac_index]==peak all rows; ~500 sampled re-extractions. |
| T6 | minor | No TF with both monomer and dimer matrices in hand-built test. | Add. |
| T7-T9 | nit | 0.5 boundary row; pin peaks_kept; restating docstrings. | Optional. |

## Re-review of d0f9014
T1, T2, T3, T6 fixed (membership swap, PCA-on-all, shuffled labels, Scrublet 0.12, dimer any, exclusion removal all now caught). Open: T4 HVGs chosen on all cells pass (25% of HVGs differ); T5 adjacent row swap survives the 500-row sample.
VERDICT: NOT YET

## Third look at 5bc772f
T4 and T5 closed (HVG-on-all-cells and adjacent row swap now caught).
VERDICT: GOOD TO GO
