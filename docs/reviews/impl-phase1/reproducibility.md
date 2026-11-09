Phase 1 review, reproducibility lens. VERDICT: GOOD TO GO (minors kept for the fix pass).
MEASURED: fresh-clone make data exits 0 in 322 s, 2.6 GB RSS; results and h5ad/h5 byte-identical, tsv.gz content-identical; figures unchanged; 78 tests pass; manifest hashes match re-downloads; load_fold 0.6-0.9 s; whole one-hot 0.96 s; repo objects 1.58 MiB.
| id | sev | finding | fix |
|---|---|---|---|
| R1 | minor | fetch writes to final path; partial downloads persist. | .part then rename after checks. |
| R2 | minor | CellTypist models not in manifest; fetched from live index; hash recorded but not checked. | Add v2 URLs and hashes; load from data/raw; assert. |
| R3 | minor | No sequence loader; random 16-region read 65 ms per batch. | load_sequences() in memory, used by load_fold. |
| R4-R7 | nit | Makefile deps and $(PY); umap/numba/leidenalg pins only in lock; dense-vs-CSR; gzip mtime. | Optional. |

## Re-review of d0f9014
R1-R3 fixed (bad-hash fetch leaves only .part; models load via hash-checked verified(); load_sequences in load_fold). Fresh-clone make data 359 s, outputs match committed results, h5ad/h5 byte-identical; 97 fast tests pass. Nit: make_figures loads sequences it never uses (2.0 GB RSS).
VERDICT: GOOD TO GO
