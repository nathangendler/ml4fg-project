Phase 1 review, sequences lens. VERDICT: GOOD TO GO (nits only).
MEASURED: 28 windows re-extracted with pyfaidx match stored one-hot and coordinates exactly; windows [start + w//2 - 672, +1344) 0-based; ACGT order matches model and scvi; N all-zero; peak order equals atac.var_names and raw subset; 95,896-peak filter recomputed exactly; region split correct; metacell sums equal member sums.
Nits: S1 window one base right of scvi add_dna_sequence, N zero vs scvi random base, log it (argmax would turn N into A at 2.6); S2 assert chromosomes in chrom_sizes; S3 23 regions contain N, two ~1/3 N.
