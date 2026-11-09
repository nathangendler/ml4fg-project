# Deviations

Every difference from a reference implementation (XChrom, scBasset, scvi-tools, CellTypist, Scrublet).

| Date | Reference | What differs | Why |
|---|---|---|---|
| 2026-11-08 | XChrom (`XChrom_model`) | The per-cell ATAC depth input is dropped from every model in the comparison grid. It is used only in the parity check (step 2.4). | Depth comes from the target modality (PLAN.md section 2, Depth term). |
