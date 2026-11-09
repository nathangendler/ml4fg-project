# Deviations

Every difference from a reference implementation (XChrom, scBasset, scvi-tools, CellTypist, Scrublet).

| Date | Reference | What differs | Why |
|---|---|---|---|
| 2026-11-08 | XChrom (`XChrom_model`) | The per-cell ATAC depth input is dropped from every model in the comparison grid. It is used only in the parity check (step 2.4). | Depth comes from the target modality (PLAN.md section 2, Depth term). |
| 2026-11-08 | scBasset (`scvi.external.SCBASSET`, `ScBassetModule`) | The stem keeps the conv stem and the first four tower blocks only. The last two tower blocks, the pre-bottleneck, the dense bottleneck and the cell embedding are dropped, and the 28 positions are projected to width-128 tokens. | Section 2, Main model: 28 tokens at a 48 bp stride feed the transformer. |
| 2026-11-08 | scBasset (`ScBassetModule.inference`) | Stochastic reverse complement and the ±3 bp shift are not inside the model. Augmentation, if any, belongs to the training loop (phase 3). | The M.1 tests need a deterministic forward pass; the plan does not yet decide augmentation. |
