# Deviations

Every difference from a reference implementation (XChrom, scBasset, scvi-tools, CellTypist, Scrublet).

| Date | Reference | What differs | Why |
|---|---|---|---|
| 2026-11-08 | XChrom (`XChrom_model`) | The per-cell ATAC depth input is dropped from every model in the comparison grid. It is used only in the parity check (step 2.4). | Depth comes from the target modality (PLAN.md section 2, Depth term). |
| 2026-11-08 | scBasset (`scvi.external.SCBASSET`, `ScBassetModule`) | The stem keeps the conv stem and the first four tower blocks only. The last two tower blocks, the pre-bottleneck, the dense bottleneck and the cell embedding are dropped, and the 28 positions are projected to width-128 tokens. | Section 2, Main model: 28 tokens at a 48 bp stride feed the transformer. |
| 2026-11-08 | scBasset (`ScBassetModule.inference`) | Stochastic reverse complement and the ±3 bp shift are not inside the model. Augmentation, if any, belongs to the training loop (phase 3). | The M.1 tests need a deterministic forward pass; the plan does not yet decide augmentation. |
| 2026-11-08 | scvi-tools (`scvi.data.add_dna_sequence`) | Our 1,344 bp window is one base to the right of scvi's (same midpoint `(start + end) // 2`, but scvi passes 1-based inclusive coordinates to genomepy, so its window starts at 0-based `mid - 673`; ours starts at `mid - 672`). N is all-zero in our one-hot; scvi replaces N with a random base. If step 2.6 converts our one-hot to integer codes by argmax, N becomes A. | Our windows are fixed in step 1.5 and shared by every model. Step 2.6 should map all-zero rows to scvi's N handling explicitly. |
| 2026-11-08 | Keras scBasset tower (used by XChrom) | The stem uses scvi's per-block channel rounding, giving 288, 323, 362, 406. The Keras tower multiplies an unrounded running filter count and rounds once per block, giving 288, 323, 363, 407 (INFERRED from the architecture review, `docs/reviews/impl-trackM/architecture.md`; the Keras source is not in this repo). To be confirmed at step 2.4. | The stem follows `scvi.external.SCBASSET`, which the plan names as the reference. |
