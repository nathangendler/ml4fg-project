# Brief: measure training time, single cells vs metacells

## Goal

Find how long one training epoch of the planned model takes on PBMC 10k multiome in three settings, using measured numbers wherever possible:

| Setting | Pairs per epoch |
|---|---|
| A. Single cells, all (cell, region) pairs | cells x regions |
| B. Single cells, 10% of pairs sampled per epoch | 0.1 x cells x regions |
| C. Metacells of about 30 cells, all pairs | (cells / 30) x regions |

## Fixed design (already decided, do not revisit)

- PyTorch.
- A conv stem on 1,344 bp one-hot DNA, run once per region and cached. Training time therefore excludes the stem. Report the stem's one-off cost separately.
- After the stem: 4 transformer layers, width 128, 4 heads. Each layer has DNA self-attention, then DNA-to-TF cross-attention, then a feed-forward block (4x width).
- TF tokens: a learned identity embedding per TF. Expression enters only as an additive bias, log1p(expression), on each TF key's cross-attention logit, the same for every head (TranscriptFormer style). Only expressed TFs are keys, padded per batch with a key mask, plus one always-present null key.
- The output is one logit per (cell, region) pair, trained with BCE against the open/closed label for single cells or the fraction open for metacells.
- TF list: Lambert 2018 human TFs that have a JASPAR 2024 CORE human motif and are detected in at least 1% of cells.

## Steps

1. **Data facts, measured.** Download into a new empty directory under the scratchpad:
   - `https://cf.10xgenomics.com/samples/cell-arc/2.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5`
   - the Lambert TF list (humantfs.ccbr.utoronto.ca)
   - the JASPAR 2024 CORE vertebrate non-redundant motif names, if reachable

   Then report:
   - the cell count after basic QC
   - the peak count after keeping peaks open in at least 1% of cells
   - the TF count after the rule above. If JASPAR is unreachable, say so and use Lambert TFs detected in at least 1% of cells.
   - the number of expressed (nonzero) TFs per single cell: median, 90th percentile and max
   - the same per metacell, using k-means groups of about 30 on RNA PCA within Leiden clusters as a proxy
2. **DNA token count.** Read `XChrom_model` in `/Users/nathangendler/Downloads/ML4FG-handoff/xchrom-reference/model_utils.py`, and scBasset's conv tower (calico/scBasset on GitHub, or `scvi.external.SCBASSET`). Report how many positions the full tower leaves from 1,344 bp. Benchmark two token counts: what the full tower leaves, and the length after stopping the tower at a 32x downsample (about 42).
3. **Prototype and measure.** Write the post-stem model from the fixed design, with random weights and random cached stem tokens. For each setting, use the measured TF key counts (pad to the 90th percentile and to the max). Then:
   - Time full training steps (forward, backward and Adam) on this Mac's best device (MPS if available, otherwise CPU). Do warmup, synchronize, and take the median of at least 20 steps. Choose the batch size that maximizes pairs per second.
   - Count FLOPs per pair with `torch.utils.flop_counter.FlopCounterMode`.
   - For reference, time XChrom's training step too (32-dim peak embedding dot 32-dim cell embedding, one peak against all training cells at once).
4. **Project to a T4.** No T4 is available, so this is a projection and must be labelled INFERRED. Use FLOPs per pair and a stated range of effective T4 throughput, and give the basis for that range. If you can fetch the GCP on-demand and spot prices for a T4 VM, cite the page. Otherwise label the price assumed.

## Report (under 500 words)

- One table per step. Every number is labelled MEASURED (with the script that produced it) or INFERRED (with the assumption behind it).
- A final table with these columns: setting, pairs per epoch, measured local pairs/s, local hours per epoch, projected T4 hours per epoch (low to high), projected dollars per epoch.
- The path to the benchmark script, so it can be rerun.
- Anything that contradicts the fixed design or the brief.

## Constraints

- Write only under `/private/tmp/claude-501/-Users-nathangendler-vscode/749626b5-2116-45f6-a422-c8ef7fb9353c/scratchpad/`. Keep downloads in their own directory and scripts in a different one. Run any Python that reads downloaded files with `-I`.
- If you need packages (scanpy, scikit-learn, h5py), create a venv under the scratchpad. Do not install into the base anaconda env.
- Do not message anyone, push anything, or start any cloud resource.
- Code gets no comments except a non-obvious why. Put no names in any file.
- Stop after about 60 minutes of work and report what you have.
