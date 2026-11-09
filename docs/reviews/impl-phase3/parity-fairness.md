# Phase 3 review, parity B: fair comparison between models (commits 8519d40, 74a2ff4)

| id | severity | file | finding | evidence | fix |
|---|---|---|---|---|---|
| F1 | major | `train_xchrom.py` (`train`), DECISIONS | Nothing says how XChrom with TF input meets the step 4.3 pairs cap. Its loop counts epochs with no cap, and the uncommitted step 2.5 version also drops patience. | MEASURED by reading the code at HEAD and in the working tree, and by searching DECISIONS. | Before 4.3, record one length rule for every model, with the same patience and a cap that every model converges under. Keep `patience` in `train_xchrom.train`. |
| F2 | minor | `train.py` (`train`) | Decay on every parameter pulls the main model's LayerNorm gains toward 0 and adaLN's effective gain toward 1. | INFERRED. At the 3e8 cap, decay alone shrinks a weight by about 0.23. | Exclude norms, biases and `tf_emb` from decay, or record it. |
| F3 | minor | `train.py`, `train_xchrom.py` | On CUDA the transformer models run in fp16 and XChrom in fp32, unrecorded. | MEASURED by reading both loops and DECISIONS. | Record it, or use the same autocast. |
| F4 | minor | DECISIONS (step 3.2 row) | The 3.2 pilot sized training on the main model only, and the 4.3 cap does not say whose convergence sets it. | MEASURED. The 3.2 JSON holds `cross_attention` only. | Require every compared model's chr16 BCE to have stopped improving. |

**F1.** Main against XChrom with TF input is a pre-registered endpoint. At a shared 3e8 cap, XChrom gets about 9,000 steps and 14 passes. The main model gets about 293,000 steps (INFERRED arithmetic). DECISIONS shows XChrom underfitting at 30 passes, so the main model could win by default. XChrom's 600-epoch recipe would see about 44 times the cap. The comparison is unfair until one rule is recorded.

**Fair (MEASURED by reading the code and running the tests).**

- Both transformer models share one `train` function. They differ only in how `forward` passes the same `log1p(CP10k)` vector, and XChrom with TF input gets that vector too.
- They also share the sampler, seed, optimizer, schedule, clip, AMP, cap, patience, chr16 evaluation, `predict_logits` and checkpoint rule.
- `test_stem_runs_once_per_region_per_batch` passes for both models, so they draw identical batches.
- XChrom's optimizer, learning rate, schedule, clip, initialization and batch shape are recorded as reference parity.

**adaLN tiny real run.** The run used CPU, fold 1, 64 chr21 regions, 40 steps of 16 x 64 and 64 chr16 validation regions. It took 264 s. MEASURED from the scratch log.

| step | train BCE | chr16 BCE |
|---|---|---|
| 10 | 0.328 | 0.580 |
| 20 | 0.191 | 1.149 |
| 40 | 0.182 | 0.371 |

The conditioning layer left its zero initialization (absolute maximum 0.017), so the TF path receives gradient. Validation BCE was 0.174 against 0.165 for the per-region mean, which is expected this early.

VERDICT: NOT YET
