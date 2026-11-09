Compute round 2. Probes in a session scratchpad (r2c/), not included in the repo.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| C9 | major | 3.1 | "Resampled each epoch" = one fixed 64-metacell set for all ~86k regions in an epoch. | MEASURED: PLAN 3.1. INFERRED: ~270 train metacells per PBMC fold. | Resample every batch, stratified by cell type, or give each region batch a different slice so an epoch covers every pair. | plan edit |
| C10 | major | 3.1, 4.3, 5 | Epoch covers 64/n of pairs: 50 epochs ~12 full passes PBMC, ~2 bone marrow; hides undertraining or cost multiplier. | INFERRED: 64/270 ~24%; 64/~1,600 ~4%. | Cap training in pairs seen; use 4.3's measured epochs-to-early-stop in BUDGET.md; price bone marrow by pairs. | plan edit |
| C11 | major | 4.2 | Resume check cannot pass as written and skips the likely failure. | INFERRED: CUDA mem-efficient SDPA backward nondeterministic. MEASURED: no GradScaler state listed. | Save scaler, worker seed, metacell schedule; tolerance or deterministic CPU pytest; one real preemption via simulate-maintenance-event resuming from GCS; say where the wrapper runs. | plan edit |
| C12 | minor | M.3, 3.1 | Regions per batch R unset (sets BatchNorm batch); M.3 no threshold; MPS has no peak-memory API. | MEASURED: torch 2.8 torch.mps APIs. | Fix R >= 16; on VM in 4.1 assert torch.cuda.max_memory_allocated < 14 GB. | plan edit |
| C13 | minor | 3, M.1 | 4 MB/pair from proxy that copies TF K/V per pair; under 3.1 keys are per metacell. | MEASURED: bench.py Layer.forward gathers ckv(tf_emb)[key_idx] per pair. | Cross-attention once per metacell with R x 28 region tokens as queries; pad keys to multiple of 8. | plan edit |
| C14 | minor | 2.4 | Parity inputs underspecified. | MEASURED: Zenodo 1_within_sample.zip only weights + history; h5 weights-only Keras 2.6.0, no n_cells dependence; 2_cross_samples (135 MB) weights + s1d1_s2d1.h5ad; 4_covid (1 GB) weights + pbmc10k h5ads. | Name 2_cross_samples; pinned XChrom/TF CPU env file; AUROC tolerance; logit parity on random inputs. | plan edit |
| C15 | minor | 5 | "3 x 13 runs" mismatches 7.2; if all runs cost like the main model, phase 7 is $78-117. | MEASURED: 7.2 lists 11 runs/fold + 1. | Cost by model type; price knockouts and single-cell headline. | plan edit |

C10: bone marrow at PBMC coverage ~6x cost: $6-9/run, $230-350 for 39 runs (INFERRED).
Checked fine: fp16/bf16 autocast + SDPA with float bias and -inf padding run on MPS (MEASURED); section 5 per-epoch arithmetic 1.50e15 FLOPs, ~6 h for 50 epochs at 3.5 TFLOPS.

VERDICT: NOT YET
