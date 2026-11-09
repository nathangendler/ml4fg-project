Compute round 3. Checked correct: 16x64 batch (~4 GB fp32 upper bound); once-per-metacell cross-attention; pairs cap (~13 passes PBMC, ~2 bone marrow); section 5 arithmetic (~$50 total); two-stage resume and CUDA peak memory.

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| C16 | major | 2.6, 5 | scvi SCBASSET defaults: max_epochs=1000, early_stopping_monitor="auroc_train", no precision; AUROC on target.int() meaningless for fractions; default region validation split can leak test regions. ~20 h, $4-5 if it runs to cap. | MEASURED: scvi-tools SCBASSET.train defaults; ScBassetModule BCEWithLogitsLoss on raw X, AUROC on target.int(). | Pass only training-chromosome regions; max_epochs from pairs cap; stop on BCE for chr16 x training metacells (own callback); train_size=1.0; price ~$5. | plan edit |
| C17 | minor | 2.4 | Parity env unbuildable natively on arm64 as pinned; host unnamed. | MEASURED: PyPI tensorflow 2.6.0 and h5py 3.1.0 x86_64-only on macOS; tensorflow-macos 2.6.0 cp38 arm64; uname arm64. | Name host: Mac with tensorflow-macos==2.6.0 + conda-forge h5py, or VM CPU. | plan edit |
| C18 | minor | 1.7 | k=round(15/30)=0 crashes k-means. | MEASURED: round(0.5)=0. | k=max(1, round(n/30)); test at n=15. | plan edit |
| C19 | minor | 4.2, 7 | Phase 7 ~180 serial T4 h (~7.5 days) unsized; Mac wrapper must stay awake. | INFERRED | Size phase 7 in days; caffeinate, or Cloud Shell/Scheduler wrapper. | plan edit |
| N1-N5 | nit | | 5.6-7.5 h wording; AMP fp16 + GradScaler round-trip assert; peak memory at 392 keys + max_memory_reserved; proportional type sampling; price single-cell run. | | | |

VERDICT: NOT YET
