Lens: compute, runtime and engineering feasibility. Probe of benchmark Model at 28 tokens, 387 keys + null key; outputs in bench/review-probes/lens-compute/probe.py.

| Quantity | Value |
|---|---|
| FLOPs per pair, 28 tokens, 342 / 387 keys | 219M / 226M |
| Stem (4 tower blocks, 28 tokens), fwd+bwd FLOPs per region | 2.98G |
| Mac MPS throughput, 28 tokens, 387 keys | 759 pairs/s (section 3 quotes 1,301 and 1,110) |
| MPS memory, 528 to 1,056 pairs | 3.3 to 5.4 GB, ~4 MB per pair, ~1 GB per region at ~264 metacells |

| id | sev | step | finding | evidence | fix | type |
|---|---|---|---|---|---|---|
| C1 | major | 5, 4.1, 7.2-7.3 | Cost estimate has no epoch count, uses wrong token/key numbers, leaves bone marrow unpriced. | MEASURED: summarize.py has no epochs term; probe numbers. INFERRED: bone-marrow arithmetic. | Restate cost as FLOPs/epoch x epochs to converge, per dataset. Set epoch cap now. Rerun 4.1 gate on bone marrow before 7.3. | plan edit |
| C2 | major | 3.1 | All metacells in every batch fits ~12 regions/batch on a T4 for PBMC, ~2 for bone marrow; stem BatchNorm sees tiny batches. | MEASURED: probe memory; bench.stem uses BatchNorm1d. INFERRED: 16 GB T4. | Fixed subset of ~64 metacells per batch; stem ~17% of pair FLOPs, still once per region per batch. AMP and fused SDPA. Test that a real-size batch fits. | plan edit |
| C3 | major | 2.3 | Training the TF 2.6 original from scratch for parity costs money and is a weak check. | MEASURED: train_XChrom runs 1,000 epochs with EarlyStopping on training auc, patience 50; requirements.txt pins tensorflow-gpu 2.6, h5py 3.1; HANDOFF says weights on Zenodo. | Load Zenodo weights into the port, compare outputs on fixed inputs to 1e-4 with augmentation/noise/dropout off; then test AUROC with those weights. Train neither for parity. | plan edit |
| C4 | minor | 3, 4.1 | Section 3 throughput rows are a proxy not comparable with the plan's model. | MEASURED: bench.make_batch random tokens, no stem, no RoPE, per-pair key counts. | Replace with 28-token, 388-key benchmark including the stem. | plan edit |
| C5 | minor | 6 risks | Per-epoch checkpoint can lose ~3 h of bone-marrow work per preemption; stopped spot VM does not restart; resume untested. | INFERRED from C1 | Checkpoint every 15 min (model, optimizer, scheduler, RNG, sampler); restart wrapper; kill-and-resume test. | plan edit |
| C6 | minor | 4.1 | New GCP project starts with zero GPU quota. | INFERRED | Request quota in phase 0. | plan edit |
| C7 | minor | 2.4, 2.5 | "Trains without divergence" and "scored" are proxies. | MEASURED: plan text | Require beating per-region mean on validation. | plan edit |
| C8 | minor | 5 | 10 TFLOPS high end exceeds T4 fp32 peak 8.1; needs AMP, never mentioned. | MEASURED: summarize.py T4_EFF | Adopt AMP, or use ~3 to 4 TFLOPS. | plan edit |

C1: keys pad to max 388 since every batch holds every metacell. PBMC fold ~264 train metacells x ~86k train regions = ~23M pairs/epoch, ~5.4e15 FLOPs, ~0.4-0.5 h/epoch on T4 (INFERRED). Bone marrow ~69k cells, ~1,600 train metacells, ~1.6e8 pairs, 3.6e16 FLOPs/epoch, ~3 h on T4. 30 epochs at ~$0.2/h spot: ~$18 per bone-marrow run; section 5 run list costs several times $100.
C2: throughput flat 528 to 1,056 pairs; memory is the limit. ~1 GB/region fp32 caps T4 near 12 regions; bone marrow ~2. BatchNorm from 2 sequences is noise; ~43k steps per bone-marrow epoch. 3.1's test passes regardless.
C3: TF 2.6 needs Python <=3.9, CUDA 11.2. CPU 40-75 min/epoch; early stopping on training AUC rarely fires. GPU ~$4-7/run unbudgeted. "Within 0.01 AUROC" between two nondeterministic runs is unreliable. Zenodo weights make it deterministic.

VERDICT: NOT YET
