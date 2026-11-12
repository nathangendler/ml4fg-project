# Midcourse results, fold 1 (B cells held out), validation only

Built by `scripts/midcourse_table.py` from `results/`. Validation metacells only; no test cell or test chromosome is scored. Mean baselines are oracles on chr16 (they average chr16 values of training metacells) and competitors on the train chromosomes. Per-region metrics exclude regions constant across units. The noise ceiling is the split-half Pearson ceiling and the observed-fraction oracle for AUROC, auPR and BCE. Regions scored excludes the constant regions; their sum is the cell's region count. Each model's chr16 row is its best of N evaluations on that same cell (checkpoint selection), so it reads optimistic; its train-chromosome row scores the same checkpoint with no selection on that cell.

On chr16, no model beats either oracle (per-region or within-type mean) on BCE or pooled AUROC, or the within-type mean on mean Pearson (the per-region mean has Pearson 0 by construction). XChrom has two seeds and every other model one, so main against adaLN is not resolved here.

## Training

| Model | Stopped by | Evaluations (passes) | Best evaluation | chr16 BCE, evaluations 1 / 2 / 3 | Training-loop hours |
|---|---|---|---|---|---|
| main (cross-attention) | budget | 12 | 3 | 0.2696 / 0.2650 / 0.2593 | 6.50 |
| adaLN | patience | 13 | 3 | 0.2659 / 0.2621 / 0.2598 | 4.46 |
| XChrom | patience | 34 | 24 | 0.2759 / 0.2646 / 0.2852 | 1.00 |
| XChrom with TF input | patience | 40 | 30 | 0.2675 / 0.2703 / 0.2790 | 1.20 |
| main, regularized | budget | 22 | 14 | 0.2685 / 0.2630 / 0.2539 | 12.00 |
| XChrom, seed 1 | patience | 50 | 40 | 0.2711 / 0.2637 / 0.2629 | 1.54 |
| adaLN, regularized | patience | 20 | 10 | 0.2646 / 0.2595 / 0.2540 | 6.68 |

The main model's budget stop was the owner's chosen end for its resumed run (`--max-hours 6.5`, `docs/DECISIONS.md`, 2026-11-10), after its tripwire tripped at evaluation 3.

## Validation metacells x chr16

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median | AUROC mean | AUROC median | auPR mean | auPR median | Regions scored | Constant regions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-region mean | oracle | 0.2355 | 0.8498 | 0.4513 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.0981 | 0.0368 | 3635 | 0 |
| within-type mean | oracle | 0.2226 | 0.8800 | 0.4779 | 0.5054 | 0.5420 | 0.6713 | 0.6659 | 0.1422 | 0.0805 | 3635 | 0 |
| main (cross-attention) | model | 0.2593 | 0.7998 | 0.3733 | 0.2675 | 0.2955 | 0.5976 | 0.5752 | 0.1278 | 0.0626 | 3635 | 0 |
| adaLN | model | 0.2598 | 0.8013 | 0.3729 | 0.2816 | 0.3256 | 0.5982 | 0.5813 | 0.1294 | 0.0650 | 3635 | 0 |
| XChrom | model | 0.2503 | 0.8236 | 0.3974 | 0.3402 | 0.3740 | 0.6171 | 0.6006 | 0.1330 | 0.0689 | 3635 | 0 |
| XChrom with TF input | model | 0.2504 | 0.8232 | 0.3988 | 0.3169 | 0.3590 | 0.6109 | 0.5991 | 0.1255 | 0.0612 | 3635 | 0 |
| main, regularized | model | 0.2504 | 0.8253 | 0.4025 | 0.3557 | 0.3832 | 0.6272 | 0.6119 | 0.1368 | 0.0740 | 3635 | 0 |
| XChrom, seed 1 | model | 0.2511 | 0.8222 | 0.3971 | 0.3376 | 0.3629 | 0.6217 | 0.6020 | 0.1345 | 0.0703 | 3635 | 0 |
| adaLN, regularized | model | 0.2523 | 0.8230 | 0.3966 | 0.3639 | 0.4054 | 0.6297 | 0.6162 | 0.1376 | 0.0740 | 3635 | 0 |
| noise ceiling | ceiling | 0.2026 | 0.9054 | 0.5175 | 0.5386 | 0.6172 | 0.8138 | 0.8442 | 0.1959 | 0.1328 | 3635 |  |

## Validation metacells x the train-chromosome regions

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median | AUROC mean | AUROC median | auPR mean | auPR median | Regions scored | Constant regions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-region mean | competitor | 0.2117 | 0.8437 | 0.4215 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.0826 | 0.0312 | 84402 | 71 |
| within-type mean | competitor | 0.1977 | 0.8825 | 0.4543 | 0.5249 | 0.5676 | 0.6874 | 0.6925 | 0.1268 | 0.0708 | 84402 | 71 |
| RNA nearest neighbours | competitor | 0.1973 | 0.8830 | 0.4547 | 0.5297 | 0.5696 | 0.6950 | 0.7005 | 0.1339 | 0.0776 | 84402 | 71 |
| main (cross-attention) | model | 0.2218 | 0.8200 | 0.3842 | 0.3045 | 0.3526 | 0.6165 | 0.5999 | 0.1149 | 0.0582 | 84402 | 71 |
| adaLN | model | 0.2213 | 0.8224 | 0.3861 | 0.3178 | 0.3768 | 0.6164 | 0.6082 | 0.1162 | 0.0595 | 84402 | 71 |
| XChrom | model | 0.2128 | 0.8457 | 0.4076 | 0.3804 | 0.4253 | 0.6389 | 0.6305 | 0.1198 | 0.0640 | 84402 | 71 |
| XChrom with TF input | model | 0.2115 | 0.8493 | 0.4128 | 0.3576 | 0.4155 | 0.6315 | 0.6321 | 0.1123 | 0.0552 | 84402 | 71 |
| main, regularized | model | 0.2061 | 0.8613 | 0.4281 | 0.4178 | 0.4649 | 0.6552 | 0.6525 | 0.1253 | 0.0689 | 84402 | 71 |
| XChrom, seed 1 | model | 0.2082 | 0.8560 | 0.4227 | 0.3874 | 0.4232 | 0.6471 | 0.6364 | 0.1221 | 0.0659 | 84402 | 71 |
| adaLN, regularized | model | 0.2078 | 0.8573 | 0.4255 | 0.4125 | 0.4641 | 0.6526 | 0.6478 | 0.1254 | 0.0685 | 84402 | 71 |
| noise ceiling | ceiling | 0.1787 | 0.9101 | 0.4940 | 0.5521 | 0.6331 | 0.8279 | 0.8598 | 0.1794 | 0.1221 | 84402 |  |
