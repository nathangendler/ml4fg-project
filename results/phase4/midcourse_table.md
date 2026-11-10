# Midcourse results, fold 1 (B cells held out), validation only

Built by `scripts/midcourse_table.py` from `results/`. Validation metacells only; no test cell or test chromosome is scored. Mean baselines are oracles on chr16 (they average chr16 values of training metacells) and competitors on the train chromosomes. Per-region metrics exclude regions constant across units. The noise ceiling is the split-half Pearson ceiling and the observed-fraction oracle for AUROC, auPR and BCE.

## Training

| Model | Stopped by | Evaluations (passes) | Best evaluation | chr16 BCE, evaluations 1 / 2 / 3 | Training-loop hours |
|---|---|---|---|---|---|
| main (cross-attention) | budget | 12 | 3 | 0.2696 / 0.2650 / 0.2593 | 6.50 |
| adaLN | patience | 13 | 3 | 0.2659 / 0.2621 / 0.2598 | 4.46 |
| XChrom | patience | 34 | 24 | 0.2759 / 0.2646 / 0.2852 | 1.00 |
| XChrom with TF input | patience | 40 | 30 | 0.2675 / 0.2703 / 0.2790 | 1.20 |

## Validation metacells x chr16

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median | AUROC mean | auPR mean |
|---|---|---|---|---|---|---|---|---|
| per-region mean | oracle | 0.2355 | 0.8498 | 0.4513 | 0.0000 | 0.0000 | 0.5000 | 0.0981 |
| within-type mean | oracle | 0.2226 | 0.8800 | 0.4779 | 0.5054 | 0.5420 | 0.6713 | 0.1422 |
| main (cross-attention) | model | 0.2593 | 0.7998 | 0.3733 | 0.2675 | 0.2955 | 0.5976 | 0.1278 |
| adaLN | model | 0.2598 | 0.8013 | 0.3729 | 0.2816 | 0.3256 | 0.5982 | 0.1294 |
| XChrom | model | 0.2503 | 0.8236 | 0.3974 | 0.3402 | 0.3740 | 0.6171 | 0.1330 |
| XChrom with TF input | model | 0.2504 | 0.8232 | 0.3988 | 0.3169 | 0.3590 | 0.6109 | 0.1255 |
| noise ceiling | ceiling | 0.2026 | 0.9054 | 0.5175 | 0.5386 | 0.6172 | 0.8138 | 0.1959 |

## Validation metacells x train_chroms

| Model | Role | BCE | Pooled AUROC | Pooled auPR | Pearson mean | Pearson median | AUROC mean | auPR mean |
|---|---|---|---|---|---|---|---|---|
| per-region mean | competitor | 0.2117 | 0.8437 | 0.4215 | 0.0000 | 0.0000 | 0.5000 | 0.0826 |
| within-type mean | competitor | 0.1977 | 0.8825 | 0.4543 | 0.5249 | 0.5676 | 0.6874 | 0.1268 |
| RNA nearest neighbours | competitor | 0.1973 | 0.8830 | 0.4547 | 0.5297 | 0.5696 | 0.6950 | 0.1339 |
| main (cross-attention) | model | 0.2218 | 0.8200 | 0.3842 | 0.3045 | 0.3526 | 0.6165 | 0.1149 |
| adaLN | model | 0.2213 | 0.8224 | 0.3861 | 0.3178 | 0.3768 | 0.6164 | 0.1162 |
| XChrom | model | 0.2128 | 0.8457 | 0.4076 | 0.3804 | 0.4253 | 0.6389 | 0.1198 |
| XChrom with TF input | model | 0.2115 | 0.8493 | 0.4128 | 0.3576 | 0.4155 | 0.6315 | 0.1123 |
| noise ceiling | ceiling | 0.1787 | 0.9101 | 0.4940 | 0.5521 | 0.6331 | 0.8279 | 0.1794 |
