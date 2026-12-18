# ml4fg-project

This project predicts single-cell chromatin accessibility from DNA sequence and transcription factor (TF) expression. The cells come from the 10x PBMC 10k multiome dataset and are grouped into metacells of about 30 cells. A model reads a 1,344 bp region and a metacell's TF expression, and predicts the fraction of the metacell's cells in which the region is open. The main model uses cross-attention from DNA tokens to TF tokens. The comparison models are an adaLN control and XChrom given the same TF input.

Each of the three folds holds out one lineage (B cells, monocytes, or ILC). Every fold tests on the held-out chromosomes chr8 and chr9. For test cells of cell types seen in training, the adaLN control has the highest per-region Pearson in all three folds (0.17 to 0.39, against 0.14 to 0.37 for cross-attention). Within the held-out lineages, the per-region Pearson of the three models is between -0.07 and 0.04, and the noise ceilings are between 0.18 and 0.27 (`figures/report/numbers.json`).

## Set up the environment

The environment targets an Apple-silicon Mac (arm64) with conda. The commands below also install the `ml4fg` package from `src/` in editable mode. Run every later command from the repository root with the environment active.

```
conda env create -f environment.yml
conda activate ml4fg
```

## Get the data

`data_manifest.tsv` lists each raw file with its download URL, size, and SHA-256. Git does not track `data/`.

```
make data
```

`make data` downloads each missing raw file (about 1.3 GB in total) and checks its size and SHA-256. It then runs the PBMC pipeline: QC and doublets, CellTypist labels, the TF list, sequences, folds and metacells, and data v2. It writes `data/processed/pbmc/` and `data/processed/pbmc_v2/`, with summaries in `results/phase1/` and `results/phase1_v2/`.

The processed data are also in [a Google Drive folder](https://drive.google.com/drive/folders/1Rttd1HyFxJpk7Yzcxn0Tu1tomMyo2sTC), which needs a Columbia sign-in. Unzip each archive from the repository root, as its `README.txt` says.

## Reproduce the report figures

```
make report-figures
```

`make report-figures` reads the tracked run reports in `results/phase7/pbmc-v2/pbmc/` and the score tables of the snapshot `results/final/experiments/pbmc-v2/snapshots/final-2026-12-15/`. It writes five figures (`overview`, `data`, `pilot`, `heldout`, and `curves`), each as PDF and PNG, and `numbers.json` to `figures/report/`. `numbers.json` holds every plotted value except the UMAP coordinates. The `data` figure also needs the processed data that `make data` writes. Without that data, the target rebuilds the other four figures and ends with an error that names `make data`.

## Train and evaluate the final models

`scripts/local_pilot.py` trains every run in the frozen protocol `results/final/protocol-v2.json`, one at a time, on the Mac GPU (MPS). It skips a run whose report exists, and this repository tracks the reports of all 15 runs. `--dry-run` prints the plan and trains nothing.

`scripts/final_evaluate.py` never trains. It freezes a selection of the trained runs into a new snapshot `<id>`, scores one metacell size and fold on the test metacells, and writes the held-out lineage table.

```
python -I scripts/local_pilot.py --dry-run
python -I scripts/local_pilot.py
python -I scripts/final_evaluate.py --protocol results/final/protocol-v2.json --runs results/phase7/pbmc-v2/run_manifest.json --freeze-selection --snapshot <id>
python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-v2/snapshots/<id>/model_selection.json --size 30 --fold 1
python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-v2/snapshots/<id>/model_selection.json --summary
```

Each run writes its report under `results/phase7/pbmc-v2/pbmc/`, and the runner logs to `results/phase7/pbmc-v2/local-pilot/`. Each evaluation writes `evaluation.json` and `scores.tsv` under `results/final/experiments/pbmc-v2/snapshots/<id>/`, and `--summary` writes `SUMMARY.md` there. Git does not track checkpoints or predictions, so scoring needs runs that you trained. The report figures read the snapshot `final-2026-12-15`.

## Run the tests

```
make test
```

`make test` runs `python -m pytest -q tests/`. To skip the tests marked `slow`, run `python -m pytest -m 'not slow' tests/`. Fifteen tests are known to fail. Ten tests in `tests/test_interpret_motifs.py` need the optional MOODS motif scanner, which `env/interpretability-requirements.txt` pins. Five tests in `tests/test_interpret_dispatch.py` write a price record dated 2026-11-30, and the dispatcher looks for a record named for the current date.

## Where things are

| Path | Contents |
|---|---|
| `src/ml4fg/` | The package: models, training, folds, metrics, baselines, evaluation, and interpretation. |
| `scripts/` | Command-line entry points for the data pipeline, training, evaluation, and figures. |
| `tests/` | The pytest suite. |
| `results/` | Tracked run reports, score tables, protocols, and summaries. |
| `figures/` | Generated figures. `figures/report/` holds the final report's figures and `numbers.json`. |
| `docs/` | The plan, the scope, the budget, and the records below. |

[The runbook](docs/RUNBOOK.md) holds the operating detail for every phase: other environments, the earlier evaluations, cloud runs, how to stop and resume the local runner, and the TF interpretation analysis. [The decisions log](docs/DECISIONS.md) records each dated design decision, and [the deviations log](docs/DEVIATIONS.md) records each difference from the reference implementations.
