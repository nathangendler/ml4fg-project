# ml4fg-project

Predict whether a DNA region is open in a cell group from its 1,344 bp sequence and the group's TF expression, using cross-attention from DNA tokens to TF tokens. Compared against XChrom (late fusion), an adaLN early-fusion control, an RNA nearest-neighbour lookup and mean baselines, on PBMC 10k multiome and bone marrow (GSE194122). The full plan is `docs/PLAN.md`; settled decisions are in `docs/DECISIONS.md`.

## Environment

Apple-silicon Mac (arm64), conda:

```
conda env create -f environment.yml
conda activate ml4fg
```

This installs the `ml4fg` package from `src/` in editable mode.

For an exact reproduction of the Mac build, create the env from the lock file instead, then install the package from the repo root:

```
conda create -n ml4fg --file env/ml4fg-osx-arm64.lock.txt
conda activate ml4fg
pip install -e .
```

The Linux GPU VM uses `env/ml4fg-linux-cuda.yml` instead.

The XChrom parity check (step 2.4) also needs the original TensorFlow code's env, `conda env create -f env/xchrom-tf.yml` (named `xchrom-tf`); `python -I scripts/xchrom_parity.py` runs it through `conda run`.

## Final PBMC evaluation

The completed fold-1 / seed-0 snapshot, numerical results, coverage limits and cost are in [the final test summary](results/final/SUMMARY.md). It evaluates all three recovered models; the remaining folds, seeds and uncertainty analysis are still pending.

The report figure is available as [PNG](figures/final/pbmc_fold1_test.png) and [SVG](figures/final/pbmc_fold1_test.svg). Regenerate it directly from the frozen JSON with `.venv/bin/python scripts/plot_final_evaluation.py`.

`scripts/final_evaluate.py` evaluates frozen validation-selected checkpoints on test metacells and training chromosomes or chr8/chr9. It never trains. The original validation scripts and midpoint results remain unchanged. `results/final/protocol.json` declares the selected runs and the full 27-run reference; a reduced snapshot is descriptive only.

Use Python >=3.12 with the scientific dependencies and `pip install --no-deps -e .`. The verified CPU scoring environment is pinned in `env/final-eval-cpu-requirements.txt`; `results/final/local_runtime.json` records the runtime. Restore the original processed PBMC artifacts and full training checkpoints first. `results/phase7/pbmc-final/run_manifest.json` records their expected SHA-256 hashes, ordered-data identity, source locations and matching historical reports. Preflight reports missing files or mismatches with exit code 2 and never computes test scores.

```bash
.venv/bin/python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --preflight
.venv/bin/python -I scripts/final_evaluate.py --protocol results/final/protocol.json --runs results/phase7/pbmc-final/run_manifest.json --freeze-selection --snapshot evaluation-2026-11-29
.venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json --fold 1 --device cpu
```

Selection copies checkpoints into the snapshot before rotation can remove them, binds the exact source and data hashes, and loads `best_state` strictly. Conflicting frozen outputs fail rather than overwrite. `--allow-incomplete` explicitly permits missing selected runs but cannot permit corrupt inputs or an empty selection. Additional planned runs need a new snapshot ID.

Each fold saves ignored float32 logits in `preds/`, tracked metadata with identity/hash checks, `evaluation.json`, and long-form `scores.tsv`. Use the same evaluation command with `--from-predictions` to regenerate scores without checkpoints or GPU inference. Inputs still require their recorded hashes. Results include combined, seen-type and held-out strata, training-defined variable regions, cross-fitted lineage contrasts and member-cell ceilings. RNA-neighbour k is chosen on validation only; mean baselines on unseen chromosomes are labelled oracles. The separate replication plan owns confidence intervals and any model-superiority claim.

To regenerate the completed snapshot locally (no Modal spending), keep the ignored data and prediction files and use the source commit containing its frozen fingerprints:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I scripts/final_evaluate.py --selection results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json --fold 1 --from-predictions
```

`scripts/final_modal_infer.py` is the optional bounded GPU adapter: one frozen run per invocation, historical validation replay before test access, a 900-second T4 timeout, and no automatic retry. It requires a temporary `ml4fg-final-evaluation` volume containing the manifest's required data, frozen checkpoint, protocol and selection paths, then writes predictions back to that volume for download. Check the cumulative `results/phase7/modal_usage.json` budget before dispatching. The completed snapshot's temporary volume has been deleted after all outputs were verified locally.

The focused regression suite is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_final_eval.py tests/test_final_artifacts.py tests/test_final_inference.py tests/test_final_modal_infer.py tests/test_baselines.py tests/test_metrics.py tests/test_midcourse_table.py
```

## Tests

```
make test
```

The synthetic overfit test is marked `slow` (about 6 minutes on MPS for both models); `python -m pytest -m 'not slow' tests/` skips it. Tests write their measured results to `results/trackM/` only when `ML4FG_WRITE_RESULTS=1` is set; without it they leave tracked files alone.

## Data

Raw and processed data live under `data/` and are not tracked. `data_manifest.tsv` lists each raw file with its download URL, size and SHA-256; download each to the path in its `file` column. `python -I scripts/fetch_data.py` downloads any missing file, checks size and SHA-256, decompresses `hg38.fa.gz` to `data/raw/hg38.fa` and unzips the XChrom archive to `data/raw/xchrom/2_cross_samples/`. `bench/data_facts.py` recomputes the dataset counts in section 3 of the plan from `data/raw/`:

```
python -I bench/data_facts.py data/raw data/facts.json
```

## Phase 1 pipeline (Mac only)

`make data` runs the PBMC pipeline in order (fetch, QC and doublets, CellTypist labels, TF list, sequences, folds and metacells) and writes `data/processed/pbmc/` plus summaries in `results/phase1/`. `make figures` regenerates `figures/phase1/`. Later phases load a fold with `ml4fg.folds.load_fold(k)`.

## XChrom port (steps 2.4 and 2.5)

`python -I scripts/xchrom_parity.py` compares the PyTorch port (`src/ml4fg/xchrom.py`) with the original TensorFlow model on the published `2_cross_samples` weights and writes `results/phase2/xchrom_parity.json` and the test fixture `tests/data/xchrom_tf_logits.npz`. The maximum logit difference is 1.5e-5, under the 1e-4 limit. The second parity check (the port's AUROC on the archive's data within 0.01 of XChrom's reported value) is still open and runs after the midcourse report. `python -I scripts/xchrom_fold1.py` trains XChrom on fold 1 metacells with RNA and TF cell inputs and writes `results/phase2/xchrom_fold1_val.json`. `--kinds tf` trains one input and keeps the saved entries that ran under the same config.
