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
