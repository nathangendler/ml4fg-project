# ml4fg-project

Predict whether a DNA region is open in a cell group from its 1,344 bp sequence and the group's TF expression, using cross-attention from DNA tokens to TF tokens. Compared against XChrom (late fusion), an adaLN early-fusion control, an RNA nearest-neighbour lookup and mean baselines, on PBMC 10k multiome and bone marrow (GSE194122). The full plan is `docs/PLAN.md`; settled decisions are in `docs/DECISIONS.md`.

## Environment

Apple-silicon Mac (arm64), conda:

```
conda env create -f environment.yml
conda activate ml4fg
```

This installs the `ml4fg` package from `src/` in editable mode.

## Tests

```
pytest tests/
```

## Data

Raw and processed data live under `data/` and are not tracked. `bench/data_facts.py` recomputes the dataset counts in section 3 of the plan:

```
python -I bench/data_facts.py data/raw out.json
```

It reads `pbmc.h5`, `lambert_db.csv` and `jaspar_human_p1.json` from `data/raw/`.
