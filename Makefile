PY = python -I

.PHONY: data figures test baselines small-run

data:
	$(PY) scripts/fetch_data.py
	$(PY) scripts/pbmc_qc.py
	$(PY) scripts/pbmc_labels.py
	$(PY) scripts/pbmc_tfs.py
	$(PY) scripts/pbmc_sequences.py
	$(PY) scripts/pbmc_folds.py

figures:
	$(PY) scripts/make_figures.py

test:
	python -m pytest -q tests/

baselines:
	$(PY) scripts/run_baselines.py

small-run:
	$(PY) scripts/phase3_small_run.py
