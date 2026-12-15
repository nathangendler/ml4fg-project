PY = python -I
INTERPRET_SPEC ?= results/interpretability/pbmc-controlled-2026-11-30/analysis_spec.json

.PHONY: data figures test baselines small-run interpret-figures report-figures

data:
	$(PY) scripts/fetch_data.py
	$(PY) scripts/pbmc_qc.py
	$(PY) scripts/pbmc_labels.py
	$(PY) scripts/pbmc_tfs.py
	$(PY) scripts/pbmc_sequences.py
	$(PY) scripts/pbmc_folds.py
	$(PY) scripts/pbmc_data_v2.py

figures:
	$(PY) scripts/make_figures.py

interpret-figures:
	$(PY) scripts/interpretability.py report --spec "$(INTERPRET_SPEC)" --from-tables

report-figures:
	$(PY) scripts/report_figures.py

test:
	python -m pytest -q tests/

baselines:
	$(PY) scripts/run_baselines.py

small-run:
	$(PY) scripts/phase3_small_run.py
