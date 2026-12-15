"""The report figures' numbers, read from tiny fixtures in the layout of the v2 reports, snapshot and metacells."""
import csv
import importlib.util
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from matplotlib.colors import to_hex

from conftest import build_fold

SPEC = importlib.util.spec_from_file_location(
    "report_figures", Path(__file__).resolve().parents[1] / "scripts/report_figures.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)

MODELS = ("main_reg", "adaln_reg", "xchrom_tf")
PILOT = {"v2-size30-plain": (0.3, 0.4, 0.2), "v2-size30-deviation": (0.1, 0.2, 0.6), "v2-size10-deviation": (0.2, 0.1, 0.3)}
TRAIN_GRID, TEST_GRID = "test_metacells_x_train_chroms", "test_metacells_x_chr8_chr9"
SEEN = {1: (0.1, 0.11, 0.12), 2: (0.2, 0.21, 0.22), 3: (0.3, 0.31, 0.32)}
CONTRAST = {1: (0.5, 0.51, 0.52), 2: (0.4, 0.42, 0.44), 3: (0.6, 0.61, 0.62)}


def write_report(root, fold, model, variant, pearson):
    """Three checks, the second selected. A transformer report counts steps and `train_seconds` per pass; an
    XChrom report counts epochs and `seconds`. Validation BCE is 0.30, 0.20 and 0.22, plus 0.01 per place of the
    model in MODELS and 0.001 per fold."""
    key, seconds = ("epoch", "seconds") if model == "xchrom_tf" else ("step", "train_seconds")
    shift = MODELS.index(model) / 100 + fold / 1000
    history = [{key: 10 * (i + 1), seconds: 360 if model == "xchrom_tf" else 1800, "eval_seconds": 600,
                "train_bce": 0.9, "val_bce": round(bce + shift, 3), "val_pearson": value}
               for i, (bce, value) in enumerate(zip((0.30, 0.20, 0.22), (0.05, pearson, 0.9)))]
    path = root / f"fold{fold}" / model / variant / "seed0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"history": history, "best": {key: 20}, "validation_baseline_bce": 0.2 + fold / 100}))


@pytest.fixture
def reports(tmp_path):
    for variant, values in PILOT.items():
        for model, pearson in zip(MODELS, values):
            write_report(tmp_path, 1, model, variant, pearson)
    for fold in (2, 3):
        for model in MODELS:
            write_report(tmp_path, fold, model, "v2-size30-plain", 0.5)
    return tmp_path


def test_pilot_numbers_read_the_selected_check_of_each_fold_1_run(reports):
    numbers = R.pilot_numbers(reports)
    assert numbers["chosen"] == "30 cells, plain"
    assert numbers["validation_pearson"] == {
        "30 cells, plain": {"Cross-attention": 0.3, "adaLN": 0.4, "XChrom + TF input": 0.2, "mean": pytest.approx(0.3)},
        "30 cells, deviation": {"Cross-attention": 0.1, "adaLN": 0.2, "XChrom + TF input": 0.6, "mean": pytest.approx(0.3)},
        "10 cells, deviation": {"Cross-attention": 0.2, "adaLN": 0.1, "XChrom + TF input": 0.3, "mean": pytest.approx(0.2)}}


def test_curve_numbers_hold_cumulative_training_hours_and_the_selected_check(reports):
    numbers = R.curve_numbers(reports)
    assert list(numbers) == ["B cells", "Monocytes", "ILC"]
    assert numbers["B cells"]["region_mean_bce"] == pytest.approx(0.21)
    assert numbers["Monocytes"]["region_mean_bce"] == 0.22
    assert numbers["ILC"]["region_mean_bce"] == 0.23
    assert numbers["Monocytes"]["runs"]["adaLN"] == {
        "hours": [0.5, 1.0, 1.5], "val_bce": [0.312, 0.212, 0.232], "selected_check": 2, "checks": 3}
    assert numbers["B cells"]["runs"]["Cross-attention"]["val_bce"] == [0.301, 0.201, 0.221]
    assert numbers["ILC"]["runs"]["Cross-attention"]["val_bce"] == [0.303, 0.203, 0.223]
    assert numbers["ILC"]["runs"]["XChrom + TF input"]["hours"] == pytest.approx([0.1, 0.2, 0.3])


def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def score_row(model, grid, stratum, family, subset, metric, value):
    return {"model": model, "grid": grid, "stratum": stratum, "family": family, "region_subset": subset,
            "metric": metric, "value": value}


def headline_row(model, grid, pearson, contrast):
    return {"model": model, "grid": grid, "n_heldout_units": 25, "pearson": pearson, "contrast": contrast,
            "pearson_ceiling": 0.25, "contrast_ceiling": 0.98}


@pytest.fixture
def snapshot(tmp_path):
    for fold in (1, 2, 3):
        directory = tmp_path / "pbmc" / "size30" / f"fold{fold}"
        scores = [score_row("main_reg/v2-size30-plain", TEST_GRID, "seen", "metrics", "all", "n_units", 31),
                  score_row("main_reg/v2-size30-plain", TEST_GRID, "seen", "metrics", "all", "n_regions", 7589),
                  score_row("main_reg/v2-size30-plain", TEST_GRID, "seen", "ceilings", "all", "pearson_ceiling_mean", 0.57),
                  score_row("main_reg/v2-size30-plain", TEST_GRID, "heldout", "ceilings", "all", "pearson_ceiling_mean", 0.9),
                  score_row("type_mean", TEST_GRID, "seen", "metrics", "all", "pearson_mean", 0.53),
                  score_row("type_mean", TRAIN_GRID, "seen", "metrics", "all", "pearson_mean", 0.99)]
        headline = []
        for model, seen, contrast in zip(MODELS, SEEN[fold], CONTRAST[fold]):
            scores += [score_row(f"{model}/v2-size30-plain", TEST_GRID, "seen", "metrics", "all", "pearson_mean", seen),
                       score_row(f"{model}/v2-size30-plain", TRAIN_GRID, "seen", "metrics", "all", "pearson_mean", 0.91),
                       score_row(f"{model}/v2-size30-plain", TEST_GRID, "seen", "metrics", "variable", "pearson_mean", 0.92),
                       score_row(f"{model}/v2-size30-plain", TEST_GRID, "heldout", "metrics", "all", "pearson_mean", 0.93),
                       score_row(f"{model}/v2-size30-deviation", TEST_GRID, "seen", "metrics", "all", "pearson_mean", 0.94)]
            headline += [headline_row(f"{model}_s0_v2-size30-plain", TEST_GRID, -seen, contrast),
                         headline_row(f"{model}_s0_v2-size30-plain", TRAIN_GRID, 0.95, 0.96),
                         headline_row(f"{model}_s0_v2-size30-deviation", TEST_GRID, 0.97, 0.98)]
        write_tsv(directory / "scores.tsv", scores)
        write_tsv(directory / "heldout_headline.tsv", headline)
    return tmp_path


def test_heldout_numbers_read_the_chosen_runs_on_the_test_chromosomes(snapshot):
    numbers = R.heldout_numbers(snapshot)
    assert list(numbers) == ["B cells", "Monocytes", "ILC"]
    assert numbers["Monocytes"] == {
        "seen": {"n_metacells": 31, "n_regions": 7589,
                 "pearson": {"Cross-attention": 0.2, "adaLN": 0.21, "XChrom + TF input": 0.22},
                 "cell_type_mean": 0.53, "ceiling": 0.57},
        "contrast": {"values": {"Cross-attention": 0.4, "adaLN": 0.42, "XChrom + TF input": 0.44}, "ceiling": 0.98},
        "heldout": {"n_metacells": 25, "pearson": {"Cross-attention": -0.2, "adaLN": -0.21, "XChrom + TF input": -0.22},
                    "ceiling": 0.25}}
    assert numbers["ILC"]["seen"]["pearson"]["adaLN"] == 0.31
    assert numbers["B cells"]["contrast"]["values"]["adaLN"] == 0.51
    assert numbers["ILC"]["heldout"]["pearson"]["adaLN"] == -0.31


def metacells(units):
    """A fold's metacells from (split, cells, cells open per region) triples."""
    profiles = [(np.arange(n)[:, None] < np.array(counts)[None]).astype(int) for _, n, counts in units]
    rows = [{"split": split, "cell_type": "T cells", "heldout": False} for split, _, _ in units]
    return build_fold(rows, profiles, ["chr1"] * len(units[0][2]))[0]["metacells"]


SIZE30 = [("train", 10, [0, 1, 2, 10, 5]), ("train", 4, [0, 0, 1, 4, 2]), ("val", 3, [3] * 5), ("test", 2, [2] * 5)]
SIZE10 = [("train", 2, [0, 0, 1, 2, 0]), ("train", 1, [0, 1, 1, 1, 0]), ("val", 1, [1] * 5)]
BINS = ["(0, 0.1]", "(0.1, 0.2]", "(0.2, 0.3]", "(0.3, 0.4]", "(0.4, 0.5]", "(0.5, 0.6]", "(0.6, 0.7]", "(0.7, 0.8]",
        "(0.8, 0.9]", "(0.9, 1]"]
SHARES30 = dict(zip(["0"] + BINS, [0.3, 0.1, 0.1, 0.1, 0, 0.2, 0, 0, 0, 0, 0.2]))
SHARES10 = dict(zip(["0"] + BINS, [0.5, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0.4]))


def test_openness_numbers_count_training_metacells_with_exact_zero_apart_from_the_bins():
    numbers = R.openness_numbers(metacells(SIZE30))
    assert (numbers["training_metacells"], numbers["training_cells"], numbers["regions"]) == (2, 14, 5)
    assert numbers["share_never_open"] == pytest.approx(0.3)
    assert list(numbers["share_in_bin"]) == ["0"] + BINS
    assert numbers["share_in_bin"] == pytest.approx(SHARES30)
    region = numbers["region_open_fraction"]
    assert (region["min"], region["median"], region["max"]) == (0, pytest.approx(3 / 14), 1)
    assert region["bin_edges"] == pytest.approx(np.linspace(0, 1, 50).tolist())
    assert {i: n for i, n in enumerate(region["regions_in_bin"]) if n} == {0: 1, 3: 1, 10: 1, 24: 1, 48: 1}


@pytest.fixture
def data_on_disk(tmp_path, monkeypatch):
    """Processed cells and v2 metacells in the layout `data_numbers` reads. Fold 2 holds other values."""
    monkeypatch.setattr(R, "PROCESSED", tmp_path)
    monkeypatch.setattr(R, "fold_root", lambda version, size, fold: tmp_path / version / f"size{size}" / f"fold{fold}")
    cells = ["T cells"] * 3 + ["B cells"] * 2 + ["ILC"]
    ad.AnnData(obs={"coarse_type": cells}, obsm={"X_umap": np.arange(12.0).reshape(6, 2)}).write_h5ad(tmp_path / "rna.h5ad")
    for size, fold, units in [(30, 1, SIZE30), (10, 1, SIZE10), (30, 2, SIZE10), (10, 2, SIZE30)]:
        path = R.fold_root("v2", size, fold) / "metacells.h5ad"
        path.parent.mkdir(parents=True)
        metacells(units).write_h5ad(path)


def test_data_numbers_read_the_cells_and_fold_1_at_both_sizes(data_on_disk):
    numbers = R.data_numbers()
    assert numbers["heldout_lineage"] == "B cells"
    assert list(numbers["cells"].items()) == [("T cells", 3), ("B cells", 2), ("ILC", 1)]
    assert (numbers["regions"], numbers["training_cells"]) == (5, 14)
    assert numbers["region_open_fraction"]["median"] == pytest.approx(3 / 14)
    assert numbers["metacell_openness"] == {
        "30 cells": {"training_metacells": 2, "share_never_open": pytest.approx(0.3), "share_in_bin": pytest.approx(SHARES30)},
        "10 cells": {"training_metacells": 2, "share_never_open": pytest.approx(0.5), "share_in_bin": pytest.approx(SHARES10)}}


def test_main_without_the_data_rebuilds_the_other_figures_and_names_make_data(reports, snapshot, tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "numbers.json").write_text(json.dumps({"pilot": "stale", "data": {"regions": 5}}))
    for name, value in [("ROOT", tmp_path), ("REPORTS", reports), ("SNAPSHOT", snapshot), ("OUT", out),
                        ("PROCESSED", tmp_path / "absent")]:
        monkeypatch.setattr(R, name, value)
    monkeypatch.setattr(R, "fold_root", lambda version, size, fold: tmp_path / "absent" / f"size{size}")
    with pytest.raises(SystemExit, match="absent/rna.h5ad, absent/size30/metacells.h5ad, absent/size10/metacells.h5ad not found. Run `make data`"):
        R.main()
    numbers = json.loads((out / "numbers.json").read_text())
    assert list(numbers) == ["pilot", "heldout", "curves", "data"]
    assert numbers["pilot"]["chosen"] == "30 cells, plain"
    assert numbers["data"] == {"regions": 5}
    assert sorted(p.name for p in out.glob("*.pdf")) == ["curves.pdf", "heldout.pdf", "overview.pdf", "pilot.pdf"]


def test_grouped_bars_draw_each_model_in_its_colour_and_place():
    fig, ax = R.plt.subplots()
    R.grouped_bars(ax, ["one", "two"], {"one": {"Cross-attention": 0.1, "adaLN": 0.2, "XChrom + TF input": 0.3},
                                        "two": {"Cross-attention": 0.4, "adaLN": 0.5, "XChrom + TF input": 0.6}})
    bars = sorted(ax.patches, key=lambda bar: bar.get_x())
    assert [bar.get_height() for bar in bars] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert [to_hex(bar.get_facecolor()) for bar in bars] == ["#2a78d6", "#eb6834", "#1baf7a"] * 2
    assert [bar.get_x() + bar.get_width() / 2 for bar in bars] == pytest.approx([-0.26, 0, 0.26, 0.74, 1, 1.26])
    assert [label.get_text() for label in ax.get_xticklabels()] == ["one", "two"]
    R.plt.close(fig)
