"""The report figures' numbers, read from a tiny fixture in the layout of the v2 reports and snapshot."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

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
    XChrom report counts epochs and `seconds`."""
    key, seconds = ("epoch", "seconds") if model == "xchrom_tf" else ("step", "train_seconds")
    history = [{key: 10 * (i + 1), seconds: 360 if model == "xchrom_tf" else 1800, "eval_seconds": 600,
                "val_bce": bce, "val_pearson": value}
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
    assert numbers["Monocytes"]["region_mean_bce"] == 0.22
    assert numbers["Monocytes"]["runs"]["adaLN"] == {
        "hours": [0.5, 1.0, 1.5], "val_bce": [0.30, 0.20, 0.22], "selected_check": 2, "checks": 3}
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


def test_heldout_numbers_read_the_chosen_runs_on_the_test_chromosomes(tmp_path):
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
    numbers = R.heldout_numbers(tmp_path)
    assert list(numbers) == ["B cells", "Monocytes", "ILC"]
    assert numbers["Monocytes"] == {
        "seen": {"n_metacells": 31, "n_regions": 7589,
                 "pearson": {"Cross-attention": 0.2, "adaLN": 0.21, "XChrom + TF input": 0.22},
                 "cell_type_mean": 0.53, "ceiling": 0.57},
        "contrast": {"values": {"Cross-attention": 0.4, "adaLN": 0.42, "XChrom + TF input": 0.44}, "ceiling": 0.98},
        "heldout": {"n_metacells": 25, "pearson": {"Cross-attention": -0.2, "adaLN": -0.21, "XChrom + TF input": -0.22},
                    "ceiling": 0.25}}
    assert numbers["ILC"]["seen"]["pearson"]["adaLN"] == 0.31
