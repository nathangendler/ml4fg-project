import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase4"
MODELS = ["main", "adaln", "xchrom", "xchrom_tf", "main_reg", "xchrom_s1", "adaln_reg"]
CELLS = {"val_metacells_x_chr16": "chr16", "val_metacells_x_train_chroms": "train_chroms"}
METRICS = ["bce", "pooled_auroc", "pooled_auprc", "pearson_mean", "pearson_median", "auroc_mean", "auroc_median",
           "auprc_mean", "auprc_median", "n_regions", "n_constant"]


def table():
    rows = [line.split("\t") for line in (OUT / "midcourse_table.tsv").read_text().splitlines()[1:]]
    return rows, {(r[1], r[2], r[4]): r[5] for r in rows}


def test_midcourse_table_reproduces_from_committed_results(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "midcourse_table.py"), "--out", str(tmp_path)], check=True)
    for name in ("midcourse_table.tsv", "midcourse_table.md"):
        assert (tmp_path / name).read_text() == (OUT / name).read_text(), name


def test_midcourse_table_holds_validation_cells_and_the_recorded_baselines():
    rows, value = table()
    assert {r[1] for r in rows if r[0] == "scores"} == set(CELLS)
    assert float(value["val_metacells_x_chr16", "region_mean", "bce"]) == 0.23552887131072026
    assert value["val_metacells_x_chr16", "region_mean", "pearson_mean"] == "0.0"
    assert value["val_metacells_x_train_chroms", "region_mean", "n_constant"] == "71"


def test_midcourse_table_has_every_model_with_its_report_scores_and_training_record():
    rows, value = table()
    assert sorted(p.stem for p in (OUT / "fold1").glob("fold1_*.json")) == sorted(f"fold1_{m}" for m in MODELS)
    assert [r[2] for r in rows if r[0] == "training" and r[4] == "stopped_by"] == MODELS
    for m in MODELS:
        r = json.loads((OUT / "fold1" / f"fold1_{m}.json").read_text())
        h = r["history"]
        assert "no test cells or test chromosomes" in r["scope"]
        assert value["", m, "stopped_by"] == r["stopped_by"]
        assert int(value["", m, "evaluations"]) == len(h)
        assert int(value["", m, "best_evaluation"]) == min(range(len(h)), key=lambda i: h[i]["val_bce"]) + 1
        assert [float(value["", m, f"chr16_bce_eval{i}"]) for i in (1, 2, 3)] == [x["val_bce"] for x in h[:3]]
        for cell, key in CELLS.items():
            for metric in METRICS:
                assert float(value[cell, m, metric]) == r["scores"][key]["model"][metric], (m, cell, metric)
