import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase4"


def test_midcourse_table_reproduces_from_committed_results(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "midcourse_table.py"), "--out", str(tmp_path)], check=True)
    for name in ("midcourse_table.tsv", "midcourse_table.md"):
        assert (tmp_path / name).read_text() == (OUT / name).read_text(), name


def test_midcourse_table_holds_validation_cells_and_the_recorded_baselines():
    rows = [line.split("\t") for line in (OUT / "midcourse_table.tsv").read_text().splitlines()[1:]]
    assert {r[1] for r in rows if r[0] == "scores"} == {"val_metacells_x_chr16", "val_metacells_x_train_chroms"}
    value = {(r[1], r[2], r[4]): r[5] for r in rows}
    assert float(value["val_metacells_x_chr16", "region_mean", "bce"]) == 0.23552887131072026
    assert value["val_metacells_x_chr16", "region_mean", "pearson_mean"] == "0.0"
    for p in sorted((OUT / "fold1").glob("fold1_*.json")):
        r = json.loads(p.read_text())
        assert "no test cells or test chromosomes" in r["scope"]
        model = p.stem.removeprefix("fold1_")
        assert value["", model, "stopped_by"] == r["stopped_by"]
        assert int(value["", model, "evaluations"]) == len(r["history"])
        assert float(value["", model, "chr16_bce_eval1"]) == r["history"][0]["val_bce"]
