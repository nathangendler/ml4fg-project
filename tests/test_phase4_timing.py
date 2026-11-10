import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ml4fg import folds as FL

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
PASS_PAIRS = 84_473 * 260


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], check=True, capture_output=True, env=ENV)


@pytest.mark.slow
@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_timing_smoke_runs_every_model_on_cpu(tmp_path):
    out = tmp_path / "timing.json"
    run_script("phase4_timing.py", "--smoke", "--seconds", 1, "--warmup", 1, "--out", out)
    r = json.loads(out.read_text())
    assert r["runtime"]["device"] == "cpu"
    assert r["runtime"]["git_head"] is None or len(r["runtime"]["git_head"]) == 40
    assert r["config"]["pairs_per_pass"] == PASS_PAIRS
    assert list(r["models"]) == ["main", "adaln", "xchrom", "xchrom_tf"]
    for name in ("main", "adaln"):
        m = r["models"][name]
        assert m["timed_steps"] >= 1 and m["timed_pairs"] == m["timed_steps"] * 1024
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert m["peak_step"]["max_expressed_tfs"] == 367 and m["peak_step"]["keys_padded"] == 368
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0
    assert r["models"]["main"]["peak_step"]["keys_in_measured_step"] == 368
    assert r["models"]["adaln"]["peak_step"]["keys_in_measured_step"] is None
    for name in ("xchrom", "xchrom_tf"):
        m = r["models"][name]
        assert m["timed_regions"] == 32 and m["timed_pairs"] == 32 * 260 and not m["full_epoch"]
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0


def test_budget_from_a_made_up_timing(tmp_path):
    """Fold 1 passes of 1 h (main, plus a 0.1 h evaluation), 0.5 h (adaLN) and 0.1 h (each XChrom); expected values
    are computed by hand from the assumptions in the script's docstring and ASSUMPTIONS."""
    def model(hours, evals, peak_key, peak_gb):
        return {"pairs_per_s": PASS_PAIRS / (hours * 3600), "eval_seconds": evals, peak_key: {"max_memory_allocated_gb": peak_gb}}

    timing = {"smoke": False, "runtime": {"device": "cuda"}, "models": {
        "main": model(1.0, [999, 360], "peak_step", 13.9), "adaln": model(0.5, [5, 0], "peak_step", 1.0),
        "xchrom": model(0.1, [5, 0], "peak_epoch", 1.0), "xchrom_tf": model(0.1, [5, 0], "peak_epoch", 1.0)}}
    (tmp_path / "timing.json").write_text(json.dumps(timing))
    run_script("phase4_budget.py", "--timing", tmp_path / "timing.json", "--out", tmp_path / "budget.json")
    b = json.loads((tmp_path / "budget.json").read_text())
    approx = lambda x: pytest.approx(x, rel=1e-6)
    assert {k: v["t4_hours"] for k, v in b["per_pass"].items()} == approx({"main": 1.1, "adaln": 0.5, "xchrom": 0.1, "xchrom_tf": 0.1})
    assert b["tripwire_main"]["usd"] == approx(1.0239735)
    assert b["run_to_convergence"]["main"]["usd"] == approx([5.1198675, 10.239735])
    assert b["midcourse_4_3"]["t4_hours"] == approx([27.0, 68.0])
    assert b["phase7_pbmc"]["t4_hours"] == approx([232.40769230769232, 541.9230769230769])
    assert b["phase7_bone_marrow_at_cap"]["t4_hours"] == approx(66.93080811438156)
    assert b["project"]["usd"] == approx([114.1241969884674, 222.88736825769814])
    assert b["stop_conditions"] == {"project_over_80": True, "main_run_over_10": True, "midcourse_over_10": True,
                                    "peak_memory_14gb_or_more": False}
