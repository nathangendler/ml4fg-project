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
TOP64_MIN = 316


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], check=True, capture_output=True, env=ENV)


@pytest.mark.slow
@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_timing_smoke_runs_every_model_on_cpu(tmp_path):
    out = tmp_path / "timing.json"
    run_script("phase4_timing.py", "--smoke", "--seconds", 1, "--warmup", 1, "--out", out)
    r = json.loads(out.read_text())
    assert r["runtime"]["device"] == "cpu"
    if (ROOT / ".git").exists():
        assert r["runtime"]["code"]["source"] == "git" and len(r["runtime"]["code"]["git_head"]) == 40
    assert r["config"]["pairs_per_pass"] == PASS_PAIRS
    assert list(r["models"]) == ["main", "adaln", "xchrom", "xchrom_tf"]
    for name in ("main", "adaln"):
        m = r["models"][name]
        assert m["timed_steps"] >= 1 and m["timed_pairs"] == m["timed_steps"] * 1024
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert m["peak_step"]["max_expressed_tfs"] == 367 and m["peak_step"]["keys_padded"] == 368
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0
        assert m["peak_step"]["measured_step_expressed_tfs"] == {"max": 367, "min": TOP64_MIN}
    for name in ("xchrom", "xchrom_tf"):
        m = r["models"][name]
        assert m["timed_regions"] == 32 and m["timed_pairs"] == 32 * 260 and not m["full_epoch"]
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0


def test_budget_from_a_made_up_timing(tmp_path):
    """Fold 1 passes of 0.5 h (main, plus a 0.1 h evaluation), 0.25 h (adaLN) and 0.05 h (each XChrom); expected
    values are computed by hand from the assumptions in the script's docstring and ASSUMPTIONS. The low scenario
    totals under $80 and the high one over it."""
    def model(hours, evals, peak_key, peak_gb):
        return {"pairs_per_s": PASS_PAIRS / (hours * 3600), "eval_seconds": evals, peak_key: {"max_memory_allocated_gb": peak_gb}}

    timing = {"smoke": False, "runtime": {"device": "cuda"}, "models": {
        "main": model(0.5, [999, 360], "peak_step", 13.9), "adaln": model(0.25, [5, 0], "peak_step", 1.0),
        "xchrom": model(0.05, [5, 0], "peak_epoch", 1.0), "xchrom_tf": model(0.05, [5, 0], "peak_epoch", 1.0)}}
    (tmp_path / "timing.json").write_text(json.dumps(timing))
    run_script("phase4_budget.py", "--timing", tmp_path / "timing.json", "--out", tmp_path / "budget.json")
    b = json.loads((tmp_path / "budget.json").read_text())
    approx = lambda x: pytest.approx(x, rel=1e-6)
    assert {k: v["t4_hours"] for k, v in b["per_pass"].items()} == approx({"main": 0.6, "adaln": 0.25, "xchrom": 0.05, "xchrom_tf": 0.05})
    assert b["tripwire_main"]["usd"] == approx(0.558531)
    assert b["run_to_convergence"]["main"]["usd"] == approx([2.792655, 5.58531])
    assert b["midcourse_4_3"]["t4_hours"] == approx([14.25, 35.5])
    assert b["phase7_pbmc"]["t4_hours"] == approx([123.70384615384614, 285.96153846153845])
    assert b["phase7_bone_marrow_at_cap"]["t4_hours"] == approx(33.46540405719078)
    assert b["project"]["usd"] == approx([66.0535282442337, 122.99504762884908])
    assert b["stop_conditions"] == {"project_over_80": True, "main_run_over_10": False, "midcourse_over_10": True,
                                    "peak_memory_14gb_or_more": False}
