import json
import subprocess
import sys

import pytest

from ml4fg import folds as FL
from ml4fg.paths import ROOT


@pytest.mark.slow
@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_timing_smoke_runs_every_model_on_cpu(tmp_path):
    out = tmp_path / "timing.json"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "phase4_timing.py"), "--smoke", "--seconds", "1", "--warmup", "1",
                    "--out", str(out)], check=True, capture_output=True)
    r = json.loads(out.read_text())
    assert r["runtime"]["device"] == "cpu"
    assert r["config"]["pairs_per_pass"] == 84_473 * 260
    assert list(r["models"]) == ["main", "adaln", "xchrom", "xchrom_tf"]
    for name in ("main", "adaln"):
        m = r["models"][name]
        assert m["timed_steps"] >= 1 and m["timed_pairs"] == m["timed_steps"] * 1024
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert m["peak_step"]["max_expressed_tfs"] == 367 and m["peak_step"]["keys_padded"] == 368
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0
    for name in ("xchrom", "xchrom_tf"):
        m = r["models"][name]
        assert m["timed_regions"] == 32 and m["timed_pairs"] == 32 * 260 and not m["full_epoch"]
        assert m["pairs_per_s"] == pytest.approx(m["timed_pairs"] / m["timed_seconds"])
        assert len(m["eval_seconds"]) == 2 and min(m["eval_seconds"]) > 0
