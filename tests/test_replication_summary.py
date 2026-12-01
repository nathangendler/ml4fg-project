import importlib.util
import json
from pathlib import Path

import pytest

from ml4fg import final_budget as B, final_eval as F

SPEC = importlib.util.spec_from_file_location("replication_summary", Path(__file__).parents[1] / "scripts/replication_summary.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.setattr(S, "ORIGINAL", tmp_path / "original")
    selection_path = tmp_path / "new/model_selection.json"
    runs = []
    for fold in (1, 2, 3):
        for model in S.MODELS:
            report = Path(f"reports/f{fold}-{model}.json")
            write(tmp_path / report, {"model": model, "fold": fold})
            runs.append({"fold": fold, "model": model, "seed": 0,
                         "report_path": str(report), "report_sha256": F.sha256(tmp_path / report),
                         "checkpoint_sha256": f"f{fold}-{model}", "data_identity": {"fold": fold},
                         "config": {"model": model, "seed": 0},
                         "selected": {"val_bce": .25}, "training_loop_hours": .6, "stopped_by": "budget"})
    selection = {"experiment_id": "pbmc-replication", "runs": runs, "selected_complete": True,
                 "reference_complete": False, "descriptive_only": True, "protocol_sha256": "frozen",
                 "data": {"1": {"identity": {"fold": 1}, "files": {"original.h5ad": "original-hash"}}}}
    write(selection_path, selection)
    write(S.ORIGINAL / "model_selection.json", {"runs": [run for run in runs if run["fold"] == 1], "data": selection["data"]})
    for fold in (1, 2, 3):
        root = S.ORIGINAL if fold == 1 else selection_path.parent
        selected = S.ORIGINAL / "model_selection.json" if fold == 1 else selection_path
        write(root / f"pbmc/fold{fold}/evaluation.json", {"fold": fold,
              "selection_sha256": F.sha256(selected), "models": {f"{model}_s0": {} for model in S.MODELS}})
    rows = [{"fold": fold, "model_a": a, "model_b": b, "heldout_lineage": f"lineage-{fold}",
             "included_seeds": [0], "fold_win": None,
             "bootstrap": {"diff": {"estimate": .12, "lo": -.1, "hi": .3}, "n_undefined": 0, "n_boot": 10000, "seed": 0}}
            for fold, a, b in sorted(S.PAIRS)]
    comparisons = {"selection_sha256": F.sha256(selection_path), "protocol_sha256": "frozen", "rows": rows,
                   "selected_complete": True, "descriptive_only": True, "overall_claim": {"a": None, "b": None},
                   "diagnostic": False, "grid": "test_metacells_x_chr8_chr9",
                   "parameters": {"n_boot": 10000, "bootstrap_seed": 0, "assignment_seeds": list(range(20)),
                                  "n_select": 2000, "seed_averaging": "mean sigmoid probabilities",
                                  "interval": "paired 95% percentile", "comparisons_adjusted_for_multiplicity": False}}
    write(selection_path.parent / "uncertainty/primary_comparisons.json", comparisons)
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": .5}, "2026-11-29")
    write(tmp_path / "results/phase7/modal_usage.json", ledger)
    return selection_path


def test_summary_links_original_without_copying_or_rescoring_and_pins_cost_snapshot(snapshot):
    output = S.summarize(snapshot)
    before = output.read_bytes()
    assert "9 of 27" in before.decode()
    assert "[-0.100000, 0.300000]" in before.decode()
    assert "../original/pbmc/fold1/evaluation.json" in before.decode()
    assert not (snapshot.parent / "pbmc/fold1").exists()
    assert "censored, not converged" in before.decode()
    (S.ROOT / "results/phase7/modal_usage.json").write_text("changed later")
    assert S.summarize(snapshot).read_bytes() == before


@pytest.mark.parametrize("change", ["comparison_hash", "missing_pair", "full_study_claim", "old_evaluation_identity",
                                   "endpoint", "replicate_count", "old_checkpoint", "old_data"])
def test_incomplete_or_mismatched_evidence_cannot_become_a_final_summary(snapshot, change):
    path = snapshot.parent / "uncertainty/primary_comparisons.json"
    value = F.read_json(path)
    if change == "comparison_hash":
        value["selection_sha256"] = "different"
    elif change == "missing_pair":
        value["rows"].pop()
    elif change == "full_study_claim":
        value["overall_claim"]["a"] = True
    elif change == "endpoint":
        value["parameters"]["n_select"] = 100
    elif change == "replicate_count":
        value["rows"][0]["bootstrap"]["n_boot"] = 100
    elif change in {"old_checkpoint", "old_data"}:
        path = S.ORIGINAL / "model_selection.json"
        value = F.read_json(path)
        if change == "old_checkpoint":
            value["runs"][0]["checkpoint_sha256"] = "different"
        else:
            value["data"]["1"]["files"] = {"original.h5ad": "different"}
    else:
        path = S.ORIGINAL / "pbmc/fold1/evaluation.json"
        value = F.read_json(path)
        value["selection_sha256"] = "different"
    write(path, value)
    with pytest.raises(ValueError):
        S.summarize(snapshot)
    assert not (snapshot.parent / "SUMMARY.md").exists()
    assert not (snapshot.parent / "cost_at_completion.json").exists()
