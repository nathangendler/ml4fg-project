"""Publication gates and deterministic rendering, using small JSON fixtures."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "plot_replication_evaluation", Path(__file__).resolve().parents[1] / "scripts/plot_replication_evaluation.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    return P.sha256(path)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    directory = tmp_path / "results/final/experiments/pbmc-replication/snapshots" / P.SNAPSHOT
    selection_path = directory / "model_selection.json"
    lineages = {1: "B cells", 2: "Monocytes", 3: "Fixture lineage"}
    data = {str(fold): {"identity": {"fold": fold, "heldout_lineage": lineage}, "files": {"fixture.h5": "a"*64}}
            for fold, lineage in lineages.items()}
    runs = [{"fold": fold, "model": model, "seed": 0, "checkpoint_sha256": f"{fold}"*64,
             "report_sha256": "c"*64, "data_identity": data[str(fold)]["identity"], "config": {"seed": 0},
             "selected": {"val_bce": .2}, "training_loop_hours": float(fold),
             "stopped_by": "patience" if fold == 1 else "budget"}
            for fold in (1, 2, 3) for model in P.MODELS]
    old_dir = tmp_path / "results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29"
    old_path = old_dir / "model_selection.json"
    old = {"runs": copy.deepcopy(runs[:3]), "data": {"1": data["1"]}, "protocol_sha256": "b"*64}
    old_hash = write(old_path, old)
    protocol = {"status": "frozen", "previous_snapshot_sha256": old_hash}
    selection = {"schema_version": 1, "experiment_id": "pbmc-replication", "snapshot": P.SNAPSHOT,
                 "runs": runs, "data": data, "protocol": protocol, "protocol_sha256": "d"*64,
                 "protocol_content_sha256": hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                 "source_sha256": {"src/ml4fg/model.py": "e"*64}, "selected_complete": True,
                 "reference_complete": False, "descriptive_only": True, "full_study_claim": None}
    selection_hash = write(selection_path, selection)

    def evaluation(fold):
        models = {}
        for model in P.MODELS:
            strata = {name: {"status": "available", "n_units": n,
                             "metrics": {"all": {"pearson_mean": value}}}
                      for name, n, value in (("seen", 30, .3), ("heldout", 20, -.1))}
            models[f"{model}_s0"] = {"grids": {P.GRID: {"strata": strata}}}
        return {"schema_version": 1, "fold": fold, "heldout_lineage": lineages[fold], "models": models,
                "selection_sha256": old_hash if fold == 1 else selection_hash,
                "protocol_sha256": old["protocol_sha256"] if fold == 1 else selection["protocol_sha256"],
                "selected_complete": True, "descriptive_only": True}

    old_eval = old_dir / "pbmc/fold1/evaluation.json"
    old_eval_hash = write(old_eval, evaluation(1))
    ref_path = directory / "pbmc/fold1/evaluation-reference.json"
    write(ref_path, {"source_selection_path": str(old_path.relative_to(tmp_path)), "source_selection_sha256": old_hash,
                     "evaluation_path": str(old_eval.relative_to(tmp_path)), "evaluation_sha256": old_eval_hash})
    artifacts = {"fold1_evaluation_reference": {"path": str(ref_path.relative_to(tmp_path)), "sha256": P.sha256(ref_path)}}
    for fold in (2, 3):
        target = directory / f"pbmc/fold{fold}/evaluation.json"
        artifacts[f"fold{fold}_evaluation"] = {"path": str(target.relative_to(tmp_path)), "sha256": write(target, evaluation(fold))}
    rows = [{"fold": fold, "model_a": a, "model_b": b, "heldout_lineage": lineages[fold],
             "included_seeds": [0], "fold_win": None, "descriptive_only": True, "status": "available",
             "bootstrap": {"n_boot": 10000, "seed": 0, "n_undefined": 0,
                           "diff": {"estimate": .15, "lo": -.1, "hi": .3}}}
            for fold, a, b in sorted(P.PAIRS)]
    comparisons = {"schema_version": 1, "experiment_id": selection["experiment_id"], "snapshot": P.SNAPSHOT,
                   "selection_sha256": selection_hash, "protocol_sha256": selection["protocol_sha256"],
                   "frozen_source_sha256": selection["source_sha256"], "selected_complete": True,
                   "reference_complete": False, "descriptive_only": True, "diagnostic": False,
                   "grid": P.GRID, "parameters": P.PARAMETERS, "missing": [], "rows": rows,
                   "overall_claim": {"main_reg_minus_adaln_reg": None, "main_reg_minus_xchrom_tf": None}}
    comparison_path = directory / "uncertainty/primary_comparisons.json"
    artifacts["comparisons"] = {"path": str(comparison_path.relative_to(tmp_path)), "sha256": write(comparison_path, comparisons)}
    index = {"schema_version": 1, "selection_sha256": selection_hash, "artifacts": artifacts,
             "inference_jobs": [{"run": P.key(run), "status": "complete", "selection_sha256": selection_hash,
                                 "checkpoint_sha256": run["checkpoint_sha256"], "data_identity": run["data_identity"]}
                                for run in runs if run["fold"] != 1],
             "volumes": [{"name": name, "cleanup_status": "deleted"}
                         for name in ("ml4fg-final-evaluation", "ml4fg-pbmc-replication")],
             "saved_predictions_reproduction": {"status": "pass", "inference_performed": False,
                 "hashes_before": {str(comparison_path.relative_to(tmp_path)): P.sha256(comparison_path)},
                 "hashes_after": {str(comparison_path.relative_to(tmp_path)): P.sha256(comparison_path)}}}
    index_path = directory / "finalization-index.json"
    write(index_path, index)
    return {"root": tmp_path, "selection": selection_path, "index": index, "index_path": index_path,
            "comparisons": comparisons, "comparison_path": comparison_path, "lineages": lineages,
            "output": tmp_path / "figures/final" / P.SNAPSHOT}


def update_comparisons(bundle):
    digest = write(bundle["comparison_path"], bundle["comparisons"])
    bundle["index"]["artifacts"]["comparisons"]["sha256"] = digest
    name = str(bundle["comparison_path"].relative_to(bundle["root"]))
    for field in ("hashes_before", "hashes_after"):
        bundle["index"]["saved_predictions_reproduction"][field][name] = digest
    write(bundle["index_path"], bundle["index"])


@pytest.mark.parametrize("invalid", ["missing_index", "unfinished_job", "unfinished_cleanup", "missing_pair", "diagnostic", "changed_hash", "wrong_lineage"])
def test_refuses_incomplete_or_mismatched_results_before_drawing(bundle, monkeypatch, invalid):
    def forbidden(*args):
        pytest.fail("Drawing started before complete artifact validation")
    monkeypatch.setattr(P, "draw", forbidden)
    if invalid == "missing_index":
        bundle["index_path"].unlink()
    elif invalid in {"unfinished_job", "unfinished_cleanup"}:
        if invalid == "unfinished_job":
            bundle["index"]["inference_jobs"][0]["status"] = "running"
        else:
            bundle["index"]["volumes"][0]["cleanup_status"] = "retained"
        write(bundle["index_path"], bundle["index"])
    else:
        if invalid == "missing_pair":
            bundle["comparisons"]["rows"].pop()
        elif invalid == "diagnostic":
            bundle["comparisons"]["diagnostic"] = True
        elif invalid == "wrong_lineage":
            bundle["comparisons"]["rows"][0]["heldout_lineage"] = "Wrong lineage"
        else:
            bundle["comparison_path"].write_text("{}")
        if invalid != "changed_hash":
            update_comparisons(bundle)
    with pytest.raises(ValueError):
        P.render(bundle["selection"])
    assert not bundle["output"].exists()


def test_reused_evaluation_identity_is_checked_even_with_matching_file_hash(bundle):
    path = bundle["root"] / bundle["index"]["artifacts"]["fold2_evaluation"]["path"]
    evaluation = json.loads(path.read_text())
    evaluation["selection_sha256"] = "f"*64
    bundle["index"]["artifacts"]["fold2_evaluation"]["sha256"] = write(path, evaluation)
    write(bundle["index_path"], bundle["index"])
    with pytest.raises(ValueError, match="Evaluation identity"):
        P.render(bundle["selection"])
    assert not bundle["output"].exists()


def test_deterministic_figures_preserve_labels_and_points_outside_percentile_interval(bundle):
    # A percentile interval need not contain the point estimate; drawing must not
    # invent negative error-bar sizes or silently move the point into the range.
    delta = bundle["comparisons"]["rows"][0]["bootstrap"]["diff"]
    delta.update(estimate=-.25, lo=.1, hi=.2)
    bundle["comparisons"]["rows"][1].update(status="undefined")
    bundle["comparisons"]["rows"][1]["bootstrap"]["diff"] = dict.fromkeys(("estimate", "lo", "hi"))
    update_comparisons(bundle)
    loaded = P.load_bundle(bundle["selection"])
    assert loaded["lineages"] == bundle["lineages"]
    assert all(name.endswith(".json") for name in loaded["inputs"])
    destination = P.render(bundle["selection"])
    before = {p.name: p.read_bytes() for p in destination.iterdir()}
    assert set(before) == {"pbmc_three_fold_test.png", "pbmc_three_fold_test.svg", "provenance.json"}
    assert before["pbmc_three_fold_test.png"].startswith(b"\x89PNG")
    assert b"Fixture lineage" in before["pbmc_three_fold_test.svg"]
    assert b"training-seed robustness" in before["pbmc_three_fold_test.svg"]
    P.render(bundle["selection"])
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == before
    provenance = json.loads(before["provenance.json"])
    assert provenance["statistics_recomputed"] is False and provenance["inference_performed"] is False
    assert provenance["training_seeds"] == [0]
    for name, digest in provenance["figure_sha256"].items():
        assert hashlib.sha256(before[name]).hexdigest() == digest
    target = destination / "pbmc_three_fold_test.svg"
    target.write_text("preserved conflicting artifact")
    with pytest.raises(ValueError, match="Refusing to replace"):
        P.render(bundle["selection"])
    assert target.read_text() == "preserved conflicting artifact"
