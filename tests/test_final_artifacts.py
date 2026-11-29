import copy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from conftest import build_fold
from ml4fg import final_eval as F


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    import ml4fg.folds as folds
    import ml4fg.seqs as seqs

    processed = tmp_path / "data/processed/pbmc"
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "PROCESSED", processed)
    monkeypatch.setattr(folds, "PROCESSED", processed)
    monkeypatch.setattr(seqs, "PROCESSED", processed)
    rows = [{"split": split, "cell_type": kind, "heldout": kind == "B"} for split, kind in
            [("train", "A"), ("train", "A"), ("train", "C"), ("val", "A"), ("val", "C"),
             ("test", "A"), ("test", "A"), ("test", "B"), ("test", "B")]]
    rng = np.random.default_rng(19)
    profiles = [rng.integers(0, 2, (6, 20)) for _ in rows]
    fold, atac = build_fold(rows, profiles, ["chr1"] * 8 + ["chr16"] * 2 + ["chr8"] * 5 + ["chr9"] * 5)
    fold["info"] = {"fold": 1, "heldout_lineage": "B cells"}
    mc = fold["metacells"]
    mc.var_names = fold["regions"].peak.to_numpy()
    mc.uns.update(fold["info"] | {"tfs": ["TF1", "TF2"]})
    mc.obsm["tf_counts"] = np.ones((len(mc), 2), dtype=np.float32)
    directory = processed / "folds/fold1"
    directory.mkdir(parents=True)
    (directory / "fold.json").write_text(json.dumps(fold["info"]))
    fold["cells"].to_csv(directory / "cells.tsv.gz", sep="\t")
    mc.write_h5ad(directory / "metacells.h5ad")
    atac.write_h5ad(processed / "atac.h5ad")
    fold["regions"].to_csv(processed / "regions.tsv.gz", sep="\t", index=False)
    with h5py.File(processed / "sequences.h5", "w") as handle:
        handle["onehot"] = np.zeros((20, 1344, 4), dtype=np.uint8)
        handle["peak"] = fold["regions"].peak.to_numpy(dtype="S")
    report = {"fold": 1, "config": {"model": "main_reg", "seed": 0, "smoke_steps": None,
                                   "dropout": 0.2, "augment": True},
              "history": [{"step": 1, "val_bce": .2}, {"step": 2, "val_bce": .3}],
              "best": {"step": 1}, "stopped_by": "budget", "training_loop_hours": 1., "runtime": {"torch": "fixture"}}
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    checkpoint = tmp_path / "source.pt"
    torch.save({"best_state": {"w": torch.ones(1)}, "best": .2, "history": report["history"],
                "config": {"seed": 0, "pairs_shape": (3, 8)}}, checkpoint)
    spec = {"fold": 1, "model": "main_reg", "seed": 0}
    protocol = {"schema_version": 1, "status": "frozen", "experiment_id": "fixture",
                "checkpoint_selection": "minimum validation-metacells x chr16 BCE", "selected_for_budget": [spec],
                "reference_matrix": F.REFERENCE}
    data = {"files": {F.relative(path): F.sha256(path) for path in F.required_files(1)},
            "identity": F.fold_identity(fold, 1), "provenance": {"source": "synthetic test", "training_code_revision": "fixture"}}
    run = spec | {"report_path": "report.json", "report_sha256": F.sha256(report_path),
                  "checkpoint_path": "source.pt", "checkpoint_sha256": F.sha256(checkpoint)}
    manifest = {"experiment_id": "fixture", "data": {"1": data}, "runs": [run]}
    protocol_path, manifest_path = tmp_path / "protocol.json", tmp_path / "manifest.json"
    protocol_path.write_text(json.dumps(protocol))
    manifest_path.write_text(json.dumps(manifest))
    # No git repo inside the fixture; only the recorded revision query is replaced.
    monkeypatch.setattr(F.subprocess, "check_output", lambda *a, **k: "fixture-revision\n")
    return fold, protocol, manifest, protocol_path, manifest_path


def test_preflight_only_validates_never_predicts_or_scores(inventory, monkeypatch):
    import ml4fg.final_inference as inference
    import ml4fg.final_scoring as scoring
    def forbidden(*args, **kwargs):
        raise AssertionError("preflight must not score or infer")
    monkeypatch.setattr(inference, "infer_run", forbidden)
    monkeypatch.setattr(scoring, "fit_baselines", forbidden)
    monkeypatch.setattr(scoring, "score_predictions", forbidden)
    _, protocol, manifest, *_ = inventory
    result = F.preflight(protocol, manifest)
    assert result["status"] == "ready"
    assert not result["test_inference_performed"]
    F.resolve("source.pt").unlink()
    result = F.preflight(protocol, manifest)
    assert result["status"] == "blocked" and "source.pt" in str(result["missing"])


def test_selection_retains_weights_after_source_rotation(inventory):
    _, _, _, protocol_path, manifest_path = inventory
    path = F.freeze_selection(protocol_path, manifest_path, "first")
    selection = F.read_json(path)
    assert selection["selected_complete"] and not selection["reference_complete"] and selection["descriptive_only"]
    original = path.read_bytes()
    F.resolve("source.pt").unlink()
    assert F.freeze_selection(protocol_path, manifest_path, "first") == path
    assert path.read_bytes() == original
    assert F.sha256(F.resolve(selection["runs"][0]["checkpoint_path"])) == selection["runs"][0]["checkpoint_sha256"]
    protocol = F.read_json(protocol_path)
    protocol["note"] = "changed"
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Conflicting"):
        F.freeze_selection(protocol_path, manifest_path, "first")


def test_selection_partial_requires_explicit_flag_and_preserves_prior_snapshot(inventory):
    _, protocol, manifest, protocol_path, manifest_path = inventory
    first = F.freeze_selection(protocol_path, manifest_path, "first")
    before = first.read_bytes()
    protocol["selected_for_budget"].append({"fold": 2, "model": "main_reg", "seed": 0})
    protocol_path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="Missing|missing"):
        F.freeze_selection(protocol_path, manifest_path, "second")
    second = F.freeze_selection(protocol_path, manifest_path, "second", allow_incomplete=True)
    assert not F.read_json(second)["selected_complete"]
    assert F.read_json(second)["descriptive_only"]
    assert first.read_bytes() == before


@pytest.mark.parametrize("change", ["fold", "tf_order", "best", "hash", "history", "seed"])
def test_preflight_rejects_identity_or_checkpoint_drift(inventory, change):
    _, protocol, manifest, *_ = inventory
    if change == "fold":
        report = F.read_json(F.resolve("report.json"))
        report["fold"] = 2
        F.resolve("report.json").write_text(json.dumps(report))
        manifest["runs"][0]["report_sha256"] = F.sha256(F.resolve("report.json"))
    elif change == "tf_order":
        manifest["data"]["1"]["identity"]["tf_order_sha256"] = "wrong"
    else:
        checkpoint = F.resolve("source.pt")
        state = torch.load(checkpoint, weights_only=False)
        if change == "best":
            state["best_state"] = None
        elif change == "history":
            state["history"][-1]["val_bce"] = .4
        elif change == "seed":
            state["config"]["seed"] = 4
        torch.save(state, checkpoint)
        manifest["runs"][0]["checkpoint_sha256"] = F.sha256(checkpoint) if change != "hash" else "wrong"
    result = F.preflight(protocol, manifest)
    assert result["status"] == "blocked" and result["errors"]


def test_prediction_ids_detect_same_shape_reordering(inventory, tmp_path):
    fold, *_ = inventory
    units, regions, _ = F.prediction_ids(fold)
    logits = np.zeros((len(units), len(regions)), np.float32)
    path = tmp_path / "preds/test.npz"
    metadata = F.save_predictions(path, logits, fold, {"fold": 1})
    assert np.array_equal(F.load_predictions(path, metadata, fold, {"fold": 1}), logits)
    with np.load(path) as saved:
        values = dict(saved)
    values["unit_ids"] = values["unit_ids"][::-1]
    np.savez_compressed(path, **values)
    metadata["npz_sha256"] = F.sha256(path)
    with pytest.raises(ValueError, match="unit_ids"):
        F.load_predictions(path, metadata, fold, {"fold": 1})


def test_frozen_predictions_regenerate_identical_scores_without_checkpoint(inventory, monkeypatch):
    import ml4fg.final_inference as inference
    fold, _, _, protocol_path, manifest_path = inventory
    units, regions, _ = F.prediction_ids(fold)
    logits = np.random.default_rng(3).normal(size=(len(units), len(regions))).astype(np.float32)
    monkeypatch.setattr(inference, "infer_run", lambda *args, **kwargs: logits)
    selection = F.freeze_selection(protocol_path, manifest_path, "first")
    output = F.evaluate_selection(selection, 1)
    original = output.read_bytes()
    tsv = output.with_name("scores.tsv").read_bytes()
    frozen = F.read_json(selection)["runs"][0]
    F.resolve(frozen["checkpoint_path"]).unlink()
    def forbidden(*args, **kwargs):
        raise AssertionError("regeneration must not infer")
    monkeypatch.setattr(inference, "infer_run", forbidden)
    F.evaluate_selection(selection, 1, from_predictions=True)
    assert output.read_bytes() == original
    assert output.with_name("scores.tsv").read_bytes() == tsv
    assert F.read_json(output)["full_study_claim"] is None


def test_write_once_rejects_conflicting_content(tmp_path):
    path = tmp_path / "frozen.json"
    F.write_once(path, {"score": None})
    F.write_once(path, {"score": None})
    with pytest.raises(ValueError, match="overwrite"):
        F.write_once(path, {"score": 1})


def test_protocol_cannot_shrink_registered_reference(inventory):
    _, protocol, manifest, *_ = inventory
    protocol["reference_matrix"] = protocol["selected_for_budget"]
    with pytest.raises(ValueError, match="Reference matrix"):
        F.preflight(protocol, manifest)


def test_tsv_marks_unavailable_subsets_and_ceilings():
    scored = {"grids": {"test": {"strata": {"seen": {"status": "available", "n_units": 2, "n_regions": 3,
               "metrics": {"all": {"pearson_mean": 0.2}, "variable": {"status": "unavailable", "reason": "empty"}},
               "ceilings": {"status": "unavailable", "reason": "no members"}}}}}}
    rows = list(F.score_rows(1, "fixture", 0, scored))
    assert [(row["status"], row["reason"]) for row in rows[1:]] == [("unavailable", "empty"), ("unavailable", "no members")]
    assert all(row["metric"] == "unavailable" and row["value"] is None for row in rows[1:])
