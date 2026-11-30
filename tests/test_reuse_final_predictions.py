import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ml4fg import final_eval as F
from test_final_artifacts import inventory

SPEC = importlib.util.spec_from_file_location("reuse_final_predictions", Path(__file__).resolve().parents[1] / "scripts/reuse_final_predictions.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


@pytest.fixture
def snapshots(inventory, monkeypatch):
    import ml4fg.final_inference as inference
    import ml4fg.final_scoring as scoring

    def forbidden(*args, **kwargs):
        raise AssertionError("Reuse cannot perform inference or scoring")

    monkeypatch.setattr(inference, "infer_run", forbidden)
    monkeypatch.setattr(inference, "validation_replay", forbidden)
    monkeypatch.setattr(scoring, "score_predictions", forbidden)
    fold, protocol, manifest, protocol_path, manifest_path = inventory
    for name in R.SOURCE_FILES:
        path = F.ROOT / f"src/ml4fg/{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# frozen {name} fixture\n")
    protocol.update({key: f"registered {key}" for key in R.PROTOCOL_FIELDS if key != "checkpoint_selection"})
    protocol["primary_endpoint"] = {key: f"registered {key}" for key in R.ENDPOINT_FIELDS}
    protocol_path.write_text(json.dumps(protocol))
    source = F.freeze_selection(protocol_path, manifest_path, "source")
    selection = F.read_json(source)
    run = selection["runs"][0]
    npz, metadata_path = R.artifact_paths(source, run)
    units, regions, _ = F.prediction_ids(fold)
    provenance = R.provenance(selection, source, run)
    metadata = F.save_predictions(npz, np.zeros((len(units), len(regions)), np.float32), fold, provenance)
    metadata["validation_replay"] = {"status": "pass", "provenance": provenance}
    metadata["runtime"] = {"device": "original fixture", "elapsed_seconds": 3.0}
    F.write_once(metadata_path, metadata)
    protocol["experiment_id"] = manifest["experiment_id"] = "replication-fixture"
    protocol_path.write_text(json.dumps(protocol))
    manifest_path.write_text(json.dumps(manifest))
    destination = F.freeze_selection(protocol_path, manifest_path, "destination")
    return source, destination, fold


def test_reuse_is_byte_identical_idempotent_and_keeps_original_provenance(snapshots):
    source, destination, fold = snapshots
    old, new = F.read_json(source), F.read_json(destination)
    source_npz, source_meta = R.artifact_paths(source, old["runs"][0])
    target_npz, target_meta = R.artifact_paths(destination, new["runs"][0])
    originals = {path: path.read_bytes() for path in (source, destination, source_npz, source_meta)}
    result = R.reuse_predictions(source, destination)
    assert result["reused_runs"] == ["fold1/main_reg/seed0"]
    assert result["inference_performed"] is result["scoring_performed"] is False
    assert target_npz.read_bytes() == originals[source_npz]
    metadata = F.read_json(target_meta)
    old_metadata = F.read_json(source_meta)
    changed = {key for key in metadata if metadata[key] != old_metadata.get(key)}
    assert changed == {"selection_sha256", "protocol_sha256", "reuse"}
    assert metadata["reuse"]["source_metadata_sha256"] == F.sha256(source_meta)
    assert metadata["validation_replay"] == old_metadata["validation_replay"]
    F.load_predictions(target_npz, metadata, fold, R.provenance(new, destination, new["runs"][0]))
    before = target_meta.read_bytes()
    assert R.reuse_predictions(source, destination) == result
    assert target_meta.read_bytes() == before
    assert all(path.read_bytes() == value for path, value in originals.items())


@pytest.mark.parametrize("kind", ["checkpoint", "data", "endpoint", "source"])
def test_mismatched_contract_refuses_before_writing(snapshots, kind):
    source, destination, _ = snapshots
    changed = F.read_json(destination)
    if kind == "checkpoint":
        changed["runs"][0]["checkpoint_sha256"] = "0" * 64
    elif kind == "data":
        changed["data"]["1"]["files"][next(iter(changed["data"]["1"]["files"]))] = "0" * 64
    elif kind == "endpoint":
        changed["protocol"]["primary_endpoint"]["n_select"] = 17
        changed["protocol_content_sha256"] = F.digest(changed["protocol"])
    else:
        changed["source_sha256"]["src/ml4fg/model.py"] = "0" * 64
    destination.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        R.reuse_predictions(source, destination)
    assert not (destination.parent / "pbmc").exists()


def test_changed_npz_order_and_destination_conflicts_are_rejected(snapshots):
    source, destination, _ = snapshots
    old = F.read_json(source)
    source_npz, source_meta = R.artifact_paths(source, old["runs"][0])
    target_npz, _ = R.artifact_paths(destination, old["runs"][0])
    target_npz.parent.mkdir(parents=True)
    target_npz.write_bytes(b"conflicting predictions")
    with pytest.raises(ValueError, match="Conflicting destination"):
        R.reuse_predictions(source, destination)
    assert target_npz.read_bytes() == b"conflicting predictions"
    target_npz.unlink()
    with np.load(source_npz, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    values["unit_ids"] = values["unit_ids"][::-1]
    np.savez_compressed(source_npz, **values)
    metadata = F.read_json(source_meta)
    metadata["npz_sha256"] = F.sha256(source_npz)
    source_meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="identity/order"):
        R.reuse_predictions(source, destination)
    assert not target_npz.exists()
