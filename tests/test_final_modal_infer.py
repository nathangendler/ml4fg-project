import copy
import importlib.util
import shutil
from pathlib import Path

import pytest
import torch

from ml4fg import final_eval as F
from test_final_artifacts import inventory


SPEC = importlib.util.spec_from_file_location(
    "final_modal_infer", Path(__file__).resolve().parents[1] / "scripts/final_modal_infer.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_staging_refuses_changed_inputs_and_conflicting_outputs(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"frozen input")
    expected = M.file_hash(source)
    M.copy_verified(source, target, expected)
    M.copy_verified(source, target, expected)
    assert target.read_bytes() == b"frozen input"
    source.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        M.copy_verified(source, target, expected)
    with pytest.raises(ValueError, match="Refusing to replace"):
        M.copy_verified(source, target, M.file_hash(source))
    assert target.read_bytes() == b"frozen input"
    for path in ("", "/tmp/out", "data/../../out"):
        with pytest.raises(ValueError, match="project-relative"):
            M.relative_path(path)


def test_selection_requires_exact_frozen_source_and_coverage(inventory, monkeypatch):
    _, _, _, protocol, manifest = inventory
    selection = F.read_json(F.freeze_selection(protocol, manifest, "modal"))
    assert M.selected_run(selection, 1, "main_reg", 0)["model"] == "main_reg"
    with pytest.raises(ValueError, match="Exactly one"):
        M.selected_run(selection, 1, "main_reg", 1)
    changed = copy.deepcopy(selection)
    changed["descriptive_only"] = False
    with pytest.raises(ValueError, match="coverage flags"):
        M.selected_run(changed, 1, "main_reg", 0)
    monkeypatch.setattr(F, "source_fingerprints", lambda: {"src/ml4fg/train.py": "changed"})
    with pytest.raises(ValueError, match="Scientific source"):
        M.selected_run(selection, 1, "main_reg", 0)


def test_failed_validation_replay_publishes_audit_without_test_inference(inventory, monkeypatch):
    import ml4fg.final_inference as inference

    _, _, _, protocol, manifest = inventory
    root = F.ROOT
    (root / "pyproject.toml").write_text("# source identity fixture\n")
    selection_path = F.freeze_selection(protocol, manifest, "modal")
    selection = F.read_json(selection_path)
    volume = root / "volume"
    files = [path for path in F.required_files(1) if path.name != "atac.h5ad"]
    files += [selection_path, root / selection["runs"][0]["checkpoint_path"]]
    for path in files:
        destination = volume / path.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    monkeypatch.setattr(M, "PROJECT_ROOT", root)
    monkeypatch.setattr(M, "VOLUME_ROOT", volume)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inference, "validation_replay", lambda *a, **k: {"status": "fail", "historical_absolute_difference": .02})

    def forbidden(*args, **kwargs):
        raise AssertionError("Test inference must not run after validation replay fails")

    monkeypatch.setattr(inference, "infer_run", forbidden)
    result = M.execute_one(str(selection_path.relative_to(root)), 1, "main_reg", 0,
                           F.sha256(selection_path), M.source_hash(root))
    assert result["status"] == "validation_failed"
    output = volume / selection_path.parent.relative_to(root) / "pbmc/fold1"
    assert F.read_json(output / "main_reg_s0.validation-replay.json")["status"] == "fail"
    assert not (output / "preds/main_reg_s0.npz").exists()
    assert not (volume / F.PROCESSED.relative_to(root) / "atac.h5ad").exists()
