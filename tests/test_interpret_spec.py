import numpy as np
import pytest

from ml4fg.interpretation import spec as S


def test_identifier_selection_does_not_depend_on_input_order():
    ids = np.array(["peakA", "peakB", "peakC", "peakD", "peakE"])
    eligible = np.array([True, False, True, True, True])
    selected = S.selected_indices(ids, eligible, 2)
    permutation = np.array([4, 1, 0, 3, 2])
    other = S.selected_indices(ids[permutation], eligible[permutation], 2)
    assert set(ids[selected]) == set(ids[permutation][other])
    assert np.array_equal(selected, np.sort(selected))
    assert "peakB" not in ids[selected]


def test_input_hash_fails_before_analysis(tmp_path):
    p = tmp_path / "input.json"
    p.write_text("{}")
    S.verify_files({str(p): S.F.sha256(p)})
    p.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="identity mismatch"):
        S.verify_files({str(p): "0" * 64})


def test_test_scope_cannot_omit_metacells():
    with pytest.raises(ValueError, match="every test-split"):
        S.prepare("unused", "test", unit_limit=1)


def test_invalid_analysis_id_cannot_escape_output_root():
    with pytest.raises(ValueError, match="Analysis ID"):
        S.prepare("unused", "../../overwrite")


@pytest.fixture
def frozen_spec(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import pandas as pd

    monkeypatch.setattr(S, "ROOT", tmp_path)
    monkeypatch.setattr(S.F, "ROOT", tmp_path)
    obs = pd.DataFrame(
        {
            "split": ["val", "train"],
            "cell_type": ["B cells", "T cells"],
            "heldout": [True, False],
        },
        index=["u1", "u2"],
    )
    mc = SimpleNamespace(obs=obs, obs_names=obs.index, uns={"tfs": ["SPI1"]})
    regions = pd.DataFrame({"peak": ["p1", "p2"], "split": ["val", "train"]})
    fold = {"metacells": mc, "regions": regions, "info": {"untrained_tfs": []}}
    monkeypatch.setattr(S, "load_fold", lambda *args, **kwargs: fold)
    monkeypatch.setattr(S.F, "fold_identity", lambda *args: {"fold": 1})
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fixture")
    report = tmp_path / "model.json"
    report.write_text("{}")
    run = {
        "model": "main_reg",
        "seed": 0,
        "fold": 1,
        "checkpoint_path": "model.pt",
        "checkpoint_sha256": S.F.sha256(checkpoint),
        "report_path": "model.json",
        "report_sha256": S.F.sha256(report),
    }
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"runs": [run]}))
    inputs = tmp_path / "inputs.json"
    inputs.write_text(
        json.dumps(
            {
                "files": {},
                "groups": {"SPI1": ["SPI1"]},
                "focal_tfs": S.FOCALS + ["REST"],
            }
        )
    )
    entry = {
        "run": run,
        "data": {"files": {}, "identity": {"fold": 1}},
        "unit_indices": [0],
        "unit_ids": ["u1"],
        "region_indices": [0],
        "region_ids": ["p1"],
        "cell_types": ["B cells"],
        "heldout": [True],
        "tfs": ["SPI1"],
        "untrained_tfs": [],
    }
    value = {
        "schema_version": 1,
        "status": "frozen",
        "parameters": S.PARAMETERS,
        "source_sha256": {},
        "selection_path": "selection.json",
        "selection_sha256": S.F.sha256(selection),
        "inputs_path": "inputs.json",
        "inputs_sha256": S.F.sha256(inputs),
        "groups": {"SPI1": ["SPI1"]},
        "focal_tfs": S.FOCALS + ["REST"],
        "runs": [entry],
        "grid": "val",
        "region_count_requested": 1,
    }
    return tmp_path / "spec.json", value


@pytest.mark.parametrize(
    "field,value",
    [
        ("cell_types", ["Wrong lineage"]),
        ("heldout", [False]),
        ("tfs", ["WRONG"]),
        ("unit_ids", ["wrong"]),
    ],
)
def test_validate_rejects_changed_biological_identity(frozen_spec, field, value):
    import json

    path, spec = frozen_spec
    path.write_text(json.dumps(spec))
    S.validate(path)
    spec["runs"][0][field] = value
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="ordering or split mismatch"):
        S.validate(path)


def test_validate_rejects_unsupported_recorded_parameters(frozen_spec):
    import json

    path, spec = frozen_spec
    spec["parameters"] = dict(spec["parameters"], gc_bin_width=0.10)
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="parameters differ"):
        S.validate(path)


@pytest.mark.parametrize("mutation", ["empty", "duplicate", "incomplete_test"])
def test_validate_requires_declared_fold_coverage(frozen_spec, mutation):
    import json

    path, spec = frozen_spec
    if mutation == "empty":
        spec["runs"] = []
    elif mutation == "duplicate":
        spec["runs"] *= 2
    else:
        spec["grid"] = "test"
        spec["region_count_requested"] = 256
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="fold"):
        S.validate(path)
