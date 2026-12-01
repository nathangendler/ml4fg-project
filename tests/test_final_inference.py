import copy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import build_fold
from ml4fg import final_inference as F
from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.xchrom import XChrom


@pytest.fixture
def fold():
    rows = [{"split": split, "cell_type": "B" if heldout else "T", "heldout": heldout}
            for split, heldout in [("test", False), ("train", False), ("val", False),
                                  ("test", True), ("train", False), ("excluded", False)]]
    profiles = [np.zeros((2, 4), np.uint8) for _ in rows]
    f, _ = build_fold(rows, profiles, ["chr8", "chr1", "chr16", "chr9"])
    mc = f["metacells"]
    mc.obs["rna_total"] = 100.0
    mc.obsm["tf_counts"] = np.array([[1, 3, 0], [0, 2, 4], [5, 0, 1],
                                      [3, 0, 2], [2, 1, 0], [0, 0, 0]], np.float32)
    mc.uns["tfs"] = ["TF0", "TF1", "TF2"]
    codes = np.random.default_rng(14).integers(0, 4, (4, 1344))
    f["sequences"] = np.eye(4, dtype=np.uint8)[codes]
    return f


def checkpoint(tmp_path, name, weights, current=None, best=0.2):
    progress = "step" if name in F.TRANSFORMERS else "epoch"
    loop = {"best_state": weights, "best": best,
            "history": [{progress: 1, "val_bce": best}, {progress: 2, "val_bce": best + 0.1}]}
    state = {"config": {"seed": 0}, "model": current if current is not None else weights}
    state.update(loop if name in F.TRANSFORMERS else {"loop": loop})
    path = tmp_path / f"{name}.pt"
    torch.save(state, path)
    run = {"model": name, "checkpoint_path": str(path),
           "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return run, state


@pytest.mark.parametrize("name,cls", [("main_reg", CrossAttnModel), ("adaln_reg", AdaLNModel)])
def test_transformer_uses_selected_weights_and_preserves_batchnorm(tmp_path, fold, monkeypatch, name, cls):
    torch.manual_seed(1)
    model = cls(3, dropout=0.2)
    selected = copy.deepcopy(model.state_dict())
    selected["head.weight"].zero_()
    selected["head.bias"].fill_(0.75)
    current = copy.deepcopy(selected)
    current["head.bias"].fill_(9.0)
    run, _ = checkpoint(tmp_path, name, selected, current)
    # Return the real model so its inference mode and buffers can be checked afterwards.
    monkeypatch.setitem(F.TRANSFORMERS, name, lambda n_tf, dropout: model)
    got = F.infer_run(fold, run)
    assert got.shape == (2, 3) and got.dtype == np.float32
    np.testing.assert_array_equal(got, np.full((2, 3), 0.75, np.float32))
    assert not model.training and all(not m.training for m in model.modules())
    for key, value in model.state_dict().items():
        if "running_" in key or "num_batches_tracked" in key:
            torch.testing.assert_close(value, selected[key], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["xchrom", "xchrom_tf"])
def test_xchrom_uses_nested_selected_weights_and_expected_input_kind(tmp_path, fold, name):
    model = XChrom(3)
    selected = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
    selected["dense_norm.bias"].fill_(1.0)
    selected["cell.3.bias"].fill_(0.25)
    current = copy.deepcopy(selected)
    current["cell.3.bias"].fill_(4.0)
    run, state = checkpoint(tmp_path, name, selected, current)
    got = F.infer_run(fold, run)
    expected = 32 * 0.25 * torch.sigmoid(torch.tensor(1.702)).item()
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert F.selected_checkpoint_info(state, name)["progress_key"] == "epoch"
    run["config"] = {"cell_input": "tf" if name == "xchrom" else "rna"}
    with pytest.raises(ValueError, match="cell_input"):
        F.infer_run(fold, run)


def test_source_order_chunking_and_independence_from_accessibility_targets(tmp_path, fold, monkeypatch):
    torch.manual_seed(7)
    model = CrossAttnModel(3).eval()
    run, _ = checkpoint(tmp_path, "main", model.state_dict())
    mc = fold["metacells"]
    inputs = tx.cell_inputs(mc, "tf", (mc.obs["split"] == "train").to_numpy())
    with torch.inference_mode():
        full = T.forward(model, torch.from_numpy(fold["sequences"]), torch.from_numpy(inputs)).numpy()
    want = full[[0, 3]][:, [0, 1, 3]]
    monkeypatch.setattr(T, "PAIRS_PER_FORWARD", 2)
    small_chunks = F.infer_run(fold, run)
    np.testing.assert_allclose(small_chunks, want, rtol=0, atol=2e-6)
    monkeypatch.setattr(T, "PAIRS_PER_FORWARD", 2048)
    mc.X[:] = 1
    large_chunks = F.infer_run(fold, run)
    np.testing.assert_allclose(large_chunks, want, rtol=0, atol=2e-6)


@pytest.mark.parametrize("name", ["main", "adaln", "xchrom", "xchrom_tf"])
def test_missing_selected_weights_never_falls_back_to_current(name):
    current = {"weight": torch.ones(1)}
    for absent in ({}, {"best_state": None}, {"best_state": {}}):
        state = {"model": current}
        state.update(absent if name in F.TRANSFORMERS else {"loop": absent})
        with pytest.raises(ValueError, match="best_state"):
            F.selected_weights(state, name)


def test_checkpoint_hash_and_selection_history_are_verified(tmp_path):
    run, state = checkpoint(tmp_path, "main", {"weight": torch.ones(1)})
    assert F.load_checkpoint(run)["best"] == 0.2
    info = F.selected_checkpoint_info(state, "main")
    assert info["progress_key"] == "step" and info["config"]["seed"] == 0
    state["best"] = 0.1
    with pytest.raises(ValueError, match="disagrees"):
        F.selected_checkpoint_info(state, "main")
    run["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        F.load_checkpoint(run)


def test_strict_model_loading_rejects_incomplete_selected_state(tmp_path, fold):
    run, _ = checkpoint(tmp_path, "main", {"head.bias": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="Missing key"):
        F.infer_run(fold, run)


def test_nonfinite_inputs_and_predictions_fail(tmp_path, fold):
    model = AdaLNModel(3)
    selected = model.state_dict()
    selected["head.bias"].fill_(float("nan"))
    run, _ = checkpoint(tmp_path, "adaln", selected)
    with pytest.raises(ValueError, match="finite, aligned logits"):
        F.infer_run(fold, run)
    fold["metacells"].obsm["tf_counts"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite cell inputs"):
        F.infer_run(fold, run)


def test_run_config_must_match_model_family(tmp_path, fold):
    run, _ = checkpoint(tmp_path, "main_reg", {"weight": torch.ones(1)})
    run["config"] = {"dropout": 0.0}
    with pytest.raises(ValueError, match="regularization"):
        F.infer_run(fold, run)
    with pytest.raises(ValueError, match="canonical model"):
        F.selected_weights({}, "xchrom_s1")


def test_validation_replay_reads_only_validation_targets(tmp_path, fold):
    model = AdaLNModel(3)
    state = model.state_dict()
    state["head.weight"].zero_()
    state["head.bias"].zero_()
    expected = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.zeros(1), torch.zeros(1)))
    run, _ = checkpoint(tmp_path, "adaln", state, best=expected)
    original = fold["metacells"]

    class ValidationCounts:
        def __getitem__(self, rows):
            np.testing.assert_array_equal(rows, [2])

            class ValidationColumns:
                def __getitem__(self, selection):
                    np.testing.assert_array_equal(selection[1], [2])
                    return original.X[[2]][:, [2]]

            return ValidationColumns()

    fold["metacells"] = SimpleNamespace(X=ValidationCounts(), obs=original.obs,
                                        obsm=original.obsm, uns=original.uns)
    audit = F.validation_replay(fold, run)
    assert audit["status"] == "pass" and audit["n_units"] == audit["n_regions"] == 1
    assert audit["historical_precision_bce"] == pytest.approx(expected)
    assert audit["float32_bce"] == audit["historical_precision_bce"]


def test_validation_replay_reports_checkpoint_data_disagreement(tmp_path, fold):
    model = AdaLNModel(3)
    state = model.state_dict()
    state["head.weight"].zero_()
    state["head.bias"].zero_()
    run, _ = checkpoint(tmp_path, "adaln", state, best=0.2)
    audit = F.validation_replay(fold, run)
    assert audit["status"] == "fail" and audit["historical_absolute_difference"] > 0.4
