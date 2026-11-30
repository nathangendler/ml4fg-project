import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ml4fg import final_inference as FI, train_xchrom as TX
from ml4fg.interpretation import core, inference as I
from ml4fg.model import CrossAttnModel, build_keys, weights_by_tf
from test_final_inference import checkpoint, fold


def inputs(fold):
    units, cols = np.array([3, 0, 5]), np.array([3, 0, 2])
    mc = fold["metacells"]
    expression = TX.cell_inputs(mc, "tf", mc.obs.split.to_numpy() == "train")[units]
    interventions = [{"id": "single", "indices": [0]}, {"id": "group", "indices": [0, 2]},
                     {"id": "empty", "indices": []}]
    controls = [core.random_controls(expression, item["indices"], [True] * 3,
                                     unit_ids=mc.obs.index[units].tolist(), n_controls=2, seed=14)
                for item in interventions]
    return units, cols, expression, interventions, controls


@pytest.fixture
def selected(tmp_path, monkeypatch):
    torch.manual_seed(12)
    model = CrossAttnModel(3, d=32, n_layers=2, dropout=0.2)
    selected = copy.deepcopy(model.state_dict())
    current = copy.deepcopy(selected)
    current["head.bias"].fill_(9)
    run, _ = checkpoint(tmp_path, "main_reg", selected, current)
    run["selected"] = {"val_bce": 0.2}
    monkeypatch.setitem(FI.TRANSFORMERS, "main_reg", lambda n_tf, dropout: model)
    return model, run, selected


def test_cached_forward_matches_original_and_attention_tf_axis(fold):
    torch.manual_seed(33)
    model = CrossAttnModel(3, d=32, n_layers=2, dropout=0.2).eval()
    units, cols, expression, _, _ = inputs(fold)
    sequence, expression = torch.from_numpy(fold["sequences"][cols]).float(), torch.from_numpy(expression)
    key_idx, bias = build_keys(expression)
    targets = [np.array([0]), np.array([2, 0]), np.array([], dtype=int)]
    with torch.inference_mode():
        ordinary = model(sequence, key_idx, bias)
        explicit, weights = model.cross_attention(sequence, key_idx, bias)
        tokens = model.stem(sequence)
        cached, _ = I._cached_forward(model, tokens, expression)
        cached_explicit, attention = I._cached_forward(model, tokens, expression, targets)
        dense = torch.stack([weights_by_tf(w, key_idx, 3) for w in weights]).mean((0, 2))
        expected = torch.stack([dense[..., columns].sum(-1) for columns in targets])
    torch.testing.assert_close(cached, ordinary, rtol=0, atol=1e-6)
    torch.testing.assert_close(cached_explicit, explicit, rtol=0, atol=1e-6)
    torch.testing.assert_close(cached_explicit, ordinary, rtol=0, atol=2e-6)
    torch.testing.assert_close(attention, expected, rtol=0, atol=1e-7)
    # TF2 is absent from unit 0's original TF axis, although that unit has a second key.
    torch.testing.assert_close(attention[1, 1], attention[0, 1], rtol=0, atol=0)
    assert not attention[:, 2].any()  # All-zero unit has only the excluded null key.


def test_interventions_match_direct_forward_and_preserve_model_inputs(fold, selected):
    model, run, state = selected
    units, cols, expression, interventions, controls = inputs(fold)
    before_counts = fold["metacells"].obsm["tf_counts"].copy()
    before_controls = copy.deepcopy(controls)
    calls, progress = [], []
    hook = model.stem.register_forward_hook(lambda *args: calls.append(1))
    got = I.infer_interventions(fold, run, units, cols, interventions, controls,
                                region_batch=2, condition_batch=3, progress=progress.append)
    hook.remove()
    assert len(calls) == got["runtime"]["stem_batches"] == 2
    assert [p["completed_regions"] for p in progress] == [2, 3]
    assert all(p["total_regions"] == 3 for p in progress)
    assert not model.training and all(not child.training for child in model.modules())
    assert all(parameter.grad is None for parameter in model.parameters())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    np.testing.assert_array_equal(fold["metacells"].obsm["tf_counts"], before_counts)
    assert controls == before_controls
    sequence = torch.from_numpy(fold["sequences"][cols]).float()

    def forward(values):
        with torch.inference_mode():
            return model(sequence, *build_keys(torch.from_numpy(values))).numpy()

    np.testing.assert_allclose(got["baseline_logits"], forward(expression), rtol=0, atol=2e-6)
    assert got["baseline_attention"].shape == (3, 3, 3, 28)
    assert got["runtime"]["explicit_attention_logit_max_abs_difference"] < 2e-6
    assert got["runtime"]["explicit_attention_logit_tolerance"] == 1e-4
    assert got["runtime"]["explicit_attention_logit_parity_status"] == "pass"
    for index, item in enumerate(interventions):
        expected = forward(core.zero_columns(expression, item["indices"]))
        np.testing.assert_allclose(got["intervention_logits"][index], expected, rtol=0, atol=2e-6)
        for unit, draws in enumerate(controls[index]["columns"]):
            for control, columns in enumerate(draws):
                available = got["control_available"][index, control, unit]
                assert available == (columns is not None)
                if columns is None:
                    assert np.isnan(got["control_logits"][index, control, unit]).all()
                else:
                    expected = forward(core.zero_columns(expression[unit:unit + 1], columns))[0]
                    np.testing.assert_allclose(got["control_logits"][index, control, unit],
                                               expected, rtol=0, atol=2e-6)
    assert got["intervention_no_op"][:, 2].all()
    for index in range(3):
        np.testing.assert_array_equal(got["intervention_logits"][index, 2], got["baseline_logits"][2])
        for control in range(2):
            np.testing.assert_array_equal(got["control_logits"][index, control, 2], got["baseline_logits"][2])
    np.testing.assert_array_equal(got["intervention_logits"][2], got["baseline_logits"])
    assert got["runtime"]["reused_no_op_conditions"] > 0


def test_chunk_invariance_and_no_accessibility_target_access(fold, selected):
    _, run, _ = selected
    units, cols, _, interventions, controls = inputs(fold)
    mc = fold["metacells"]
    # No X member exists: target reads would fail immediately.
    fold["metacells"] = SimpleNamespace(obs=mc.obs, obsm=mc.obsm, uns=mc.uns)
    small = I.infer_interventions(fold, run, units, cols, interventions, controls,
                                 region_batch=1, condition_batch=1)
    large = I.infer_interventions(fold, run, units, cols, interventions, controls,
                                 region_batch=8, condition_batch=64)
    for key in ("baseline_logits", "intervention_logits", "control_logits", "baseline_attention"):
        np.testing.assert_allclose(small[key], large[key], rtol=0, atol=2e-6, equal_nan=True)
    np.testing.assert_array_equal(small["control_available"], large["control_available"])


def test_explicit_attention_disagreement_stops_before_interventions(fold, selected, monkeypatch):
    _, run, _ = selected
    units, cols, _, interventions, controls = inputs(fold)
    original = I._cached_forward
    calls = []

    def inconsistent(model, tokens, expression, attention_columns=None):
        calls.append(attention_columns is not None)
        logits, attention = original(model, tokens, expression, attention_columns)
        if attention_columns is not None:
            logits = logits + 1e-3
        return logits, attention

    monkeypatch.setattr(I, "_cached_forward", inconsistent)
    with pytest.raises(ValueError, match="fixed FP32 parity tolerance"):
        I.infer_interventions(fold, run, units, cols, interventions, controls)
    assert calls == [False, True]


@pytest.mark.parametrize("field,value,error", [
    ("model", "adaln_reg", "main_reg"),
    ("checkpoint_sha256", "0" * 64, "SHA-256"),
    ("selected", {"val_bce": 0.19}, "selected BCE"),
])
def test_frozen_checkpoint_and_model_identity_are_required(fold, selected, field, value, error):
    _, run, _ = selected
    units, cols, _, interventions, controls = inputs(fold)
    with pytest.raises(ValueError, match=error):
        I.infer_interventions(fold, run | {field: value}, units, cols, interventions, controls)


@pytest.mark.parametrize("mutation,error", [
    (lambda c: c[0]["unit_ids"].reverse(), "unit order"),
    (lambda c: c[0]["columns"][0].__setitem__(0, None), "not marked unavailable"),
    (lambda c: c[1]["columns"][0].__setitem__(0, []), "Unavailable random controls"),
    (lambda c: c[0]["status"].__setitem__(0, "no_op"), "declared no-op"),
])
def test_misaligned_or_false_control_records_fail(fold, selected, mutation, error):
    _, run, _ = selected
    units, cols, _, interventions, controls = inputs(fold)
    mutation(controls)
    with pytest.raises(ValueError, match=error):
        I.infer_interventions(fold, run, units, cols, interventions, controls)


@pytest.mark.parametrize("units,cols", [([0, 0], [0]), ([0.0], [0]), ([True], [0]),
                                         ([0], [4]), ([], [0]), ([0], [])])
def test_invalid_axes_fail_before_model_loading(fold, monkeypatch, units, cols):
    monkeypatch.setattr(FI, "_prepare_inference", lambda *a: pytest.fail("must reject before loading"))
    with pytest.raises(ValueError, match="indices|index list"):
        I.infer_interventions(fold, {"model": "main_reg"}, units, cols, [], [])
