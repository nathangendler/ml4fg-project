import json

import numpy as np
import pytest
import torch
from scipy.special import logit, softmax

from ml4fg.interpretation import core as C
from ml4fg.model import build_keys


@pytest.mark.parametrize("tensor", [False, True])
def test_knockout_clones_removes_only_selected_keys_and_retains_null(tensor):
    original = np.array([[1., 0., 3.], [0., 2., 0.]], dtype=np.float32)
    expression = torch.tensor(original) if tensor else original.copy()
    result = C.zero_columns(expression, [0, 0, 2])
    np.testing.assert_array_equal(expression, original)
    np.testing.assert_array_equal(result, [[0., 0., 0.], [0., 2., 0.]])
    assert result is not expression
    keys, biases = build_keys(torch.as_tensor(result))
    assert keys[:, 0].tolist() == [3, 3]  # Null key survives both all-zero and nonzero units.
    assert torch.isfinite(biases[:, 0]).all()
    np.testing.assert_array_equal(C.zero_columns(expression, []), original)


@pytest.mark.parametrize("expression,columns", [([[1., -1.]], [0]), ([[float('nan')]], [0]),
                                               ([[1.]], [-1]), ([[1.]], [1]), ([[1.]], [.5])])
def test_knockout_rejects_invalid_inputs(expression, columns):
    with pytest.raises(ValueError):
        C.zero_columns(np.array(expression), columns)


def test_eligibility_uses_authoritative_fold_exclusions_not_metacell_detection():
    names = ["SPI1", "SPIB", "PAX5", "OTHER"]
    # Even all-zero metacell expression cannot override the cell-level support definition.
    trained = C.intervention_eligibility(names, "SPI1", ["SPI1", "SPIB", "ABSENT"],
                                        untrained_tfs=["SPIB", "PAX5"], train_expression=np.zeros((2, 4)))
    assert trained["status"] == "ok"
    assert trained["singleton"]["indices"] == [0]
    assert trained["group"]["included"] == ["SPI1"]
    assert trained["group"]["untrained"] == ["SPIB"]
    assert trained["group"]["missing"] == ["ABSENT"]
    assert trained["group"]["exclude_indices"] == [0, 1]
    untrained = C.intervention_eligibility(names, "PAX5", ["PAX5", "OTHER"], untrained_tfs=["PAX5"])
    assert untrained["reason"] == "focal_untrained"
    assert untrained["singleton"]["indices"] == untrained["group"]["indices"] == []
    missing = C.intervention_eligibility(names, "MISSING", ["MISSING", "OTHER"], untrained_tfs=[])
    assert missing["reason"] == "focal_missing"


def test_knockout_controls_match_expressed_count_not_group_size_and_are_chunk_invariant():
    expr = np.array([[3, 0, 2, 4, 1, 1], [2, 1, 3, 2, 0, 1], [0, 0, 1, 1, 1, 1]], dtype=float)
    trained = np.array([True, True, True, True, True, False])
    before = expr.copy()
    kwargs = dict(target_columns=[0, 1], trained_mask=trained, exclude_columns=[0, 1, 2])
    all_controls = C.random_controls(expr, unit_ids=["a", "b", "c"], **kwargs)
    assert all_controls["status"] == ["ok", "insufficient_controls", "no_op"]
    assert all_controls["removed_count"] == [1, 2, 0]
    assert all_controls["candidate_count"] == [2, 1, 2]
    assert len(all_controls["columns"][0]) == 32
    assert {tuple(x) for x in all_controls["columns"][0]} == {(3,), (4,)}
    assert all_controls["columns"][1] == [None] * 32
    assert all_controls["columns"][2] == [[]] * 32
    for unit in range(3):
        chunk = C.random_controls(expr[unit:unit + 1], unit_ids=[["a", "b", "c"][unit]], **kwargs)
        assert chunk["columns"][0] == all_controls["columns"][unit]
        assert chunk["random_expression_mass"][0] == all_controls["random_expression_mass"][unit]
    for draw, mass in zip(all_controls["columns"][0], all_controls["random_expression_mass"][0]):
        assert mass == expr[0, draw].sum()
    np.testing.assert_array_equal(expr, before)
    json.dumps(all_controls, allow_nan=False)


def test_knockout_controls_never_select_untrained_or_unexpressed_and_have_no_replacement():
    expr = np.array([[1., 3., 2., 5., 6., 0., 8.]])
    controls = C.random_controls(expr, [0, 1], [True] * 6 + [False], unit_ids=["unit"])
    for draw in controls["columns"][0]:
        assert len(draw) == len(set(draw)) == 2
        assert set(draw) <= {2, 3, 4}
    with pytest.raises(ValueError, match="fold-trained"):
        C.random_controls(expr, [6], [True] * 6 + [False], unit_ids=["unit"])


def test_region_matching_excludes_unknown_and_unmatched_positives_without_replacement():
    matched = C.match_occurrences([1, 1, 1, 1, 0, 0, 0], [.3, .31, .8, np.nan, .32, .34, .75])
    assert set(matched["positive_indices"]) == {0, 1}
    assert set(matched["negative_indices"]) == {4, 5}
    assert matched["n_pairs"] == 2
    assert matched["n_unmatched_positive"] == 2
    assert matched["n_invalid_gc_positive"] == 1
    assert matched == C.match_occurrences([1, 1, 1, 1, 0, 0, 0], [.3, .31, .8, np.nan, .32, .34, .75])


def test_token_matching_requires_both_edge_class_and_clipped_length():
    matched = C.match_occurrences([1, 1, 1, 0, 0, 0], [.5] * 6,
                                  clipped_lengths=[145, 244, 147, 145, 244, 146],
                                  edge_class=[0, 1, 2, 0, 2, 2])
    assert matched["positive_indices"] == [0]
    assert matched["negative_indices"] == [3]
    assert matched["n_unmatched_positive"] == 2


def _effect_fixture():
    motif = np.tile([True, False], 40)
    base = np.full((2, len(motif)), .7)
    drop = np.array([np.where(motif, .3, .1), np.where(motif, .5, .2)])
    random_drop = np.array([np.where(motif, .1, .05), np.where(motif, .2, .1)])
    return logit(base), logit(base - drop), np.stack([logit(base - random_drop)] * 2), motif


def test_knockout_effect_components_equal_metacell_weight_and_random_null_adjustment():
    base, knockout, random, motif = _effect_fixture()
    rows = C.controlled_effects(base, knockout, random, motif, np.full(len(motif), .4),
                                ["B", "B"], n_bootstrap=40)
    row = rows[0]
    assert row["status"] == "ok"
    assert row["components"]["raw_drop"] == pytest.approx(.275)
    assert row["components"]["motif_positive_drop"] == pytest.approx(.4)
    assert row["components"]["matched_negative_drop"] == pytest.approx(.15)
    assert row["components"]["motif_contrast"] == pytest.approx(.25)
    assert row["components"]["random_contrast"] == pytest.approx(.075)
    assert row["components"]["adjusted_contrast"] == pytest.approx(.175)
    assert row["confidence_intervals"]["adjusted_contrast"] == pytest.approx([.15, .2])
    assert row["bootstrap"]["n_valid"] == 40
    assert rows == C.controlled_effects(base, knockout, random, motif, np.full(len(motif), .4),
                                        ["B", "B"], n_bootstrap=40)
    json.dumps(rows, allow_nan=False)


def test_knockout_unrelated_key_softmax_renormalization_is_not_zero_null():
    # Removing a zero-valued distractor changes the normalization and hence prediction.
    key_bias = np.array([0., 1., 2.])  # Null, focal, distractor.
    motif = np.tile([True, False], 40)
    values = np.stack([np.zeros(len(motif)), np.where(motif, 2., .3), np.zeros(len(motif))])
    base = softmax(key_bias) @ values
    knockout = softmax(key_bias[[0, 2]]) @ values[[0, 2]]
    random = softmax(key_bias[[0, 1]]) @ values[[0, 1]]
    assert not np.allclose(base, random)
    row = C.controlled_effects(base[None], knockout[None], random[None, None], motif,
                               np.full(len(motif), .4), ["mono"], n_bootstrap=20)[0]
    assert row["components"]["random_contrast"] != pytest.approx(0.)
    assert row["components"]["adjusted_contrast"] != pytest.approx(row["components"]["motif_contrast"])


def test_knockout_no_op_units_count_but_unavailable_controls_are_explicitly_excluded():
    motif = np.tile([True, False], 40)
    base = np.zeros((3, len(motif)))
    knockout = base.copy()
    knockout[0, motif] = -1.
    controls = np.zeros((2, 3, len(motif)))
    controls[:, 2] = np.nan
    row = C.controlled_effects(base, knockout, controls, motif, np.full(len(motif), .5), ["B"] * 3,
                               control_status=["ok", "no_op", "insufficient_controls"], n_bootstrap=20)[0]
    assert row["n_metacells"] == 2 and row["n_metacells_total"] == 3
    assert row["n_no_op"] == row["n_insufficient_controls"] == 1
    assert row["components"]["adjusted_contrast"] == pytest.approx((.5 - 1 / (1 + np.e)) / 2)
    assert row["per_metacell"][1]["components"]["adjusted_contrast"] == 0.
    with pytest.raises(ValueError, match="finite logits"):
        C.controlled_effects(base, knockout, controls, motif, np.full(len(motif), .5), ["B"] * 3, n_bootstrap=2)


def test_knockout_bootstrap_retains_duplicate_region_occurrences_and_rematches(monkeypatch):
    observed = []
    original = C.match_occurrences
    def record(labels, gc, **kwargs):
        result = original(labels, gc, **kwargs)
        observed.append((len(labels), int(np.sum(labels)), result["n_pairs"]))
        return result
    monkeypatch.setattr(C, "match_occurrences", record)
    base, knockout, random, motif = _effect_fixture()
    C.controlled_effects(base[:1], knockout[:1], random[:, :1], motif, np.full(len(motif), .4),
                         ["B"], n_bootstrap=30)
    # A fixed-pair bootstrap always preserves exactly 40 positives and 40 negatives.
    assert len(observed) == 31
    assert all(length == 80 for length, _, _ in observed)
    assert any(positives != 40 for _, positives, _ in observed[1:])
    assert all(pairs == min(positives, 80 - positives) for _, positives, pairs in observed)


def test_knockout_undefined_bootstrap_interval_is_not_silently_conditioned_on_valid_draws():
    row = C.controlled_effects(np.zeros((1, 2)), np.full((1, 2), -1.), np.zeros((1, 1, 2)),
                               [True, False], [.5, .5], ["B"], n_bootstrap=100)[0]
    assert row["status"] == "ok" and row["n_metacells"] == 1
    assert 0 < row["bootstrap"]["n_valid"] < 100
    assert row["bootstrap"]["status"] == "unavailable_undefined_resamples"
    assert row["confidence_intervals"]["adjusted_contrast"] is None


def test_knockout_no_matched_regions_is_unavailable_not_an_invented_zero():
    row = C.controlled_effects(np.zeros((1, 2)), np.full((1, 2), -1.), np.zeros((1, 1, 2)),
                               [True, True], [.5, .5], ["B"], n_bootstrap=2)[0]
    assert row["status"] == "unavailable" and row["reason"] == "no_matched_regions"
    assert row["components"]["adjusted_contrast"] is None
    assert row["components"]["raw_drop"] > 0


def test_attention_averages_units_before_auroc_and_handles_ties():
    labels = np.tile([True, False], (40, 1))
    # Individual AUCs are 1 and 0, but their equally weighted mean attention has AUC1.
    scores = np.array([np.tile([.9, .1], (40, 1)), np.tile([.1, .2], (40, 1))])
    row = C.attention_association(scores, labels, np.full((40, 2), .4), [244, 244], [1, 1],
                                  ["mono", "mono"], n_bootstrap=30)[0]
    assert row["auroc"] == 1.
    assert row["auroc_ci"] == [0., 1.]
    tied = C.attention_association(np.ones((1, 40, 2)), labels, np.full((40, 2), .4), [244, 244], [1, 1],
                                   ["mono"], n_bootstrap=10)[0]
    assert tied["auroc"] == .5 and tied["auroc_ci"] == [.5, .5]
    assert tied["n_metacells"] == 1
    json.dumps([row, tied], allow_nan=False)


def test_attention_bootstrap_resamples_whole_regions_with_all_their_tokens(monkeypatch):
    observed = []
    original = C.match_occurrences
    def record(labels, gc, **kwargs):
        observed.append(np.asarray(labels).reshape(6, 3).copy())
        return original(labels, gc, **kwargs)
    monkeypatch.setattr(C, "match_occurrences", record)
    labels = np.array([[True, False, False]] * 3 + [[False, True, True]] * 3)
    scores = np.where(labels, .8, .2)[None]
    result = C.attention_association(scores, labels, np.full((6, 3), .5), [244] * 3, [1] * 3,
                                     ["mono"], n_bootstrap=20)[0]
    assert result["auroc"] == 1. and result["auroc_ci"] == [1., 1.]
    assert len(observed) == 21
    allowed = {tuple(row) for row in labels}
    assert all(tuple(row) in allowed for replicate in observed for row in replicate)
    assert any(not np.array_equal(replicate, labels) for replicate in observed[1:])


@pytest.mark.parametrize("label", [False, True])
def test_attention_without_both_classes_is_explicitly_unavailable(label):
    row = C.attention_association(np.ones((1, 2, 2)), np.full((2, 2), label), np.full((2, 2), .5),
                                  [244] * 2, [1] * 2, ["B"], n_bootstrap=2)[0]
    assert row["status"] == "unavailable"
    assert row["auroc"] is row["auroc_ci"] is None
