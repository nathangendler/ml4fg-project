import copy
import json

import numpy as np
import pytest

from conftest import build_fold
from ml4fg import baselines as B
from ml4fg import final_scoring as F
from ml4fg import grid as G
from ml4fg import metrics as M


def final_fold(chroms=None, singleton_test=False):
    chroms = ["chr1", "chr8", "chr16", "chr9"] * 10 if chroms is None else chroms
    pairs = [("train", "A")] * 3 + [("train", "B")] * 2 + [("val", "A"), ("val", "B"), ("val", "A")]
    pairs += [("test", "A")] * 2 + [("test", "B")] * 2 + [("test", "H")] * 4 + [("excluded", "A")]
    rows = [{"split": split, "cell_type": typ, "heldout": typ == "H"} for split, typ in pairs]
    rng = np.random.default_rng(19)
    profiles = [(rng.uniform(size=(1 if singleton_test and row["split"] == "test" else 4, len(chroms)))
                 < rng.uniform(0.15, 0.85, len(chroms))).astype(np.uint8) for row in rows]
    pcs = np.array([[0], [1], [2], [10], [11], [0.9], [10.2], [4], [0.7], [1.8], [10.5], [10.7], [8], [9], [6], [7], [3]])
    fold, atac = build_fold(rows, profiles, chroms, pcs=pcs)
    return fold, atac, np.vstack([p.mean(0) for p in profiles])


def prediction_layout(fold, fractions):
    rows = fold["metacells"].obs["split"].eq("test").to_numpy()
    cols = fold["regions"]["split"].isin(["train", "test"]).to_numpy()
    return fractions[rows][:, cols]


def test_final_grid_keeps_validation_mapping_and_aligns_shuffled_member_atac():
    original = dict(G.GRID)
    fold, atac, fractions = final_fold()
    aligned = G.cell_atac(fold, atac)
    cells = F.final_cells(fold, aligned)
    assert G.GRID == original
    assert set(cells) == {"test_metacells_x_train_chroms", "test_metacells_x_chr8_chr9"}
    for name, cell in cells.items():
        assert cell.units.tolist() == list(range(8, 16))
        assert cell.train_units.tolist() == list(range(5))
        np.testing.assert_allclose(cell.obs, fractions[8:16][:, cell.regions])
        np.testing.assert_allclose(cell.obs_train, fractions[:5][:, cell.regions])
        assert cell.unit_table["heldout"].tolist() == [False] * 4 + [True] * 4
        assert cell.ceiling["all"]["n_skipped_units"] == 0
        expected = M.variable_regions(cell.obs_train, cell.train_table)
        np.testing.assert_array_equal(cell.variable, expected)
        if name.endswith("chr8_chr9"):
            assert set(fold["regions"].loc[cell.regions, "chrom"]) == {"chr8", "chr9"}


def test_final_grid_rejects_wrong_test_chromosomes_and_duplicate_ids():
    fold, *_ = final_fold()
    fold["regions"].loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="exactly chr8 and chr9"):
        F.final_cells(fold)
    fold, *_ = final_fold()
    fold["regions"].loc[0, "peak"] = fold["regions"].loc[1, "peak"]
    with pytest.raises(ValueError, match="IDs must be unique"):
        F.final_cells(fold)


def test_final_scores_match_existing_statistics_for_combined_and_separate_strata():
    fold, atac, fractions = final_fold()
    pred = prediction_layout(fold, fractions) * 0.8 + 0.1
    aligned = G.cell_atac(fold, atac)
    out = F.score_predictions(fold, pred, cells_atac=aligned)
    included = fold["regions"]["split"].isin(["train", "test"]).to_numpy()
    for name, cell in F.final_cells(fold).items():
        grid = out["grids"][name]
        assert grid["variable_role"] == ("descriptive_target_informed" if cell.region_split == "test" else "training_defined")
        for stratum, mask in {"combined": np.ones(8, bool), "seen": np.r_[np.ones(4, bool), np.zeros(4, bool)],
                              "heldout": np.r_[np.zeros(4, bool), np.ones(4, bool)]}.items():
            summary = grid["strata"][stratum]
            units = cell.unit_table.iloc[np.flatnonzero(mask)]
            expected = F.json_compatible(M.evaluate(pred[mask][:, cell.regions[included]], cell.obs[mask], units, cell.variable))
            assert summary["status"] == "available"
            assert summary["metrics"]["all"] == expected["all"]
            assert summary["metrics"]["variable"] == expected["variable"]
            if stratum == "combined":
                assert summary["metrics"]["differential"] == expected["differential"]
                assert summary["metrics"]["differential"]["n_pairs"] == 40
            else:
                assert summary["metrics"]["differential"]["status"] == "unavailable"
            cu = G.cell_units(fold, cell.units[mask])
            ceiling = M.ceilings(cell.obs[mask], units, aligned[cu >= 0][:, cell.regions], cu[cu >= 0], cell.variable)
            assert summary["ceilings"] == F.json_compatible(ceiling)
    json.dumps(out, allow_nan=False)
    assert out == F.score_predictions(fold, pred, cells_atac=aligned)


def test_fit_baselines_selects_k_on_validation_not_test_observations():
    fold, _, _ = final_fold()
    fitted = F.fit_baselines(fold)
    val = G.grid_cell(fold, "val_metacells_x_train_chroms")
    expected = B.score_baselines(fold, val)["rna_knn"]
    assert fitted["rna_knn"]["k"] == expected["k"]
    assert fitted["rna_knn"]["k_curve"] == expected["k_curve"]
    changed = copy.deepcopy(fold)
    mc = changed["metacells"]
    X = mc.X.toarray()
    X[8:16] = 4 - X[8:16]
    mc.X = type(mc.X)(X)
    assert F.fit_baselines(changed) == fitted
    assert fitted["rna_knn"]["validation_grid"] == "val_metacells_x_train_chroms"
    assert fitted["rna_knn"]["validation_unit_ids"] == ["mc5", "mc6", "mc7"]


def test_baseline_predictions_do_not_depend_on_test_targets(monkeypatch):
    fold, *_ = final_fold()
    fitted = F.fit_baselines(fold)
    predictions = []
    original = F._metric_summary

    def capture(pred, *args):
        predictions.append(pred.copy())
        return original(pred, *args)

    monkeypatch.setattr(F, "_metric_summary", capture)
    original_scores = F.score_final_baselines(fold, fitted)
    before = predictions.copy()
    predictions.clear()
    changed = copy.deepcopy(fold)
    X = changed["metacells"].X.toarray()
    X[8:16] = 4 - X[8:16]
    changed["metacells"].X = type(changed["metacells"].X)(X)
    changed_scores = F.score_final_baselines(changed, fitted)
    assert original_scores != changed_scores
    assert len(before) == len(predictions)
    for a, b in zip(before, predictions):
        np.testing.assert_array_equal(a, b)


def test_baseline_oracles_and_unsupported_types_are_explicit_and_finite():
    fold, *_ = final_fold()
    fold["metacells"].obs.loc["mc8", "cell_type"] = "unseen-fine-type"
    out = F.score_final_baselines(fold, F.fit_baselines(fold))["baselines"]
    for name in F.FINAL_GRIDS:
        test_regions = name.endswith("chr8_chr9")
        for model in ("region_mean", "type_mean"):
            assert out[model]["grids"][name]["role"] == ("oracle" if test_regions else "competitor")
        typed = out["type_mean"]["grids"][name]["strata"]
        assert typed["combined"]["status"] == "partial"
        assert typed["combined"]["n_units"] == 3 and typed["combined"]["n_excluded_units"] == 5
        assert typed["seen"]["n_units"] == 3 and typed["seen"]["n_excluded_units"] == 1
        assert typed["heldout"]["status"] == "unavailable"
        knn = out["rna_knn"]["grids"][name]
        assert knn["role"] == ("unavailable" if test_regions else "competitor")
        assert knn["strata"]["combined"]["status"] == ("unavailable" if test_regions else "available")
    json.dumps(out, allow_nan=False)


def test_fitted_baselines_reject_wrong_unit_and_region_identity():
    fold, *_ = final_fold()
    fitted = F.fit_baselines(fold)
    for key in ("train_unit_ids", "validation_unit_ids", "region_ids"):
        wrong = copy.deepcopy(fitted)
        wrong["rna_knn"][key] = wrong["rna_knn"][key][::-1]
        with pytest.raises(ValueError, match="do not match"):
            F.score_final_baselines(fold, wrong)


@pytest.mark.parametrize("change", [lambda p: p[:, :-1], lambda p: p + np.nan, lambda p: p + 2])
def test_predictions_reject_shape_nonfinite_and_nonprobability_inputs(change):
    fold, _, fractions = final_fold()
    with pytest.raises(ValueError):
        F.score_predictions(fold, change(prediction_layout(fold, fractions)))


def test_empty_test_pool_and_empty_variable_regions_have_unavailable_statuses():
    fold, _, fractions = final_fold(["chr1", "chr8", "chr16"])
    out = F.score_predictions(fold, prediction_layout(fold, fractions))
    for grid in out["grids"].values():
        assert grid["strata"]["combined"]["metrics"]["variable"]["status"] == "unavailable"
    fold["metacells"].obs.loc[fold["metacells"].obs["split"].eq("test"), "split"] = "excluded"
    out = F.score_predictions(fold, np.empty((0, 2)))
    assert all(s["status"] == "unavailable" for g in out["grids"].values() for s in g["strata"].values())
    json.dumps(out, allow_nan=False)


def test_empty_region_grids_do_not_call_metric_reductions():
    fold, _, fractions = final_fold(["chr16"])
    out = F.score_predictions(fold, prediction_layout(fold, fractions))
    assert all(s["status"] == "unavailable" and s["n_regions"] == 0
               for g in out["grids"].values() for s in g["strata"].values())
    fitted = F.fit_baselines(fold)
    assert fitted["rna_knn"]["status"] == "unavailable"
    json.dumps(F.score_final_baselines(fold, fitted), allow_nan=False)


def test_constant_targets_and_singleton_ceilings_serialize_without_nan():
    fold, atac, fractions = final_fold(singleton_test=True)
    out = F.score_predictions(fold, prediction_layout(fold, fractions), cells_atac=G.cell_atac(fold, atac))
    for grid in out["grids"].values():
        assert grid["strata"]["combined"]["ceilings"]["status"] == "unavailable"
        assert grid["strata"]["combined"]["ceilings"]["n_skipped_units"] == 8
    fold, _, fractions = final_fold()
    X = fold["metacells"].X.toarray()
    X[8:16] = 2
    fold["metacells"].X = type(fold["metacells"].X)(X)
    out = F.score_predictions(fold, prediction_layout(fold, fractions))
    for grid in out["grids"].values():
        assert grid["strata"]["combined"]["metrics"]["all"]["pearson_mean"] is None
    json.dumps(out, allow_nan=False)


def test_ceiling_cache_reuses_identical_pools_but_keeps_supported_type_subset_separate(monkeypatch):
    fold, atac, fractions = final_fold()
    fold["metacells"].obs.loc["mc8", "cell_type"] = "unsupported-seen-type"
    aligned = G.cell_atac(fold, atac)
    pred = prediction_layout(fold, fractions)
    fitted = F.fit_baselines(fold)
    expected = F.score_predictions(fold, pred, cells_atac=aligned)
    expected_baselines = F.score_final_baselines(fold, fitted, cells_atac=aligned)
    calls = []
    original = M.ceilings

    def record(obs, units, *args, **kwargs):
        calls.append((obs.shape[1], tuple(units.index)))
        return original(obs, units, *args, **kwargs)

    monkeypatch.setattr(M, "ceilings", record)
    cache = {}
    assert F.score_predictions(fold, pred, cells_atac=aligned, ceiling_cache=cache) == expected
    assert len(calls) == 6  # Two region grids, each with combined, seen and held-out pools.
    assert F.score_predictions(fold, pred, cells_atac=aligned, ceiling_cache=cache) == expected
    assert len(calls) == 6
    assert F.score_final_baselines(fold, fitted, cells_atac=aligned, ceiling_cache=cache) == expected_baselines
    assert len(calls) == 8  # Only type_mean's three supported units add one pool per grid.
    assert calls[-2][1] == calls[-1][1] == ("mc9", "mc10", "mc11")
    assert F.score_final_baselines(fold, fitted, cells_atac=aligned, ceiling_cache=cache) == expected_baselines
    assert len(calls) == 8
