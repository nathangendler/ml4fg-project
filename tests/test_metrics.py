import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

from conftest import build_fold
from ml4fg import grid as G
from ml4fg import metrics as M
from ml4fg.folds import fraction_open


def units_table(types, heldout, n_cells):
    return pd.DataFrame({"cell_type": types, "heldout": heldout, "n_cells": n_cells})


def test_score_hand_built_with_constant_region():
    obs = np.array([[0.0, 0.5, 0.1, 0.2], [0.5, 0.5, 0.2, 0.4], [1.0, 0.5, 0.3, 0.1]])
    pred = np.array([[0.1, 0.9, 0.1, 0.4], [0.2, 0.1, 0.2, 0.2], [0.3, 0.3, 0.3, 0.6]])
    m = M.score(pred, obs)
    assert (m["n_units"], m["n_regions"], m["n_constant"]) == (3, 3, 1)
    r3 = np.corrcoef(pred[:, 3], obs[:, 3])[0, 1]
    assert m["pearson_mean"] == pytest.approx((2 + r3) / 3)
    assert m["pearson_median"] == pytest.approx(1.0)
    assert np.isclose(M.roc_pr_cols(pred[:, :1], obs[:, :1], 1 - obs[:, :1])[0][0], 17 / 18)


def test_constant_prediction_scores_zero_pearson_and_half_auroc():
    obs = np.array([[0.0, 0.2], [0.5, 0.1], [1.0, 0.4]])
    m = M.score(np.full(obs.shape, 0.3), obs)
    assert (m["pearson_mean"], m["auroc_mean"], m["n_constant_pred"]) == (0.0, 0.5, 2)
    assert m["auprc_mean"] == pytest.approx(np.mean(obs.mean(0)))


def test_bce_of_one_half_is_log_two():
    obs = np.array([[0.0, 1.0], [0.3, 0.6]])
    assert M.score(np.full(obs.shape, 0.5), obs)["bce"] == pytest.approx(np.log(2))


def test_auroc_auprc_match_sklearn_on_member_cells_with_equal_metacell_weight():
    rng = np.random.default_rng(0)
    n_cells = rng.integers(1, 8, size=12)
    labels = [rng.integers(0, 2, size=(n, 5)) for n in n_cells]
    obs = np.vstack([l.mean(0) for l in labels])
    pred = np.round(rng.uniform(size=obs.shape), 1)
    auroc, auprc = M.roc_pr_cols(pred, obs, 1 - obs)
    for j in range(5):
        y = np.concatenate([l[:, j] for l in labels])
        s = np.concatenate([np.full(n, pred[i, j]) for i, n in enumerate(n_cells)])
        w = np.concatenate([np.full(n, 1 / n) for n in n_cells])
        assert auroc[j] == pytest.approx(roc_auc_score(y, s, sample_weight=w))
        assert auprc[j] == pytest.approx(average_precision_score(y, s, sample_weight=w))
    pa, pp = M.score(pred, obs)["pooled_auroc"], M.score(pred, obs)["pooled_auprc"]
    y = np.concatenate([l.ravel() for l in labels])
    s = np.concatenate([np.repeat(pred[i][None], n, 0).ravel() for i, n in enumerate(n_cells)])
    w = np.concatenate([np.full(n * 5, 1 / n) for n in n_cells])
    assert (pa, pp) == (pytest.approx(roc_auc_score(y, s, sample_weight=w)), pytest.approx(average_precision_score(y, s, sample_weight=w)))


def test_contrast_uses_cell_weighted_means():
    obs = np.array([[1.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.5, 0.0]])
    n = np.array([3, 1, 1, 1])
    heldout = np.array([True, True, False, False])
    assert np.allclose(M.lineage_diff(obs, n, heldout), [0.75, -0.75, 0.5])
    pred = np.array([[0.9, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.1], [0.1, 0.9, 0.1]])
    assert M.contrast(pred, obs, n, heldout) == pytest.approx(np.corrcoef([0.8, -0.8, 0.4], [0.75, -0.75, 0.5])[0, 1])


def test_assign_halves_deals_whole_metacells_of_each_type():
    types = np.array(["A"] * 4 + ["B"] * 3 + ["C"])
    h = M.assign_halves(types)
    assert h.shape == (20, 8)
    assert (h[:, :4].sum(1) == 2).all()
    assert np.isin(h[:, 4:7].sum(1), [1, 2]).all()
    assert len({tuple(r) for r in h}) > 1
    assert (M.assign_halves(types) == h).all()


def toy_fold(seed=0, n_regions=60, cells_per_unit=(4, 6, 5, 3, 7, 4, 6, 5, 2, 8)):
    """Units 0-3 held out (two types), 4-9 seen (three types); member cells with 0/1 labels."""
    rng = np.random.default_rng(seed)
    types = ["L1", "L1", "L2", "L2", "S1", "S1", "S2", "S2", "S3", "S3"]
    heldout = np.array([t.startswith("L") for t in types])
    p = rng.beta(0.5, 2, size=(len(types), n_regions))
    p[heldout, :10] = np.clip(p[heldout, :10] + 0.5, 0, 1)
    cell_unit = np.repeat(np.arange(len(types)), cells_per_unit)
    cells = (rng.uniform(size=(len(cell_unit), n_regions)) < p[cell_unit]).astype(float)
    obs = np.vstack([cells[cell_unit == u].mean(0) for u in range(len(types))])
    barcodes = np.array([f"cell{i}" for i in range(len(cell_unit))])
    return obs, units_table(types, heldout, np.array(cells_per_unit)), cells, cell_unit, barcodes


def test_selection_ignores_the_scoring_half():
    obs, units, *_ = toy_fold()
    halves = M.assign_halves(units["cell_type"])
    pairs = M.crossfit_pairs(obs, units, halves, n_select=10)
    for i, (sel, scored) in enumerate(pairs):
        changed = obs.copy()
        changed[scored] = np.random.default_rng(i).uniform(size=changed[scored].shape)
        assert (M.crossfit_pairs(changed, units, halves, 10)[i][0] == sel).all()


def test_perfect_prediction_scores_one_on_differential_set():
    obs, units, *_ = toy_fold()
    out = M.evaluate(obs, obs, units, variable=np.arange(60) < 6, n_select=10)
    assert set(out) == {"all", "variable", "differential"}
    d = out["differential"]
    assert (d["contrast"], d["pearson_mean"], d["n_pairs"], d["n_regions"]) == (pytest.approx(1.0), pytest.approx(1.0), 40, pytest.approx(10.0, abs=1))
    assert out["all"]["contrast"] == pytest.approx(1.0)


def test_evaluate_without_heldout_units_has_no_contrast():
    obs, units, *_ = toy_fold()
    seen = ~units["heldout"].to_numpy()
    out = M.evaluate(obs[seen], obs[seen], units[seen])
    assert set(out) == {"all"} and "contrast" not in out["all"]


def test_variable_regions_top_fraction_of_type_mean_variance():
    obs = np.array([[0.0, 0.1, 0.5, 0.2] * 5, [1.0, 0.2, 0.5, 0.3] * 5, [1.0, 0.2, 0.5, 0.3] * 5])
    units = units_table(["A", "B", "B"], False, [1, 1, 1])
    v = M.variable_regions(obs, units)
    assert v.sum() == 2 and v[[0, 4]].all()


def test_variable_regions_weights_type_means_by_cells():
    obs = np.array([[1.0, 0.6], [0.0, 0.6], [0.0, 0.0]])
    units = units_table(["A", "A", "B"], False, [3, 1, 1])
    assert M.variable_regions(obs, units, fraction=0.5).tolist() == [True, False]


def test_ceiling_is_one_when_member_cells_agree():
    """Even sizes, so both halves weight every unit equally in the cell-weighted contrast."""
    rng = np.random.default_rng(0)
    types = ["L", "L", "S", "S", "S"]
    profiles = (rng.uniform(size=(5, 30)) < 0.4).astype(float)
    cell_unit = np.repeat(np.arange(5), [2, 4, 4, 6, 2])
    out = M.ceilings(profiles, units_table(types, np.array([1, 1, 0, 0, 0], bool), [2, 4, 4, 6, 2]), profiles[cell_unit], cell_unit, n_select=8)
    assert out["all"]["pearson_ceiling_mean"] == pytest.approx(1.0)
    assert out["all"]["contrast_ceiling"] == pytest.approx(1.0)
    assert out["all"]["n_skipped_units"] == 0


def test_ceiling_skips_metacells_under_two_cells_and_counts_them():
    obs, units, cells, cell_unit, _ = toy_fold(cells_per_unit=(1, 6, 5, 3, 7, 1, 6, 5, 2, 8))
    Y1, Y2, n1, n2, ok = M.half_split(sp.csr_matrix(cells), cell_unit, len(units), seed=100)
    assert ok.tolist() == [False, True, True, True, True, False, True, True, True, True]
    assert n1.tolist() == [0, 3, 2, 1, 3, 0, 3, 2, 1, 4] and n2.tolist() == [0, 3, 3, 2, 4, 0, 3, 3, 1, 4]
    assert np.isnan(Y1[0]).all() and not np.isnan(Y1[ok]).any()
    out = M.ceilings(obs, units, cells, cell_unit, n_select=10)
    assert out["all"]["n_skipped_units"] == 2 and out["differential"]["n_skipped_units"] == 2
    full = M.ceilings(obs, units, cells, cell_unit, seeds=(100,), n_select=10)["all"]
    r = M.corr_cols(Y1[ok][:, ~M._constant(obs)], Y2[ok][:, ~M._constant(obs)], np.nan)
    ceil = np.sqrt(np.maximum(0, 2 * r / (1 + r)))
    assert full["pearson_ceiling_median"] == pytest.approx(np.nanmedian(ceil))
    assert full["n_undefined"] == int(np.isnan(ceil).sum())


def test_ceiling_oracle_is_own_fraction():
    obs, units, cells, cell_unit, _ = toy_fold()
    out = M.ceilings(obs, units, cells, cell_unit, seeds=(100,), n_select=10)
    assert out["all"]["oracle_auroc_mean"] == M.score(obs, obs)["auroc_mean"]
    assert out["differential"]["oracle_auroc_median"] == M.evaluate(obs, obs, units, n_select=10)["differential"]["auroc_median"]


def test_bootstrap_point_matches_crossfit_contrast():
    obs, units, *_ = toy_fold()
    rng = np.random.default_rng(3)
    a = np.clip(obs + rng.normal(0, 0.2, obs.shape), 0, 1)
    b = rng.uniform(size=obs.shape)
    halves = M.assign_halves(units["cell_type"])
    out = M.paired_bootstrap(a, b, obs, units, halves, n_boot=50, n_select=10)
    assert out["a"]["estimate"] == pytest.approx(M.crossfit(a, obs, units, halves, 10)["contrast"])
    assert out["b"]["estimate"] == pytest.approx(M.crossfit(b, obs, units, halves, 10)["contrast"])
    assert out["diff"]["estimate"] == pytest.approx(out["a"]["estimate"] - out["b"]["estimate"])
    assert out["diff"]["lo"] <= out["diff"]["estimate"] <= out["diff"]["hi"] and out["diff"]["lo"] > 0
    assert out == M.paired_bootstrap(a, b, obs, units, halves, n_boot=50, n_select=10)


def test_bootstrap_of_identical_and_perfect_models():
    obs, units, *_ = toy_fold()
    out = M.paired_bootstrap(obs, obs, obs, units, n_boot=20, n_select=10)
    assert (out["a"]["lo"], out["a"]["hi"]) == (pytest.approx(1.0), pytest.approx(1.0))
    assert (out["diff"]["estimate"], out["diff"]["lo"], out["diff"]["hi"]) == (0.0, 0.0, 0.0)
    assert out["n_boot"] == 20


def test_bootstrap_copy_keeps_its_metacells_half():
    obs, units, *_ = toy_fold()
    halves = M.assign_halves(units["cell_type"])
    n, held = units["n_cells"].to_numpy(float), units["heldout"].to_numpy()
    c = np.ones(len(units))
    c[0], c[1] = 2, 0
    twice = np.vstack([obs, obs[:1]])
    units2 = pd.concat([units, units.iloc[:1]], ignore_index=True)
    keep = np.r_[True, False, np.ones(len(units) - 2, bool), True]
    halves2 = np.hstack([halves, halves[:, :1]])[:, keep]
    pred = np.random.default_rng(0).uniform(size=obs.shape)
    via_weights = M._crossfit_contrast([obs, pred], n, held, halves, c, np.arange(60), 10)[0]
    pred2 = np.vstack([pred, pred[:1]])[keep]
    via_copies = M._crossfit_contrast([twice[keep], pred2], units2["n_cells"].to_numpy(float)[keep], units2["heldout"].to_numpy()[keep], halves2, np.ones(keep.sum()), np.arange(60), 10)[0]
    assert via_weights == pytest.approx(via_copies)


def test_preregistered_constants_and_first_assignments():
    assert M.ASSIGNMENT_SEEDS == tuple(range(20)) and M.HALF_SPLIT_SEEDS == tuple(range(100, 120))
    assert (M.N_SELECT, M.N_BOOT, M.BOOT_SEED, M.VARIABLE_FRACTION) == (2000, 10_000, 0, 0.1)
    assert M.assign_halves(["B", "A", "A", "B", "C", "A", "B"])[:3].tolist() == [
        [0, 1, 0, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0, 1], [0, 1, 0, 1, 0, 0, 0]]


def test_per_region_metrics_ignore_cell_counts():
    obs = np.array([[0.0], [0.5], [1.0]])
    pred = np.array([[0.2], [0.1], [0.9]])
    m = M.evaluate(pred, obs, units_table(["A", "B", "C"], False, [1, 10, 100]))["all"]
    assert m["pearson_mean"] == pytest.approx(0.35 / np.sqrt(0.19), rel=1e-6)
    assert (m["auroc_mean"], m["auprc_mean"]) == (pytest.approx(13 / 18), pytest.approx(5 / 6))


def test_score_rejects_non_finite_predictions():
    with pytest.raises(AssertionError):
        M.score(np.array([[0.1], [np.nan]]), np.array([[0.0], [1.0]]))


def signed_fold():
    """Every unit of a stratum has the same cells, so each half sees lineage minus seen of
    [+0.75, -1, +0.25, -0.25, +0.5, 0]."""
    lineage = np.array([[1, 0, 1, 0, 1, 1], [1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 1], [1, 0, 0, 0, 0, 0]])
    seen = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1], [0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
    rows = [{"split": "test", "cell_type": t, "heldout": t[0] == "L"} for t in ["L1", "L1", "L2", "L2", "S1", "S1", "S2", "S2", "S3"]]
    return build_fold(rows, [lineage if r["heldout"] else seen for r in rows], ["chr8"] * 6)


def test_selection_takes_largest_absolute_difference_and_halves_share_no_barcodes():
    fold, atac = signed_fold()
    mc = fold["metacells"]
    obs = fraction_open(mc).toarray()
    assert np.allclose(M.lineage_diff(obs, mc.obs["n_cells"], mc.obs["heldout"].to_numpy()), [0.75, -1, 0.25, -0.25, 0.5, 0])
    pairs = M.crossfit_pairs(obs, mc.obs, M.assign_halves(mc.obs["cell_type"]), n_select=3)
    unit = G.cell_units(fold, np.arange(mc.n_obs))
    barcodes = fold["cells"].index.to_numpy()
    assert len(pairs) == 40
    for sel, scored in pairs:
        assert sel.tolist() == [1, 0, 4]
        pick_bc = set(barcodes[np.isin(unit, np.where(~scored)[0])])
        score_bc = set(barcodes[np.isin(unit, np.where(scored)[0])])
        assert pick_bc and score_bc and not pick_bc & score_bc
        assert pick_bc | score_bc == set(barcodes)


class FixedRng:
    """Stands in for numpy's Generator: returns preset stratum draws and region resamples (one per replicate,
    or the same one every time), and fails on any other call."""

    def __init__(self, draws, ridx):
        self.draws = list(draws)
        self.ridx = [np.asarray(r) for r in ridx] if isinstance(ridx, list) else np.asarray(ridx)

    def choice(self, a, size):
        a = np.asarray(a)
        assert a.ndim == 1 and size == len(a)
        return a[self.draws.pop(0)]

    def integers(self, low, high, size):
        r = self.ridx.pop(0) if isinstance(self.ridx, list) else self.ridx
        assert (low, high, size) == (0, len(r), len(r))
        return r


def test_bootstrap_replicate_equals_crossfit_on_explicit_copies():
    obs, units, *_ = toy_fold()
    rng = np.random.default_rng(3)
    a = np.clip(obs + rng.normal(0, 0.2, obs.shape), 0, 1)
    b = np.clip(obs + rng.normal(0, 0.4, obs.shape), 0, 1)
    halves = M.assign_halves(units["cell_type"])
    held, seen = np.where(units["heldout"])[0], np.where(~units["heldout"])[0]
    draws = [np.array([0, 0, 3, 1]), np.array([5, 5, 5, 0, 2, 1])]
    ridx = rng.integers(0, 60, 60)
    out = M.paired_bootstrap(a, b, obs, units, halves, n_boot=1, n_select=10, rng=FixedRng(draws, ridx))
    idx = np.r_[held[draws[0]], seen[draws[1]]]
    copies = units.iloc[idx].reset_index(drop=True)
    want = [M.crossfit(p[idx][:, ridx], obs[idx][:, ridx], copies, halves[:, idx], 10)["contrast"] for p in (a, b)]
    assert out["a"]["lo"] == pytest.approx(want[0]) and out["b"]["lo"] == pytest.approx(want[1])
    assert out["diff"]["lo"] == out["diff"]["hi"] == pytest.approx(want[0] - want[1])
    assert out["a"]["descriptive_only"] and "descriptive_only" not in out["diff"]


def independent_ceiling(obs, units, cells, cell_unit, seeds, pairs=None):
    """Ceilings recomputed with numpy only: weighted half means written out, r averaged over splits."""
    held = units["heldout"].to_numpy()
    groups = [(np.ones(len(units), bool), np.where(obs.max(0) > obs.min(0))[0])] if pairs is None else [
        (s, sel[obs[s][:, sel].max(0) > obs[s][:, sel].min(0)]) for sel, s in pairs]
    results = []
    for mask, cols in groups:
        r_region, r_contrast = [], []
        for seed in seeds:
            Y1, Y2, n1, n2, ok = M.half_split(sp.csr_matrix(cells), cell_unit, len(units), seed)
            k = mask & ok
            a, b = Y1[k][:, cols], Y2[k][:, cols]
            r = np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] if a[:, j].std() > 0 and b[:, j].std() > 0 else np.nan for j in range(len(cols))])
            r_region.append(r)
            h = held[k]
            d1 = np.average(a[h], 0, n1[k][h]) - np.average(a[~h], 0, n1[k][~h])
            d2 = np.average(b[h], 0, n2[k][h]) - np.average(b[~h], 0, n2[k][~h])
            r_contrast.append(np.corrcoef(d1, d2)[0, 1])
        R = np.vstack(r_region)
        rr = np.full(R.shape[1], np.nan)
        some = ~np.isnan(R).all(0)
        rr[some] = np.nanmean(R[:, some], 0)
        c = np.sqrt(np.maximum(0, 2 * rr / (1 + rr)))
        every = c[~np.isnan(R).any(0)]
        rc = np.mean(r_contrast)
        results.append((np.nanmean(c), np.nanmedian(c), np.sqrt(max(0, 2 * rc / (1 + rc))), rc, every.mean(), np.median(every)))
    return np.mean(results, 0)


def test_contrast_and_pearson_ceilings_match_independent_computation_with_unequal_halves():
    obs, units, cells, cell_unit, _ = toy_fold(seed=1, cells_per_unit=(2, 3, 2, 3, 3, 2, 3, 2, 3, 3))
    seeds = (100, 101, 102)
    out = M.ceilings(obs, units, cells, cell_unit, seeds=seeds, n_select=10)["all"]
    mean, median, contrast_ceiling, rc, every_mean, every_median = independent_ceiling(obs, units, cells, cell_unit, seeds)
    assert 0.35 < rc < 0.65
    assert (out["pearson_ceiling_every_split_mean"], out["pearson_ceiling_every_split_median"]) == (pytest.approx(every_mean), pytest.approx(every_median))
    assert out["n_defined_every_split"] < out["n_regions"]
    assert out["contrast_ceiling"] == pytest.approx(contrast_ceiling)
    assert (out["pearson_ceiling_mean"], out["pearson_ceiling_median"]) == (pytest.approx(mean), pytest.approx(median))


def test_differential_ceiling_skips_singletons_in_the_scoring_half():
    obs, units, cells, cell_unit, _ = toy_fold(cells_per_unit=(1, 6, 5, 3, 7, 1, 6, 5, 1, 8))
    seeds = (100, 101)
    halves = M.assign_halves(units["cell_type"])
    out = M.ceilings(obs, units, cells, cell_unit, halves=halves, seeds=seeds, n_select=10)["differential"]
    pairs = [p for p in M.crossfit_pairs(obs, units, halves, 10) if p is not None]
    assert any((units["n_cells"].to_numpy()[s] < 2).any() for _, s in pairs)
    mean, median, contrast_ceiling, *_ = independent_ceiling(obs, units, cells, cell_unit, seeds, pairs)
    assert (out["pearson_ceiling_mean"], out["pearson_ceiling_median"], out["contrast_ceiling"]) == (
        pytest.approx(mean), pytest.approx(median), pytest.approx(contrast_ceiling))
    assert out["n_skipped_units"] == 3


def test_ceiling_scores_the_same_regions_as_the_metric():
    """The last region is half open in every metacell, so it is constant across units while halves vary."""
    obs, units, cells, cell_unit, _ = toy_fold(cells_per_unit=(4, 6, 4, 2, 6, 4, 6, 4, 2, 8))
    flat = np.concatenate([np.arange((cell_unit == u).sum()) % 2 for u in range(len(units))]).astype(float)
    cells = np.hstack([cells, flat[:, None]])
    obs = np.vstack([cells[cell_unit == u].mean(0) for u in range(len(units))])
    assert (obs[:, -1] == 0.5).all()
    ceil = M.ceilings(obs, units, cells, cell_unit, seeds=(100,), n_select=100)
    metric = M.evaluate(obs, obs, units, n_select=100)
    assert ceil["all"]["n_regions"] == metric["all"]["n_regions"]
    assert ceil["differential"]["n_regions"] == pytest.approx(metric["differential"]["n_regions"])
    assert ceil["all"]["n_defined_every_split"] <= ceil["all"]["n_regions"]


def test_seed_average_uses_probabilities_and_shared_seeds():
    logits = {"main": {0: np.array([0.0, 2.0]), 1: np.array([2.0, 2.0]), 2: np.array([9.0, 9.0])}, "adaln": {0: np.array([0.0, 0.0]), 1: np.array([0.0, 0.0])}}
    avg = M.seed_average(logits)
    s2 = 1 / (1 + np.exp(-2.0))
    assert np.allclose(avg["main"], [(0.5 + s2) / 2, s2]) and np.allclose(avg["adaln"], [0.5, 0.5])


def test_win_rules():
    assert M.fold_win({"diff": {"lo": 0.001}}) and not M.fold_win({"diff": {"lo": 0.0}})
    assert M.overall_claim([True, True, False]) and not M.overall_claim([True, False, False])
    with pytest.raises(AssertionError):
        M.overall_claim([True, True])


def test_differential_metrics_are_unweighted_scores_of_the_scoring_half():
    obs, units, *_ = toy_fold(cells_per_unit=(2, 30, 5, 3, 40, 4, 6, 50, 2, 8))
    pred = np.clip(obs + np.random.default_rng(2).normal(0, 0.2, obs.shape), 0, 1)
    halves = M.assign_halves(units["cell_type"])
    got = M.crossfit(pred, obs, units, halves, 10)
    per_pair = [M.score(pred[s][:, sel], obs[s][:, sel]) for sel, s in M.crossfit_pairs(obs, units, halves, 10)]
    for k in ("pearson_mean", "auroc_mean", "auprc_median", "pooled_auroc", "bce"):
        assert got[k] == pytest.approx(np.mean([p[k] for p in per_pair]))


def test_bootstrap_interval_is_percentiles_of_paired_replicate_differences():
    obs, units, *_ = toy_fold()
    rng = np.random.default_rng(7)
    a = np.clip(obs + rng.normal(0, 0.15, obs.shape), 0, 1)
    b = np.clip(obs + rng.normal(0, 0.3, obs.shape), 0, 1)
    halves = M.assign_halves(units["cell_type"])
    held, seen = np.where(units["heldout"])[0], np.where(~units["heldout"])[0]
    draws = [rng.integers(0, len(s), len(s)) for _ in range(4) for s in (held, seen)]
    ridx = [rng.integers(0, 60, 60) for _ in range(4)]
    out = M.paired_bootstrap(a, b, obs, units, halves, n_boot=4, n_select=10, rng=FixedRng(draws, ridx))
    reps = []
    for i in range(4):
        idx = np.r_[held[draws[2 * i]], seen[draws[2 * i + 1]]]
        copies = units.iloc[idx].reset_index(drop=True)
        reps.append([M.crossfit(p[idx][:, ridx[i]], obs[idx][:, ridx[i]], copies, halves[:, idx], 10)["contrast"] for p in (a, b)])
    reps = np.array(reps)
    paired = reps[:, 0] - reps[:, 1]
    assert not np.allclose(np.sort(reps[:, 0]) - np.sort(reps[:, 1]), np.sort(paired))
    assert (out["diff"]["lo"], out["diff"]["hi"]) == (pytest.approx(np.percentile(paired, 2.5)), pytest.approx(np.percentile(paired, 97.5)))
    assert (out["a"]["lo"], out["a"]["hi"]) == (pytest.approx(np.percentile(reps[:, 0], 2.5)), pytest.approx(np.percentile(reps[:, 0], 97.5)))


def test_roc_pr_cols_with_no_units_is_undefined():
    auroc, auprc = M.roc_pr_cols(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
    assert auroc.shape == auprc.shape == (3,) and np.isnan(auroc).all() and np.isnan(auprc).all()
