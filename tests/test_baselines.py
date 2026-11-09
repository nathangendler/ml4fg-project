import numpy as np
import pytest

from conftest import build_fold
from ml4fg import baselines as B
from ml4fg import grid as G
from ml4fg import metrics as M

OBS_TRAIN = np.array([[0.0, 1.0], [0.2, 0.6], [0.4, 0.2], [1.0, 0.0]])
TRAIN_TYPES = ["A", "A", "B", "C"]


def test_region_mean_weights_metacells_equally():
    assert np.allclose(B.region_mean(OBS_TRAIN, 3), [[0.4, 0.45]] * 3)


def test_type_mean_seen_types_only():
    out = B.type_mean(OBS_TRAIN, TRAIN_TYPES, ["B", "A", "Z"])
    assert np.allclose(out[:2], [[0.4, 0.2], [0.1, 0.8]])
    assert np.isnan(out[2]).all()


def test_rna_knn_averages_nearest_training_metacells():
    pcs_train = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [9.0, 0.0]])
    order = B.knn_order(pcs_train, np.array([[0.9, 0.0], [8.0, 0.0]]))
    assert order[:, :2].tolist() == [[1, 0], [3, 2]]
    assert np.allclose(B.rna_knn(OBS_TRAIN, order, 1), [[0.2, 0.6], [1.0, 0.0]])
    assert np.allclose(B.rna_knn(OBS_TRAIN, order, 2), [[0.1, 0.8], [0.7, 0.1]])


def baseline_fold():
    rng = np.random.default_rng(5)
    rows = [{"split": s, "cell_type": t, "heldout": False} for s, t in
            [("train", "A"), ("train", "A"), ("train", "A"), ("train", "B"), ("train", "B"), ("val", "A"), ("val", "B"), ("val", "A")]]
    sizes = [2, 4, 6, 3, 5, 4, 3, 2]
    profiles = [(rng.uniform(size=(n, 20)) < rng.uniform(0.1, 0.9, 20)).astype(np.uint8) for n in sizes]
    pcs = np.array([[0, 0], [1, 0], [2, 0], [10, 0], [11, 0], [0.9, 0], [10.2, 0], [5, 0]])
    fold, atac = build_fold(rows, profiles, ["chr1"] * 10 + ["chr16"] * 10, pcs=pcs)
    frac = np.vstack([p.mean(0) for p in profiles])
    return fold, atac, frac, rows, pcs


def assert_same(a, b):
    assert a.keys() == b.keys()
    for s in a:
        assert a[s] == pytest.approx(b[s], nan_ok=True)


def mean_region_pearson(pred, obs):
    r = []
    for j in range(obs.shape[1]):
        if np.ptp(obs[:, j]) == 0:
            continue
        r.append(np.corrcoef(pred[:, j], obs[:, j])[0, 1] if np.ptp(pred[:, j]) > 0 else 0.0)
    return np.mean(r)


def test_baselines_use_training_metacells_only():
    assert G.GRID == {"val_metacells_x_train_chroms": ("val", "train"), "val_metacells_x_chr16": ("val", "val"), "train_metacells_x_chr16": ("train", "val")}
    fold, atac, frac, rows, pcs = baseline_fold()
    cells_atac = G.cell_atac(fold, atac)
    train = np.arange(5)
    types = np.array([r["cell_type"] for r in rows])
    for name, (unit_split, region_split) in G.GRID.items():
        cell = G.grid_cell(fold, name, cells_atac)
        units = np.where(np.array([r["split"] for r in rows]) == unit_split)[0]
        cols = np.array([region_split == "train"] * 10 + [region_split == "val"] * 10)
        assert cell.units.tolist() == units.tolist() and cell.regions.tolist() == cols.tolist()
        obs, obs_train = frac[units][:, cols], frac[train][:, cols]
        assert np.allclose(cell.obs, obs) and np.allclose(cell.obs_train, obs_train)
        assert cell.variable.tolist() == M.variable_regions(obs_train, fold["metacells"].obs.iloc[train]).tolist()
        out = B.score_baselines(fold, cell)
        role = "competitor" if region_split == "train" else "oracle"
        assert {m: d["role"] for m, d in out.items()} == {"region_mean": role, "type_mean": role} | (
            {"rna_knn": "competitor"} if name == "val_metacells_x_train_chroms" else {})
        mean = np.repeat(obs_train.mean(0, keepdims=True), len(units), 0)
        assert_same(out["region_mean"]["metrics"], M.evaluate(mean, obs, cell.unit_table, cell.variable))
        by_type = np.vstack([obs_train[types[train] == t].mean(0) for t in types[units]])
        assert_same(out["type_mean"]["metrics"], M.evaluate(by_type, obs, cell.unit_table, cell.variable))
    cell = G.grid_cell(fold, "val_metacells_x_train_chroms")
    knn = B.score_baselines(fold, cell)["rna_knn"]
    assert list(knn["k_curve"]) == ["1", "2", "3", "5"]
    d = ((pcs[5:, None] - pcs[None, :5]) ** 2).sum(-1)
    for k, value in knn["k_curve"].items():
        pred = cell.obs_train[np.argsort(d, 1, kind="stable")[:, : int(k)]].mean(1)
        assert value == pytest.approx(mean_region_pearson(pred, cell.obs))
    assert knn["k"] == int(max(knn["k_curve"], key=knn["k_curve"].get))
    nearest = np.argsort(d, 1, kind="stable")[:, : knn["k"]]
    assert_same(knn["metrics"], M.evaluate(cell.obs_train[nearest].mean(1), cell.obs, cell.unit_table, cell.variable))


def test_type_mean_scores_seen_type_units_only():
    fold, atac, *_ = baseline_fold()
    fold["metacells"].obs.loc["mc7", "cell_type"] = "Z"
    fold["cells"].loc[fold["cells"]["metacell"] == "mc7", "cell_type"] = "Z"
    out = B.score_baselines(fold, G.grid_cell(fold, "val_metacells_x_chr16"))
    assert out["type_mean"]["n_unseen_type_units"] == 1
    assert out["type_mean"]["metrics"]["all"]["n_units"] == 2 and out["region_mean"]["metrics"]["all"]["n_units"] == 3
