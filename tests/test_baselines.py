import numpy as np

from ml4fg import baselines as B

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
