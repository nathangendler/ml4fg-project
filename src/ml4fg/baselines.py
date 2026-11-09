"""Steps 2.2 and 2.3 baselines. Each returns predicted fraction open, shape (units, regions)."""
import numpy as np

KNN_GRID = (1, 2, 3, 5, 10, 20, 30, 50)


def region_mean(obs_train, n_units):
    """Per-region mean over training metacells, each metacell weighted equally."""
    return np.repeat(np.asarray(obs_train, np.float64).mean(0, keepdims=True), n_units, 0)


def type_mean(obs_train, train_types, types):
    """Per-region mean over the training metacells of each unit's cell type; NaN rows for unseen types."""
    obs_train = np.asarray(obs_train, np.float64)
    train_types, types = np.asarray(train_types).astype(str), np.asarray(types).astype(str)
    out = np.full((len(types), obs_train.shape[1]), np.nan)
    for t in set(types) & set(train_types):
        out[types == t] = obs_train[train_types == t].mean(0)
    return out


def knn_order(pcs_train, pcs):
    """Training metacells sorted by Euclidean distance in the fold's RNA PCA space, nearest first."""
    d = ((np.asarray(pcs, np.float64)[:, None, :] - np.asarray(pcs_train, np.float64)[None]) ** 2).sum(-1)
    return np.argsort(d, axis=1, kind="stable")


def rna_knn(obs_train, order, k):
    """Mean accessibility of each unit's k nearest training metacells."""
    W = np.zeros(order.shape)
    np.put_along_axis(W, order[:, :k], 1.0 / k, 1)
    return W @ np.asarray(obs_train, np.float64)
