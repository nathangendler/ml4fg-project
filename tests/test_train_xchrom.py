import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from ml4fg import train_xchrom as tx


def metacells():
    mc = ad.AnnData(sp.csr_matrix(np.array([[2, 0], [1, 1], [0, 3]], np.float32)))
    mc.obs = pd.DataFrame({"n_cells": [2, 4, 3], "rna_total": [1e4, 2e4, 5e3]}, index=["a", "b", "c"])
    mc.obsm["X_pca"] = np.array([[1.0, 10.0], [3.0, 30.0], [9.0, -5.0]])
    mc.obsm["tf_counts"] = np.array([[0.0, 1.0], [2.0, 0.0], [0.0, 0.0]])
    return mc


def test_rna_input_is_zscored_with_training_metacells_only():
    x = tx.cell_inputs(metacells(), "rna", np.array([True, True, False]))
    np.testing.assert_allclose(x, [[-1, -1], [1, 1], [7, -2.5]], rtol=1e-6)


def test_tf_input_is_log1p_cp10k():
    x = tx.cell_inputs(metacells(), "tf", np.array([True, True, False]))
    np.testing.assert_allclose(x, np.log1p([[0, 1], [1, 0], [0, 0]]), rtol=1e-6)


def test_targets_are_fraction_of_member_cells_open():
    np.testing.assert_allclose(tx.targets(metacells(), np.array([0, 2]), np.array([1, 0])), [[0, 1], [1, 0]])


def test_train_returns_the_best_validation_model():
    rng = np.random.default_rng(0)
    seqs = np.eye(4, dtype=np.uint8)[rng.integers(0, 4, (16, 1344))]
    y = rng.random((6, 16)).astype(np.float32)
    cells = rng.standard_normal((6, 30)).astype(np.float32)
    model = tx.build(30)
    model, history = tx.train(model, seqs, y, cells, (seqs[:8], y[:3, :8], cells[:3]), torch.device("cpu"),
                              max_epochs=3, patience=1, batch=8, log=lambda h: None)
    assert 1 <= len(history) <= 3
    logits = torch.from_numpy(tx.predict_logits(model, seqs[:8], cells[:3], torch.device("cpu")))
    best = min(h["val_bce"] for h in history)
    assert tx.bce_loss(logits, torch.from_numpy(y[:3, :8])).item() == pytest.approx(best, rel=1e-5)
