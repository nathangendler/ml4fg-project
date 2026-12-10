import time

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from ml4fg import train_xchrom as tx
from ml4fg.checkpoint import Checkpoints

CPU = torch.device("cpu")


def metacells():
    mc = ad.AnnData(sp.csr_matrix(np.array([[2, 0], [1, 1], [0, 3]], np.float32)))
    mc.obs = pd.DataFrame({"n_cells": [2, 4, 3], "rna_total": [1e4, 2e4, 5e3]}, index=["a", "b", "c"])
    mc.obsm["X_pca"] = np.array([[1.0, 10.0], [3.0, 30.0], [9.0, -5.0]])
    mc.obsm["tf_counts"] = np.array([[0.0, 1.0], [2.0, 0.0], [0.0, 0.0]])
    return mc


def one_hot(rng, r):
    return np.eye(4, dtype=np.uint8)[rng.integers(0, 4, (r, 1344))]


def test_rna_input_is_zscored_with_training_metacells_only():
    x = tx.cell_inputs(metacells(), "rna", np.array([True, True, False]))
    np.testing.assert_allclose(x, [[-1, -1], [1, 1], [7, -2.5]], rtol=1e-6)


def test_tf_input_is_log1p_cp10k():
    x = tx.cell_inputs(metacells(), "tf", np.array([True, True, False]))
    np.testing.assert_allclose(x, np.log1p([[0, 1], [1, 0], [0, 0]]), rtol=1e-6)


def toy_fold():
    """Metacell m has PC0 = m; region r's sequence has its first r + 1 positions set to A."""
    split = ["train", "val", "train", "val", "train", "test"]
    counts = np.arange(30, dtype=np.float32).reshape(6, 5) % 7
    mc = ad.AnnData(sp.csr_matrix(counts))
    mc.obs = pd.DataFrame({"split": split, "cell_type": ["t1", "t1", "t2", "t2", "t1", "t2"], "heldout": False, "n_cells": 10,
                           "rna_total": 1e4}, index=[f"mc{i}" for i in range(6)])
    mc.obsm["X_pca"] = np.stack([np.arange(6.0), [1.0, 5.0, 2.0, 7.0, 3.0, 0.0]], 1)
    regions = pd.DataFrame({"split": ["train", "val", "train", "test", "train"]})
    seqs = np.zeros((5, 1344, 4), np.uint8)
    for r in range(5):
        seqs[r, : r + 1, 0] = 1
    return {"metacells": mc, "regions": regions, "sequences": seqs}, counts / 10


def region_ids(seqs):
    return seqs[:, :, 0].sum(1) - 1


def test_gate_data_takes_training_and_validation_metacells_and_regions_in_order():
    fold, frac = toy_fold()
    d = tx.gate_data(fold, "rna", n_fit=2, seed=0)
    train_chroms = np.array([0, 2, 4])
    fit_ids = train_chroms[d["fit"]]
    assert len(fit_ids) == 2 and set(fit_ids) <= {0, 2, 4} and list(fit_ids) == sorted(fit_ids)
    seqs, y, cells = d["train"]
    np.testing.assert_array_equal(region_ids(seqs), fit_ids)
    np.testing.assert_allclose(y, frac[[0, 2, 4]][:, fit_ids], rtol=1e-6)
    pc0 = (np.arange(6.0) - 2.0) / np.std([0.0, 2.0, 4.0])
    np.testing.assert_allclose(cells[:, 0], pc0[[0, 2, 4]], rtol=1e-6)
    vseqs, vy, vcells = d["val"]
    np.testing.assert_array_equal(region_ids(vseqs), [1])
    np.testing.assert_allclose(vy, frac[[1, 3]][:, [1]], rtol=1e-6)
    np.testing.assert_allclose(vcells[:, 0], pc0[[1, 3]], rtol=1e-6)
    np.testing.assert_array_equal(region_ids(d["score_seqs"]), [0, 2, 4])
    np.testing.assert_allclose(d["score_cells"][:, 0], pc0[[1, 3]], rtol=1e-6)
    np.testing.assert_allclose(d["cell"].obs, frac[[1, 3]][:, [0, 2, 4]], rtol=1e-6)


class Bias(torch.nn.Module):
    """One shared logit for every (metacell, region)."""
    deviation = False

    def __init__(self):
        super().__init__()
        self.b = torch.nn.Parameter(torch.zeros(()))

    def forward(self, seq, cells):
        return self.b.expand(len(cells), len(seq))


def test_train_keeps_the_best_validation_state_and_the_last_epoch_model():
    """Training targets near 0.1 and validation targets near 0.9: training BCE falls every epoch while validation
    BCE rises, so the best validation state is the first evaluation and the last epoch is the worst."""
    rng = np.random.default_rng(0)
    seqs, cells = one_hot(rng, 16), rng.standard_normal((6, 30)).astype(np.float32)
    y = (0.2 * rng.random((6, 16))).astype(np.float32)
    val = (seqs, 1 - y, cells)
    model = Bias()
    best_state, history, stopped_by = tx.train(model, seqs, y, cells, val, CPU, max_epochs=5, eval_every=2, batch=8, log=lambda h: None)
    assert [h["epoch"] for h in history] == [2, 4, 5] and stopped_by == "backstop"
    assert history[0]["train_bce"] > history[-1]["train_bce"] and history[0]["val_bce"] < history[-1]["val_bce"]

    def val_bce(state):
        model.load_state_dict(state)
        return tx.bce_loss(torch.from_numpy(tx.predict_logits(model, seqs, cells, CPU)), torch.from_numpy(val[1])).item()

    assert val_bce(model.state_dict()) == pytest.approx(history[-1]["val_bce"], rel=1e-6)
    assert val_bce(best_state) == pytest.approx(history[0]["val_bce"], rel=1e-6)


def test_train_stops_after_patience_evaluations_without_a_new_best():
    """Validation BCE rises at every evaluation after the first, so patience 2 stops at the third."""
    rng = np.random.default_rng(0)
    seqs, cells = one_hot(rng, 16), rng.standard_normal((6, 30)).astype(np.float32)
    y = (0.2 * rng.random((6, 16))).astype(np.float32)
    _, history, stopped_by = tx.train(Bias(), seqs, y, cells, (seqs, 1 - y, cells), CPU, max_epochs=10, patience=2, batch=8, log=lambda h: None)
    assert [h["epoch"] for h in history] == [1, 2, 3] and stopped_by == "patience"


def test_predict_logits_runs_a_training_model_in_eval_mode():
    rng = np.random.default_rng(2)
    seqs, cells = one_hot(rng, 4), rng.standard_normal((3, 30)).astype(np.float32)
    torch.manual_seed(0)
    model = tx.build(30).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    first = tx.predict_logits(model, seqs, cells, CPU)
    second = tx.predict_logits(model, seqs, cells, CPU)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    np.testing.assert_array_equal(first, second)
    with torch.no_grad():
        expected = model.eval()(torch.from_numpy(seqs).float(), torch.from_numpy(cells)).numpy()
    np.testing.assert_allclose(first, expected, rtol=1e-5, atol=1e-6)


def test_train_learns_a_cell_dependent_target_with_every_parameter():
    """Region r is open (0.9) in cells of its group and closed (0.05) elsewhere; regions r and 7 - r are in
    different groups, so the per-region mean predicts 0.475 everywhere and only cell-specific predictions beat it."""
    rng = np.random.default_rng(1)
    seqs = one_hot(rng, 8)
    group = np.arange(6) % 2
    cells = (rng.standard_normal((6, 30)) + 3 * group[:, None]).astype(np.float32)
    y = np.where(group[:, None] == np.arange(8)[None] % 2, 0.9, 0.05).astype(np.float32)
    torch.manual_seed(0)
    model = tx.build(30)
    init = {k: v.clone() for k, v in model.state_dict().items()}
    tx.train(model, seqs, y, cells, (seqs, y, cells), CPU, max_epochs=60, eval_every=60, batch=8, log=lambda h: None)
    pred = tx.predict(model, seqs, cells, CPU)
    q = np.clip(pred, 1e-7, 1 - 1e-7)
    bce = -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
    m = y.mean(0, keepdims=True)
    region_mean_bce = -(y * np.log(m) + (1 - y) * np.log(1 - m)).mean()
    assert bce < region_mean_bce - 0.1, (bce, region_mean_bce)
    moved = {k for k, v in model.state_dict().items() if v.dtype.is_floating_point and not torch.equal(v, init[k])}
    assert moved == {k for k, v in init.items() if v.dtype.is_floating_point}


def test_train_resumes_from_its_newest_epoch_checkpoint_and_matches_an_uninterrupted_run(tmp_path):
    """The run is cut after epoch 2 of 4. Augmentation, dropout and input noise draw from the torch RNG and the region
    order from the numpy generator, so both must come back from the checkpoint. The resumed model starts from another
    initialization, so only the checkpoint can make it match."""
    rng = np.random.default_rng(1)
    seqs, cells = one_hot(rng, 8), rng.standard_normal((6, 30)).astype(np.float32)
    y = (0.8 * rng.random((6, 8))).astype(np.float32)

    def fit(max_epochs, checkpoints=None, init=3):
        torch.manual_seed(init)
        model = tx.build(30)
        best, history, _ = tx.train(model, seqs, y, cells, (seqs, y, cells), CPU, max_epochs, batch=4, log=lambda h: None,
                                 checkpoints=checkpoints)
        return model, best, [(h["epoch"], h["train_bce"], h["val_bce"]) for h in history]

    full, full_best, full_history = fit(4)
    fit(2, Checkpoints(tmp_path))
    for _ in range(2):
        resumed, best, history = fit(4, Checkpoints(tmp_path), init=4)
        assert [h[0] for h in history] == [1, 2, 3, 4]
        np.testing.assert_allclose(np.array(history), np.array(full_history), rtol=0, atol=1e-5)
        for k, v in full.state_dict().items():
            torch.testing.assert_close(resumed.state_dict()[k], v, rtol=0, atol=1e-5)
            torch.testing.assert_close(best[k], full_best[k], rtol=0, atol=1e-5)


def test_train_stops_at_the_budget_and_a_resume_adds_to_the_hours_spent(tmp_path, monkeypatch):
    """A fake clock makes each epoch take one hour; the budget of 2 hours ends the run after epoch 2, and a resume
    with a budget of 3 hours runs one more epoch."""

    class Clock:
        now, time = 0, staticmethod(time.time)

        def monotonic(self):
            self.now += 3600
            return self.now

    monkeypatch.setattr(tx, "time", Clock())
    rng = np.random.default_rng(0)
    seqs, cells = one_hot(rng, 16), rng.standard_normal((6, 30)).astype(np.float32)
    y = (0.2 * rng.random((6, 16))).astype(np.float32)

    def fit(hours):
        return tx.train(Bias(), seqs, y, cells, (seqs, y, cells), CPU, max_epochs=10, batch=8, log=lambda h: None,
                        checkpoints=Checkpoints(tmp_path), max_hours=hours)

    _, history, stopped_by = fit(2)
    assert [h["epoch"] for h in history] == [1, 2] and stopped_by == "budget"
    _, history, stopped_by = fit(3)
    assert [h["epoch"] for h in history] == [1, 2, 3] and stopped_by == "budget"
    _, history, stopped_by = fit(3)
    assert len(history) == 3 and stopped_by == "budget"
