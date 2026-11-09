import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml4fg import folds as FL
from ml4fg import train as T
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.train_xchrom import cell_inputs, device

N_TF = 20
MODELS = {"cross_attention": CrossAttnModel, "adaln": AdaLNModel}
needs_folds = pytest.mark.skipif(not (FL.fold_dir(3) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")


def synthetic_pairs(n_units=70, n_regions=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    seqs = F.one_hot(torch.randint(0, 4, (n_regions, 1344), generator=g), 4).to(torch.uint8)
    on = torch.rand(n_units, N_TF, generator=g) < 0.5
    expr = torch.log1p(torch.rand(n_units, N_TF, generator=g) * 50) * on
    y = torch.rand(n_units, n_regions, generator=g) * 0.5
    return T.Pairs(seqs, y, expr)


def test_stream_draws_every_index_once_per_n_and_never_repeats_within_a_batch():
    s = T.Stream(10, np.random.default_rng(0))
    draws = [s.take(4) for _ in range(50)]
    assert all(len(set(b)) == 4 for b in draws)
    flat = np.concatenate(draws)
    assert np.bincount(flat, minlength=10).tolist() == [20] * 10
    assert all(len(set(flat[i : i + 19])) == 10 for i in range(len(flat) - 18))


def test_warmup_cosine_schedule():
    f = T.warmup_cosine(100)
    assert [f(0), f(4), f(5)] == [0.2, 1.0, 1.0]
    assert f(52) == pytest.approx(0.5 * (1 + math.cos(math.pi * 47 / 95)))
    assert 0 < f(99) < 1e-3


@needs_folds
@pytest.mark.parametrize("k", [1, 2, 3])
def test_every_training_cell_type_appears_within_any_10_consecutive_batches(k):
    mc = FL.load_fold(k, sequences=False)["metacells"]
    types = mc.obs.loc[mc.obs["split"] == "train", "cell_type"].astype(str).to_numpy()
    draws = T.batches(1000, len(types), np.random.default_rng(0))
    units = [next(draws)[1] for _ in range(500)]
    assert all(len(u) == T.UNITS and len(set(u)) == T.UNITS for u in units)
    for i in range(len(units) - 9):
        assert set(types[np.concatenate(units[i : i + 10])]) == set(types)
    counts = np.bincount(np.concatenate(units), minlength=len(types))
    assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize("name", list(MODELS))
def test_stem_runs_once_per_region_per_batch(name):
    torch.manual_seed(0)
    model = MODELS[name](N_TF, n_layers=1)
    data, val = synthetic_pairs(), synthetic_pairs(n_units=5, n_regions=8, seed=1)
    calls = []
    model.stem.register_forward_hook(lambda m, inp, out: calls.append(inp[0].detach().clone()) if m.training else None)
    steps = 3
    T.train(model, data, val, steps * T.REGIONS * T.UNITS + 100, 10**9, log=lambda h: None)
    draws = T.batches(40, 70, np.random.default_rng(0))
    expected = [next(draws)[0] for _ in range(steps)]
    assert len(calls) == steps
    for seq, r in zip(calls, expected):
        assert len(set(r)) == T.REGIONS
        assert torch.equal(seq, data.seqs[torch.from_numpy(r)].float())


def test_pairs_cap_best_state_and_patience():
    torch.manual_seed(0)
    model = CrossAttnModel(N_TF, n_layers=1)
    data, val = synthetic_pairs(), synthetic_pairs(n_units=5, n_regions=8, seed=1)
    per_batch = T.REGIONS * T.UNITS
    best, history = T.train(model, data, val, 5 * per_batch + 7, 2 * per_batch, log=lambda h: None)
    assert [h["step"] for h in history] == [2, 4, 5]
    assert history[-1]["pairs"] == 5 * per_batch
    model.load_state_dict(best)
    assert T.val_bce(model, val) == pytest.approx(min(h["val_bce"] for h in history), abs=1e-6)

    torch.manual_seed(0)
    model = CrossAttnModel(N_TF, n_layers=1)
    _, history = T.train(model, data, val, 40 * per_batch, per_batch, patience=1, lr=0.05, log=lambda h: None)
    v = [h["val_bce"] for h in history]
    assert all(v[i] < min(v[:i], default=math.inf) for i in range(len(v) - 1))
    assert len(v) < 40 and v[-1] >= min(v[:-1])


@needs_folds
@pytest.mark.parametrize("name", list(MODELS))
def test_real_size_batch_runs(name):
    fold = FL.load_fold(1)
    mc, regions = fold["metacells"], fold["regions"]
    split = mc.obs["split"].to_numpy()
    train_units, val_units = np.where(split == "train")[0], np.where(split == "val")[0]
    cols = np.where(regions["split"].to_numpy() == "train")[0][:200]
    y = FL.fraction_open(mc).tocsr()[:, cols].toarray()
    expr = cell_inputs(mc, "tf", split == "train")
    dev = device()
    data = T.Pairs.of(fold["sequences"][cols], y[train_units], expr[train_units], dev)
    val = T.Pairs.of(fold["sequences"][cols[:8]], y[val_units][:, :8], expr[val_units], dev)
    torch.manual_seed(0)
    model = MODELS[name](len(mc.uns["tfs"]))
    shapes = []
    model.register_forward_hook(lambda m, inp, out: shapes.append((tuple(inp[0].shape), tuple(out.shape))) if m.training else None)
    _, history = T.train(model, data, val, T.REGIONS * T.UNITS, T.REGIONS * T.UNITS, log=lambda h: None)
    assert shapes == [((16, 1344, 4), (64, 16))]
    assert history[0]["pairs"] == 1024
    assert math.isfinite(history[0]["train_bce"]) and math.isfinite(history[0]["val_bce"])
