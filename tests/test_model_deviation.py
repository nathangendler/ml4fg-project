import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml4fg import folds as FL
from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.model import AdaLNModel, CrossAttnModel, region_offsets
from ml4fg.paths import ROOT
from ml4fg.xchrom import XChrom
from test_train import toy_fold

N_TF = 12
CPU = torch.device("cpu")
TRANSFORMERS = {"cross_attention": CrossAttnModel, "adaln": AdaLNModel}
SMOKE_CHECKPOINT = ROOT / "data/processed/phase4_smoke/fold1_main/ckpt-000001.pt"


def pairs(n_units, n_regions, seed=0, n_tf=N_TF):
    g = torch.Generator().manual_seed(seed)
    seqs = F.one_hot(torch.randint(0, 4, (n_regions, 1344), generator=g), 4).to(torch.uint8)
    on = torch.rand(n_units, n_tf, generator=g) < 0.5
    expr = torch.log1p(torch.rand(n_units, n_tf, generator=g) * 50) * on
    y = torch.rand(n_units, n_regions, generator=g) * 0.6
    return T.Pairs.of(seqs, y, expr, CPU, y)


def build(name, seed=0, **kw):
    torch.manual_seed(seed)
    if name == "xchrom":
        return tx.build(N_TF, **kw)
    return TRANSFORMERS[name](N_TF, n_layers=1, **kw)


def logits(model, data, batch=512):
    if isinstance(model, XChrom):
        offset = None if data.offset is None else data.offset.numpy()
        return tx.predict_logits(model, data.seqs.numpy(), data.expr.numpy(), CPU, batch=batch, offset=offset)
    return T.predict_logits(model, data)


@pytest.mark.parametrize("name", ["cross_attention", "adaln", "xchrom"])
def test_without_deviation_the_weights_and_logits_are_unchanged_and_reload_strictly(name, tmp_path):
    data = pairs(5, 8)
    model = build(name, deviation=False)
    default = build(name)
    assert not any("mean_head" in k for k in model.state_dict())
    assert all(torch.equal(v, default.state_dict()[k]) for k, v in model.state_dict().items())
    torch.save(model.state_dict(), tmp_path / "state.pt")
    reloaded = build(name, seed=1)
    reloaded.load_state_dict(torch.load(tmp_path / "state.pt"), strict=True)
    np.testing.assert_array_equal(logits(reloaded, data), logits(model, data))
    with pytest.raises(RuntimeError, match="mean_head"):
        build(name, deviation=True).load_state_dict(model.state_dict(), strict=True)


@pytest.mark.skipif(not SMOKE_CHECKPOINT.exists() or not (FL.fold_dir(1) / "fold.json").exists(),
                    reason="no local fold-1 checkpoint or fold")
def test_a_real_fold1_checkpoint_loads_strictly_and_keeps_its_chr16_bce():
    """No frozen checkpoint is stored under results/final/experiments, so this uses the fold-1 phase-4 smoke run's
    best_state. 0.6577408313751221 is its BCE on 2 validation metacells x 64 chr16 regions with the code before the
    deviation variant (commit f696036)."""
    state = torch.load(SMOKE_CHECKPOINT, map_location="cpu", weights_only=False)
    fold = FL.load_fold(1)
    model = CrossAttnModel(len(fold["metacells"].uns["tfs"]))
    model.load_state_dict(state["best_state"], strict=True)
    chr16 = T.fold_data(fold, CPU, n_regions=64, seed=0)["chr16"]
    assert T.bce(model, T.Pairs(chr16.seqs, chr16.y[:2], chr16.expr[:2])) == 0.6577408313751221


@pytest.mark.parametrize("name", ["cross_attention", "adaln", "xchrom"])
def test_a_fresh_deviation_model_predicts_the_offset_or_its_mean_head(name, monkeypatch):
    """Prediction runs in chunks of 2 regions, so each chunk must add its own slice of the offset."""
    monkeypatch.setattr(T, "PAIRS_PER_FORWARD", 10)
    data = pairs(5, 8)
    model = build(name, deviation=True)
    observed = logits(model, data, batch=2)
    np.testing.assert_array_equal(observed, data.offset.expand(5, 8).numpy())
    np.testing.assert_array_equal(torch.sigmoid(torch.from_numpy(observed)).numpy(),
                                  torch.sigmoid(data.offset).expand(5, 8).numpy())
    unseen = logits(model, T.Pairs(data.seqs, data.y, data.expr), batch=2)
    with torch.no_grad():
        if name == "xchrom":
            mean = model.mean_head(model.peak_embedding(data.seqs.float())).squeeze(-1)
        else:
            mean = model.mean_head(model.stem(data.seqs.float()).mean(1)).squeeze(-1)
    np.testing.assert_allclose(unseen, mean.expand(5, 8).numpy(), rtol=1e-6, atol=1e-6)
    assert np.ptp(unseen[:, 0] - unseen[:, 1]) == 0 and np.ptp(unseen[0]) > 0


def test_offsets_are_the_clipped_logit_of_the_training_metacell_mean():
    mean, offset = region_offsets(np.array([[0.0, 0.5, 1.0, 0.2], [0.0, 0.25, 1.0, 0.4]]))
    np.testing.assert_allclose(mean, [1e-3, 0.375, 1 - 1e-3, 0.3], rtol=1e-6)
    np.testing.assert_allclose(offset, np.log(np.array([1e-3, 0.375, 1 - 1e-3, 0.3]) / np.array([1 - 1e-3, 0.625, 1e-3, 0.7])),
                               rtol=1e-6)


def test_offsets_come_only_from_training_metacells():
    """Toy fold units 0 to 3 train, 4 and 5 val, 6 test; regions 0 to 6 are on train chromosomes, 7 to 9 on chr16.
    Making every val and test metacell fully open changes their targets and none of the offsets."""
    fold, frac, _ = toy_fold()
    before, gate = T.fold_data(fold, CPU), tx.gate_data(fold, "tf", 7, 0)
    mean = frac[:4, :7].mean(0)
    np.testing.assert_allclose(before["train"].mean.numpy(), mean, rtol=1e-6)
    np.testing.assert_allclose(gate["score_offset"], np.log(mean / (1 - mean)), rtol=1e-5)
    assert before["chr16"].offset is None and before["chr16"].mean is None
    mc = fold["metacells"]
    X = mc.X.toarray()
    X[4:] = mc.obs["n_cells"].to_numpy()[4:, None]
    mc.X = type(mc.X)(X)
    after, gate_after = T.fold_data(fold, CPU), tx.gate_data(fold, "tf", 7, 0)
    assert (after["val"].y.numpy() == 1).all() and not (before["val"].y.numpy() == 1).all()
    for k in ("train", "val"):
        assert torch.equal(after[k].mean, before[k].mean) and torch.equal(after[k].offset, before[k].offset)
        assert torch.equal(after[k].offset, before["train"].offset)
    np.testing.assert_array_equal(gate_after["score_offset"], gate["score_offset"])


@pytest.mark.parametrize("name", list(TRANSFORMERS))
def test_a_deviation_trainer_adds_the_mean_head_bce_and_selects_on_mean_head_offsets(name, monkeypatch):
    data, chr16 = pairs(70, 40), pairs(5, 8, seed=1)
    chr16 = T.Pairs(chr16.seqs, chr16.y, chr16.expr)
    model = build(name, deviation=True)
    start = {k: v.clone() for k, v in model.mean_head.state_dict().items()}
    run = T.Trainer(model, data, chr16, 2 * T.PER_BATCH, 2 * T.PER_BATCH, warmup_steps=1)
    calls, loss = [], T.bce_loss
    monkeypatch.setattr(T, "bce_loss", lambda x, y: calls.append((x, y)) or loss(x, y))
    run.train_step()
    r, u = (torch.from_numpy(i) for i in next(T.batches(40, 70, 0)))
    (logits_, y), (mean_logits, mean) = calls
    assert torch.equal(y, data.y[u[:, None], r[None]]) and torch.equal(mean, data.mean[r])
    assert torch.equal(logits_, data.offset[r].expand(T.UNITS, T.REGIONS)) and mean_logits.shape == (T.REGIONS,)
    monkeypatch.setattr(T, "bce_loss", loss)
    run.run(log=lambda h: None)
    assert not all(torch.equal(v, model.mean_head.state_dict()[k]) for k, v in start.items())
    assert model.head.weight.abs().sum() > 0
    with torch.no_grad():
        model.eval()
        d, _ = T.forward(model, chr16.seqs, chr16.expr, torch.zeros(8))
        b = model.mean_head(model.stem(chr16.seqs.float()).mean(1)).squeeze(-1)
    assert run.history[-1]["val_bce"] == pytest.approx(loss(d + b, chr16.y).item(), rel=1e-6)
    assert run.history[-1]["val_bce"] != pytest.approx(loss(d, chr16.y).item(), rel=1e-3)


def test_xchrom_deviation_training_adds_the_mean_head_bce_on_its_training_targets(monkeypatch):
    data = pairs(6, 16)
    seqs, y, cells = data.seqs.numpy(), data.y.numpy(), data.expr.numpy()
    model = build("xchrom", deviation=True)
    start = {k: v.clone() for k, v in model.mean_head.state_dict().items()}
    calls, loss = [], tx.bce_loss
    monkeypatch.setattr(tx, "bce_loss", lambda x, t: calls.append((x.detach(), t)) or loss(x, t))
    _, history, _ = tx.train(model, seqs, y, cells, (seqs[:4], y[:, :4], cells), CPU, max_epochs=1, batch=8,
                             log=lambda h: None)
    idx = torch.from_numpy(np.sort(np.random.default_rng(0).permutation(16)[:8]))
    (logits_, target), (mean_logits, mean) = calls[:2]
    assert history[0]["train_bce"] == pytest.approx((loss(*calls[0]) * 8 + loss(*calls[2]) * 8).item() / 16, rel=1e-6)
    assert torch.equal(target, data.y[:, idx]) and torch.equal(mean, data.mean[idx])
    assert torch.equal(logits_, data.offset[idx].expand(6, 8)) and mean_logits.shape == (8,)
    assert not all(torch.equal(v, model.mean_head.state_dict()[k]) for k, v in start.items())
    assert model.cell[-1].weight.abs().sum() > 0


SYNTH_REGIONS, SYNTH_TRAIN_UNITS, SYNTH_TEST_UNITS, PLANTED, MOTIF, E_MAX, GAIN = 64, 128, 64, 0, "AAAGAGGAAGTG", 4.0, 0.5
SYNTH_STEPS = 150


def synthetic_units(n, g):
    """Distractor TFs on at random; the planted TF at log1p(CP10k) ~ U(0, E_MAX) in the first half of the units and
    absent in the rest."""
    on = torch.rand(n, N_TF, generator=g) < 0.5
    expr = torch.log1p(torch.rand(n, N_TF, generator=g) * 50) * on
    planted = torch.where(torch.arange(n) < n // 2, torch.rand(n, generator=g) * E_MAX, torch.zeros(n))
    expr[:, PLANTED] = planted
    return expr, planted


def synthetic_regions(units=synthetic_units):
    """Training and held-out units on the same 64 random sequences. Each region has its own base logit in [-4, 1];
    the first 32 carry the motif and open by GAIN x planted / E_MAX on top of it, so across units only the planted TF
    moves accessibility, and only in motif regions of units that express it."""
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 4, (SYNTH_REGIONS, 1344), generator=g)
    has = torch.arange(SYNTH_REGIONS) < SYNTH_REGIONS // 2
    motif = torch.tensor(["ACGT".index(c) for c in MOTIF])
    pos = torch.randint(0, 1344 - len(motif), (SYNTH_REGIONS,), generator=g)
    for r in range(SYNTH_REGIONS // 2):
        codes[r, pos[r] : pos[r] + len(motif)] = motif
    seqs = F.one_hot(codes, 4).to(torch.uint8)
    base = torch.rand(SYNTH_REGIONS, generator=g) * 5 - 4
    target = lambda planted: torch.sigmoid(base[None] + GAIN * (planted[:, None] / E_MAX) * has[None].float())
    (expr, planted), (expr_test, planted_test) = units(SYNTH_TRAIN_UNITS, g), units(SYNTH_TEST_UNITS, g)
    train = T.Pairs.of(seqs, target(planted), expr, CPU, target(planted))
    return train, T.Pairs(seqs, target(planted_test), expr_test, train.mean, train.offset)


def motif_region_pearson(model, train, test):
    """Mean over motif regions of the Pearson, across held-out units, between predicted and true fraction open."""
    run = T.Trainer(model, train, test, SYNTH_STEPS * T.PER_BATCH, SYNTH_STEPS * T.PER_BATCH, warmup_steps=50, amp=False)
    run.run(log=lambda h: None)
    pred = torch.sigmoid(torch.from_numpy(T.predict_logits(model, test)))[:, : SYNTH_REGIONS // 2]
    obs = test.y[:, : SYNTH_REGIONS // 2]
    pred, obs = pred - pred.mean(0), obs - obs.mean(0)
    return ((pred * obs).sum(0) / ((pred**2).sum(0) * (obs**2).sum(0)).sqrt()).mean().item()


@pytest.mark.slow
@pytest.mark.parametrize("name, min_gain", [("cross_attention", 0.05), ("adaln", 0.025)])
def test_the_deviation_model_learns_the_planted_tf_effect_faster_on_held_out_units(name, min_gain):
    """Measured on the Mac CPU (150 steps, one layer): adaLN 0.935 plain against 0.991 deviation in three runs;
    cross-attention varies between runs, 0.860 to 0.887 plain (four runs) against 0.976 to 0.981 deviation (three
    runs). The thresholds keep about half of each gap."""
    train, test = synthetic_regions()
    plain = motif_region_pearson(build(name, deviation=False), train, test)
    deviation = motif_region_pearson(build(name, deviation=True), train, test)
    assert deviation > 0.95 and deviation - plain > min_gain


SHARED_TFS, SHARED_SPREAD = 100, 0.2


def shared_profile_units(n, g):
    """Like real metacells, every unit shares one TF profile up to small noise; the planted TF as in
    `synthetic_units`. Here XChrom's 0.01 kills the deviation model's cell-layer ReLUs, as it did on the fold-1 pilot."""
    base = torch.log1p(torch.rand(SHARED_TFS, generator=torch.Generator().manual_seed(1)) * 50)
    expr = (base + SHARED_SPREAD * torch.randn(n, SHARED_TFS, generator=g)).clamp(min=0)
    planted = torch.where(torch.arange(n) < n // 2, torch.rand(n, generator=g) * E_MAX, torch.zeros(n))
    expr[:, PLANTED] = planted
    return expr, planted


def test_the_xchrom_deviation_model_keeps_its_cell_units_alive_and_learns_the_planted_tf_effect():
    """At the v2 rate. Measured on the Mac CPU after 2 epochs of 8 steps: at lr 1e-3, 49 of 64 units alive and held-out
    Pearson 0.90; at XChrom's 0.01, 10 alive and Pearson 0.0 (constant predictions)."""
    train, test = synthetic_regions(shared_profile_units)
    seqs, y, cells = train.seqs.numpy(), train.y.numpy(), train.expr.numpy()
    torch.manual_seed(0)
    model = tx.build(SHARED_TFS, deviation=True)
    tx.train(model, seqs, y, cells, (seqs[:8], y[:, :8], cells), CPU, max_epochs=2, batch=16, lr=tx.V2_LR,
             log=lambda h: None)
    model.eval()
    with torch.no_grad():
        alive = int((model.cell[1](model.cell[0](test.expr)) > 0).any(0).sum())
    logits = tx.predict_logits(model, seqs, test.expr.numpy(), CPU, offset=train.offset.numpy())
    pred = torch.sigmoid(torch.from_numpy(logits))[:, : SYNTH_REGIONS // 2]
    obs = test.y[:, : SYNTH_REGIONS // 2]
    pred, obs = pred - pred.mean(0), obs - obs.mean(0)
    pearson = ((pred * obs).sum(0) / ((pred**2).sum(0) * (obs**2).sum(0)).sqrt()).nan_to_num().mean().item()
    assert alive > 32 and pearson > 0.5
