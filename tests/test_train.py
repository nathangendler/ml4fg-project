import json
import math
import os
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import build_fold
from ml4fg import folds as FL
from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.checkpoint import Checkpoints
from ml4fg.metrics import sigmoid
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.paths import ROOT
from ml4fg.seqs import decode, one_hot
from ml4fg.train_xchrom import cell_inputs, device

N_TF = 20
MODELS = {"cross_attention": CrossAttnModel, "adaln": AdaLNModel}
needs_folds = pytest.mark.skipif(not (FL.fold_dir(3) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
quiet = dict(log=lambda h: None)


def synthetic_pairs(n_units=70, n_regions=40, seed=0, tf0_sets_y=False):
    """Random sequences and TF inputs. With tf0_sets_y, every region is 0.6 open in units expressing TF 0 and 0.2
    otherwise, so y depends only on the TF input."""
    g = torch.Generator().manual_seed(seed)
    seqs = F.one_hot(torch.randint(0, 4, (n_regions, 1344), generator=g), 4).to(torch.uint8)
    on = torch.rand(n_units, N_TF, generator=g) < 0.5
    expr = torch.log1p(torch.rand(n_units, N_TF, generator=g) * 50) * on
    y = torch.rand(n_units, n_regions, generator=g) * 0.5
    if tf0_sets_y:
        y = torch.where(on[:, :1], 0.6, 0.2).expand(n_units, n_regions).clone()
    return T.Pairs(seqs, y, expr)


def trainer(name="cross_attention", steps=3, every=1, data=None, dropout=0.0, **kw):
    kw.setdefault("warmup_steps", 1)
    torch.manual_seed(0)
    model = MODELS[name](N_TF, n_layers=1, dropout=dropout)
    data = data or synthetic_pairs()
    return T.Trainer(model, data, synthetic_pairs(n_units=5, n_regions=8, seed=1), steps * T.PER_BATCH + 100, every * T.PER_BATCH, **kw)


def test_stream_draws_every_index_once_per_n_and_never_repeats_within_a_batch():
    s = T.Stream(10, np.random.default_rng(0))
    draws = [s.take(4) for _ in range(50)]
    assert all(len(set(b)) == 4 for b in draws)
    flat = np.concatenate(draws)
    assert np.bincount(flat, minlength=10).tolist() == [20] * 10
    assert all(len(set(flat[i : i + 19])) == 10 for i in range(len(flat) - 18))


@needs_folds
@pytest.mark.parametrize("k", [1, 2, 3])
def test_every_training_cell_type_appears_within_any_10_consecutive_batches(k):
    mc = FL.load_fold(k, sequences=False)["metacells"]
    types = mc.obs.loc[mc.obs["split"] == "train", "cell_type"].astype(str).to_numpy()
    draws = T.batches(1000, len(types), 0)
    units = [next(draws)[1] for _ in range(500)]
    assert all(len(u) == T.UNITS and len(set(u)) == T.UNITS for u in units)
    for i in range(len(units) - 9):
        assert set(types[np.concatenate(units[i : i + 10])]) == set(types)
    counts = np.bincount(np.concatenate(units), minlength=len(types))
    assert counts.max() - counts.min() <= 1


@pytest.mark.parametrize("name", list(MODELS))
def test_stem_runs_once_per_region_per_batch_in_train_mode_after_each_eval(name):
    run = trainer(name)
    calls = []
    run.model.stem.register_forward_hook(
        lambda m, inp, out: calls.append(inp[0].detach().clone()) if m.training and torch.is_grad_enabled() else None)
    run.run(**quiet)
    draws = T.batches(40, 70, 0)
    expected = [next(draws)[0] for _ in range(3)]
    assert [h["step"] for h in run.history] == [1, 2, 3]
    assert len(calls) == 3
    for seq, r in zip(calls, expected):
        assert len(set(r)) == T.REGIONS
        assert torch.equal(seq, run.data.seqs[torch.from_numpy(r)].float())


def scripted_val(monkeypatch, values):
    values = iter(values)
    monkeypatch.setattr(T, "bce", lambda model, data, amp=False: next(values))


def test_lr_path_does_not_depend_on_the_ceiling():
    paths = []
    for steps in (4, 400):
        run = trainer(steps=steps, warmup_steps=2)
        for _ in range(4):
            run.train_step()
            assert {g["lr"] for g in run.opt.param_groups} == {run.lr_used}
            run.evaluate(**quiet)
        paths.append([h["lr"] for h in run.history])
    assert paths[0] == paths[1] == pytest.approx([5e-4, 1e-3, 1e-3, 1e-3])


def test_lr_halves_after_3_evaluations_without_a_new_best_and_resets_on_a_new_best(monkeypatch):
    monkeypatch.setattr(T, "MIN_LR", 4e-4)
    scripted_val(monkeypatch, [0.5, 0.6, 0.6, 0.4, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45])
    run = trainer(steps=11).run(**quiet)
    assert [h["lr"] for h in run.history] == pytest.approx([1e-3] * 7 + [5e-4] * 3 + [4e-4])


def test_resume_keeps_the_plateau_state(monkeypatch):
    scripted_val(monkeypatch, [0.5, 0.6, 0.6, 0.6, 0.7, 0.7, 0.7, 0.7])
    first = trainer(steps=8)
    for _ in range(5):
        first.train_step()
        first.evaluate(**quiet)
    resumed = trainer(steps=8)
    resumed.load_state_dict(first.state_dict())
    resumed.run(**quiet)
    assert [h["lr"] for h in resumed.history] == pytest.approx([1e-3] * 4 + [5e-4] * 3 + [2.5e-4])


def test_adaln_conditioning_gets_gradient():
    run = trainer("adaln", steps=1).run(**quiet)
    assert run.model.cond[-1].weight.grad.abs().sum() > 0
    assert run.model.cond[0].weight.grad is not None


def test_amp_gradients_reach_the_optimizer_unscaled_and_clipped(monkeypatch):
    monkeypatch.setattr(T, "CLIP_NORM", 1e-3)
    run = trainer(steps=4, every=4, amp=True)
    assert run.scaler.is_enabled()
    norms, step = [], run.opt.step

    def recorded(*a, **k):
        norms.append(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in run.model.parameters() if p.grad is not None])).item())
        return step(*a, **k)

    run.opt.step = recorded
    run.run(**quiet)
    assert norms and norms == pytest.approx([1e-3] * len(norms), rel=1e-3)


def test_learns_tf_dependence():
    run = trainer(steps=30, every=30, data=synthetic_pairs(tf0_sets_y=True), lr=3e-3).run(**quiet)
    val = synthetic_pairs(n_units=40, n_regions=16, seed=1, tf0_sets_y=True)
    p = sigmoid(T.predict_logits(run.model, val))
    on = val.y[:, 0].numpy() > 0.5
    assert p[on].mean() == pytest.approx(0.6, abs=0.08)
    assert p[~on].mean() == pytest.approx(0.2, abs=0.08)
    rate = val.y.mean().item()
    assert T.bce(run.model, val) < T.bce_loss(torch.full_like(val.y, math.log(rate / (1 - rate))), val.y).item() - 0.05


@pytest.mark.parametrize("name", list(MODELS))
def test_predict_logits_row_is_the_unit_alone(name, monkeypatch):
    monkeypatch.setattr(T, "PAIRS_PER_FORWARD", 64)
    torch.manual_seed(0)
    model = MODELS[name](N_TF, n_layers=1).eval()
    data = synthetic_pairs(n_units=11, n_regions=13)
    out = T.predict_logits(model, data)
    with torch.no_grad():
        alone = np.stack([T.forward(model, data.seqs, data.expr[j : j + 1])[0].numpy() for j in range(11)])
    np.testing.assert_allclose(out, alone, atol=1e-5)


def test_bn_statistics_are_recomputed_before_each_eval_and_kept_in_best_state():
    run = trainer(steps=1)
    bn = run.model.stem.blocks[0].batch_norm
    run.train_step()
    lagged = bn.running_mean.clone()
    run.evaluate(**quiet)
    mean, var = bn.running_mean.clone(), bn.running_var.clone()
    assert not torch.equal(mean, lagged)
    T.recompute_bn(run.model, run.bn_seqs)
    assert torch.equal(bn.running_mean, mean) and torch.equal(bn.running_var, var)
    assert bn.momentum == 0.1 and len(run.bn_seqs) == 40
    assert torch.equal(run.best_state["stem.blocks.0.batch_norm.running_mean"], mean)


def test_weight_decay_skips_norms_biases_and_embeddings():
    model = CrossAttnModel(N_TF, n_layers=1)
    decay, rest = T.param_groups(model, 0.01)
    names = {id(p): n for n, p in model.named_parameters()}
    assert decay["weight_decay"] == 0.01 and rest["weight_decay"] == 0.0
    no_decay = sorted(names[id(p)] for p in rest["params"])
    assert "tf_emb.weight" in no_decay and "norm.weight" in no_decay and "stem.blocks.0.batch_norm.weight" in no_decay
    assert all(n.endswith("bias") or "norm" in n or n == "tf_emb.weight" for n in no_decay)
    assert sorted(names[id(p)] for p in decay["params"]) == sorted(set(names.values()) - set(no_decay))
    assert "head.weight" in [names[id(p)] for p in decay["params"]]


def test_pairs_cap_best_state_and_patience():
    run = trainer(steps=5, every=2).run(**quiet)
    assert [h["step"] for h in run.history] == [2, 4, 5] and run.stopped_by == "backstop"
    assert run.history[-1]["pairs"] == 5 * T.PER_BATCH
    run.model.load_state_dict(run.best_state)
    assert T.bce(run.model, run.val) == pytest.approx(min(h["val_bce"] for h in run.history), abs=1e-6)

    run = trainer(steps=40, every=1, patience=1, lr=0.05).run(**quiet)
    v = [h["val_bce"] for h in run.history]
    assert all(v[i] < min(v[:i], default=math.inf) for i in range(len(v) - 1))
    assert len(v) < 40 and v[-1] >= min(v[:-1])


@pytest.mark.parametrize("threshold, n_evals, tripped", [(0.0, 2, True), (10.0, 2, False)])
def test_chr16_tripwire(threshold, n_evals, tripped):
    run = trainer(steps=4, every=1, tripwire=(threshold, n_evals)).run(**quiet)
    assert run.tripped is tripped
    assert len(run.history) == (n_evals if tripped else 4)
    assert run.stopped_by == ("tripwire" if tripped else "backstop")


def test_patience_counts_evaluations_since_the_last_best_and_tripwire_uses_the_best(monkeypatch):
    scripted_val(monkeypatch, [0.5, 0.6, 0.4, 0.45, 0.47, 0.2, 0.2, 0.2])
    run = trainer(steps=8, every=1, patience=2).run(**quiet)
    assert [h["val_bce"] for h in run.history] == [0.5, 0.6, 0.4, 0.45, 0.47] and run.stopped_by == "patience"
    scripted_val(monkeypatch, [0.3, 0.5, 0.6, 0.2])
    run = trainer(steps=4, every=1, tripwire=(0.4, 3)).run(**quiet)
    assert not run.tripped and len(run.history) == 4


def test_resume_equals_uninterrupted():
    full = trainer(steps=4, every=2).run(**quiet)
    first = trainer(steps=4, every=2)
    while first.step < 2:
        first.train_step()
    first.evaluate(**quiet)
    state = first.state_dict()
    resumed = trainer(steps=4, every=2)
    resumed.load_state_dict(state)
    resumed.run(**quiet)
    keys = ("step", "pairs", "lr", "train_bce", "val_bce")
    assert [h[k] for h in resumed.history for k in keys] == pytest.approx([h[k] for h in full.history for k in keys], rel=1e-4)
    np.testing.assert_allclose(T.predict_logits(resumed.model, resumed.data), T.predict_logits(full.model, full.data), atol=1e-4,
                               err_msg="logits, not weights: the key bias has zero true gradient, so Adam turns its float noise into lr-sized steps")


def test_state_dict_is_a_snapshot_the_source_trainer_cannot_change():
    run = trainer(steps=3)
    run.train_step()
    state = run.state_dict()
    saved = {k: v.clone() for k, v in state["model"].items()}
    moments = [s["exp_avg"].clone() for s in state["opt"]["state"].values()]
    run.train_step()
    run.evaluate(**quiet)
    assert all(torch.equal(state["model"][k], v) for k, v in saved.items())
    assert all(torch.equal(s["exp_avg"], m) for s, m in zip(state["opt"]["state"].values(), moments))
    assert state["history"] == [] and state["step"] == 1


def test_the_lr_is_in_place_when_the_optimizer_steps():
    run = trainer(steps=3, warmup_steps=4)
    seen, step = [], run.opt.step

    def recorded(*a, **k):
        seen.append({g["lr"] for g in run.opt.param_groups})
        return step(*a, **k)

    run.opt.step = recorded
    used = []
    for _ in range(3):
        run.train_step()
        used.append(run.lr_used)
    assert used == pytest.approx([2.5e-4, 5e-4, 7.5e-4])
    assert seen == [{u} for u in used]


@pytest.mark.parametrize("change", [{"lr": 2e-3}, {"warmup_steps": 5}, {"seed": 1}])
def test_resume_refuses_a_checkpoint_from_another_configuration(change):
    state = trainer(steps=2).state_dict()
    with pytest.raises(AssertionError, match="does not match"):
        trainer(steps=2, **change).load_state_dict(state)


class Spy:
    def __init__(self):
        self.steps = []

    def save(self, state):
        self.steps.append(state["step"])


class Clock:
    """Stands in for the `time` module in `ml4fg.train`; `monotonic` reads `now`, which `timed` advances per step."""
    now, time = 0.0, staticmethod(time.time)

    def monotonic(self):
        return self.now


def timed(run, clock, seconds_per_step):
    take = run.train_step

    def step():
        clock.now += seconds_per_step
        return take()

    run.train_step = step
    return run


def test_a_run_checkpoints_at_every_evaluation_and_15_minutes_after_the_last_save(monkeypatch):
    """At 400 s per step and evaluations at steps 4 and 8, the clock passes 900 s since the last save at steps 3 and 7."""
    clock, spy = Clock(), Spy()
    monkeypatch.setattr(T, "time", clock)
    timed(trainer(steps=8, every=4), clock, 400).run(**quiet, checkpoints=spy)
    assert spy.steps == [3, 4, 7, 8]


def test_a_run_stops_at_the_budget_with_a_checkpoint_and_a_resume_adds_to_the_hours_spent(tmp_path, monkeypatch):
    clock, ck = Clock(), Checkpoints(tmp_path)
    monkeypatch.setattr(T, "time", clock)
    run = timed(trainer(steps=6, every=2, max_hours=3), clock, 3600).run(**quiet, checkpoints=ck)
    assert (run.step, run.stopped_by, ck.latest()["step"], ck.latest()["hours"]) == (3, "budget", 3, 3.0)
    resumed = timed(trainer(steps=6, every=2, max_hours=5), clock, 3600)
    resumed.load_state_dict(ck.latest())
    resumed.run(**quiet, checkpoints=ck)
    assert (resumed.step, resumed.stopped_by, [h["step"] for h in resumed.history]) == (5, "budget", [2, 4])
    assert timed(trainer(steps=6, every=2), clock, 3600).run(**quiet).stopped_by == "backstop"


class Killed(Exception):
    pass


def recorded_steps(run, kill_at=None):
    """Per-step losses and scaler states of `run`, which raises Killed when about to take step `kill_at` + 1."""
    losses, scalers, take = [], [], run.train_step

    def step():
        if run.step == kill_at:
            raise Killed
        losses.append(take())
        scalers.append(run.scaler.state_dict())
        return losses[-1]

    run.train_step = step
    return losses, scalers


@pytest.fixture
def deterministic():
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("amp, reg", [(False, False), (True, False), (False, True)])
def test_a_killed_run_resumes_from_its_newest_checkpoint_with_the_next_10_losses_unchanged(tmp_path, deterministic, amp, reg):
    """Step 4.2 Check. The kill lands between evaluations, so only the wall-clock checkpoint holds the state; with
    amp, the GradScaler runs on CPU under fp16 autocast; with reg, augmentation and dropout draw from the restored RNG."""
    kill, steps = 6, 16
    kw = dict(amp=amp, augment=reg, dropout=0.2 if reg else 0.0)
    full = trainer(steps=steps, every=4, **kw)
    full_losses, full_scalers = recorded_steps(full)
    full.run(**quiet)
    first = trainer(steps=steps, every=4, **kw)
    recorded_steps(first, kill_at=kill)
    with pytest.raises(Killed):
        first.run(**quiet, checkpoints=Checkpoints(tmp_path), every_seconds=0)
    resumed = trainer(steps=steps, every=4, **kw)
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    resumed.load_state_dict(Checkpoints(tmp_path).latest())
    assert resumed.step == kill and resumed.scaler.is_enabled() == amp
    assert resumed.scaler.state_dict() == full_scalers[kill - 1]
    losses, scalers = recorded_steps(resumed)
    resumed.run(**quiet)
    assert len(losses) == 10
    np.testing.assert_allclose(losses, full_losses[kill:], rtol=0, atol=1e-5)
    assert scalers == full_scalers[kill:]
    if amp:
        assert full_scalers[kill - 1]["_growth_tracker"] == kill
    assert [h["train_bce"] for h in resumed.history] == pytest.approx([h["train_bce"] for h in full.history], abs=1e-5)


BASE = "3c64e4a"
TRAJECTORY = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import torch, torch.nn.functional as F
import ml4fg
from ml4fg import train as T
from ml4fg.model import CrossAttnModel
torch.use_deterministic_algorithms(True)
g = torch.Generator().manual_seed(0)
seqs = F.one_hot(torch.randint(0, 4, (40, 1344), generator=g), 4).to(torch.uint8)
on = torch.rand(70, 20, generator=g) < 0.5
data = T.Pairs(seqs, torch.rand(70, 40, generator=g) * 0.5, torch.log1p(torch.rand(70, 20, generator=g) * 50) * on)
torch.manual_seed(0)
model = CrossAttnModel(20, n_layers=2)
digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
with torch.no_grad():
    train_mode = digest(T.forward(model.train(), data.seqs[:16], data.expr[:64]).numpy())
run = T.Trainer(model, data, data, 4 * T.PER_BATCH, 2 * T.PER_BATCH, warmup_steps=2)
losses = [run.train_step() for _ in range(4)]
run.evaluate(log=lambda h: None)
print(json.dumps({"src": ml4fg.__file__, "train_mode": train_mode, "losses": [x.hex() for x in losses],
                  "val_bce": run.history[-1]["val_bce"].hex(), "eval": digest(T.predict_logits(model, data)),
                  "weights": [digest(v.numpy()) for v in model.state_dict().values()]}))
"""


def trajectory(src):
    r = subprocess.run([sys.executable, "-c", TRAJECTORY, str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout)
    assert out.pop("src") == str(src / "ml4fg" / "__init__.py")
    return out


def test_without_regularization_outputs_and_trajectory_match_the_midcourse_code_bit_for_bit(tmp_path):
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", BASE, "src/ml4fg"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=archive, check=True)
    base, now = trajectory(tmp_path / "src"), trajectory(ROOT / "src")
    assert len(now["losses"]) == 4 and now == base


def augmentations(x):
    """Every output of XChrom's augmentation of `x` (R, L, 4): identity or reverse complement, shifted by -3 to 3."""
    out = []
    for s in (x, x.flip(1).flip(2)):
        for k in range(-3, 4):
            pad = torch.full((len(x), abs(k), 4), 0.25)
            out.append(torch.cat([pad, s[:, : len(s[0]) - k]], 1) if k > 0 else torch.cat([s[:, -k:], pad], 1) if k < 0 else s)
    return out


def test_training_batches_are_augmented_and_evaluation_batches_are_not():
    seen = []
    for _ in range(2):
        run = trainer(steps=12, every=6, augment=True, dropout=0.2)
        calls = []
        run.model.stem.register_forward_hook(lambda m, inp, out: calls.append((torch.is_grad_enabled(), inp[0].detach().clone())))
        run.run(**quiet)
        seen.append(calls)
    assert len(seen[0]) == len(seen[1]) and all(torch.equal(a[1], b[1]) for a, b in zip(*seen)), "seeded: same batches twice"
    known = torch.from_numpy(one_hot("AACGTTTG" * 168)).float()[None]
    assert decode(augmentations(known)[10][0].numpy()) == "CAAACGTT" * 168, "reverse complement, no shift"
    draws = T.batches(40, 70, 0)
    raw = [run.data.seqs[torch.from_numpy(next(draws)[0])].float() for _ in range(12)]
    train = [x for grad, x in seen[0] if grad]
    assert len(train) == 12
    matches = [[i for i, a in enumerate(augmentations(r)) if torch.equal(x, a)] for x, r in zip(train, raw)]
    assert all(len(m) == 1 for m in matches)
    assert len({m[0] for m in matches}) > 3
    evals = [x for grad, x in seen[0] if not grad]
    chunks = [run.bn_seqs[i : i + T.REGIONS].float() for i in range(0, len(run.bn_seqs), T.REGIONS)] + [run.val.seqs.float()]
    assert len(evals) == 2 * 4 and all(any(torch.equal(x, c) for c in chunks) for x in evals)


def toy_fold():
    """Units 0 to 3 train, 4 and 5 val, 6 test; regions 0 to 6 on train chromosomes, 7 to 9 on chr16, 10 and 11 on
    chr8 (test). Returns the fold, the observed fraction open (units, regions) and the expected TF input."""
    rng = np.random.default_rng(0)
    rows = [{"split": s, "cell_type": t, "heldout": False} for s, t in
            [("train", "A"), ("train", "A"), ("train", "B"), ("train", "B"), ("val", "A"), ("val", "B"), ("test", "A")]]
    chroms = ["chr1"] * 3 + ["chr21"] * 4 + ["chr16"] * 3 + ["chr8"] * 2
    profiles = [rng.integers(0, 2, (3 + u, len(chroms))) for u in range(len(rows))]
    fold, _ = build_fold(rows, profiles, chroms)
    tf_counts = np.arange(len(rows) * 3, dtype=np.float32).reshape(len(rows), 3) + 1
    fold["metacells"].obsm["tf_counts"] = tf_counts
    fold["sequences"] = rng.integers(0, 2, (len(chroms), 1344, 4)).astype(np.uint8)
    return fold, np.vstack([p.sum(0) / len(p) for p in profiles]), np.log1p(tf_counts * 1e4)


def test_fold_data_feeds_each_split_its_own_units_regions_and_tf_inputs():
    fold, frac, expr = toy_fold()
    d = T.fold_data(fold, "cpu")
    train, val, train_chroms, chr16 = [0, 1, 2, 3], [4, 5], [0, 1, 2, 3, 4, 5, 6], [7, 8, 9]
    for pairs, units, regions in [(d["train"], train, train_chroms), (d["val"], val, train_chroms), (d["chr16"], val, chr16)]:
        np.testing.assert_array_equal(pairs.seqs.numpy(), fold["sequences"][regions])
        np.testing.assert_allclose(pairs.y.numpy(), frac[np.ix_(units, regions)], rtol=1e-6)
        np.testing.assert_allclose(pairs.expr.numpy(), expr[units], rtol=1e-6)
    small = T.fold_data(fold, "cpu", n_regions=2, seed=0)
    assert len(small["regions"]) == len(small["chr16_regions"]) == 2
    np.testing.assert_array_equal(small["train"].seqs.numpy(), fold["sequences"][np.array(train_chroms)[small["regions"]]])
    np.testing.assert_allclose(small["chr16"].y.numpy(), frac[np.ix_(val, np.array(chr16)[small["chr16_regions"]])], rtol=1e-6)


def test_small_run_data_feeds_each_split_its_own_units_regions_and_tf_inputs():
    fold, frac, expr = toy_fold()
    d = T.small_run_data(fold, "chr21", "cpu")
    train, val, chr21, chr16 = [0, 1, 2, 3], [4, 5], [3, 4, 5, 6], [7, 8, 9]
    for pairs, units, regions in [(d["train"], train, chr21), (d["gate"], val, chr21), (d["chr16"], val, chr16)]:
        np.testing.assert_array_equal(pairs.seqs.numpy(), fold["sequences"][regions])
        np.testing.assert_allclose(pairs.y.numpy(), frac[np.ix_(units, regions)], rtol=1e-6)
        np.testing.assert_allclose(pairs.expr.numpy(), expr[units], rtol=1e-6)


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
    run = T.Trainer(model, data, val, T.PER_BATCH, T.PER_BATCH).run(**quiet)
    assert shapes == [((16, 1344, 4), (64, 16))]
    assert run.history[0]["pairs"] == 1024
    assert math.isfinite(run.history[0]["train_bce"]) and math.isfinite(run.history[0]["val_bce"])


def fold1_run(*args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fold1_runs.py"), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_fold1_runs_smoke_stops_at_the_budget_resumes_and_reports_its_config(tmp_path):
    fold1_run("main", "--smoke", 2, "--dir", tmp_path, "--max-hours", 1e-9)
    stopped = json.loads((tmp_path / "fold1_main.json").read_text())
    assert (stopped["stopped_by"], stopped["best"], stopped["history"]) == ("budget", None, [])
    assert "model" not in stopped["scores"]["chr16"]
    assert "resumed at step 1" in fold1_run("main", "--smoke", 2, "--dir", tmp_path)
    done = json.loads((tmp_path / "fold1_main.json").read_text())
    c = done["config"]
    assert (done["stopped_by"], done["best"], [h["step"] for h in done["history"]]) == ("backstop", {"step": 2}, [2])
    assert (c["patience"], c["tripwire"], c["pairs_per_pass"], c["n_train_chroms_regions"]) == (10, [0.2355, 3], 64 * 260, 64)
    assert (c["augment"], c["dropout"]) == (False, 0.0)
    assert set(done["scores"]["chr16"]) == {"model", "region_mean", "type_mean"}
    fold1_run("adaln", "--smoke", 1, "--dir", tmp_path)
    adaln = json.loads((tmp_path / "fold1_adaln.json").read_text())
    assert (adaln["stopped_by"], adaln["config"]["tripwire"], adaln["config"]["patience"]) == ("backstop", None, 10)
    fold1_run("xchrom", "--smoke", 1, "--dir", tmp_path)
    x = json.loads((tmp_path / "fold1_xchrom.json").read_text())
    assert (x["stopped_by"], x["config"]["patience"], x["config"]["cell_input"], "tripwire" in x["config"]) == ("backstop", 10, "rna", False)
    assert [h["epoch"] for h in x["history"]] == [1]


@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_fold1_runs_main_reg_smoke_writes_only_its_own_files_and_records_the_regularization(tmp_path):
    fold1_run("main_reg", "--smoke", 2, "--dir", tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fold1_main_reg", "fold1_main_reg.json"]
    report = json.loads((tmp_path / "fold1_main_reg.json").read_text())
    c = report["config"]
    assert (c["model"], c["augment"], c["dropout"], c["tripwire"], "tripwire_check" in c) == ("main_reg", True, 0.2, None, False)
    assert (report["stopped_by"], set(report["scores"]["chr16"])) == ("backstop", {"model", "region_mean", "type_mean"})


needs_fold1 = pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")


class Started(Exception):
    pass


def fold1_start(model, seed, tmp_path):
    """Runs `fold1_runs.py MODEL --smoke 1 --seed SEED` in this process until training starts. Returns the training
    seed, the starting weights, the region and metacell indices, and the arrays it trains and selects checkpoints on."""
    seen = {}

    def spy(load):
        def wrapped(*a):
            seen["d"] = load(*a)
            return seen["d"]
        return wrapped

    def trainer(model, data, chr16, *a, seed, **kw):
        seen.update(seed=seed, model=model, arrays=[data.seqs, data.y, data.expr, chr16.seqs, chr16.y, chr16.expr])
        raise Started

    def train_xchrom(model, seqs, y, cells, val, *a, seed, **kw):
        seen.update(seed=seed, model=model, arrays=[seqs, y, cells, *val])
        raise Started

    with pytest.MonkeyPatch.context() as m, torch.random.fork_rng():
        m.setattr(T, "fold_data", spy(T.fold_data))
        m.setattr(tx, "gate_data", spy(tx.gate_data))
        m.setattr(T, "Trainer", trainer)
        m.setattr(tx, "train", train_xchrom)
        m.setattr(sys, "argv", ["fold1_runs.py", model, "--smoke", "1", "--seed", str(seed), "--dir", str(tmp_path)])
        with pytest.raises(Started):
            runpy.run_path(str(ROOT / "scripts" / "fold1_runs.py"), run_name="__main__")
    d = seen["d"]
    regions = [d["regions"], d["chr16_regions"]] if "regions" in d else [d["fit"]]
    return {"seed": seen["seed"], "weights": seen["model"].state_dict(), "indices": [*regions, d["cell"].train_units, d["cell"].units],
            "arrays": [np.asarray(x) for x in seen["arrays"]]}


@needs_fold1
@pytest.mark.parametrize("model", ["main", "xchrom"])
def test_fold1_runs_seed_changes_the_starting_weights_and_training_seed_but_not_the_data(model, tmp_path):
    a, b = fold1_start(model, 0, tmp_path), fold1_start(model, 1, tmp_path)
    assert (a["seed"], b["seed"]) == (0, 1)
    assert [len(i) for i in a["indices"]] == ([64, 64, 260, 31] if model == "main" else [64, 260, 31])
    for x, y in zip(a["indices"] + a["arrays"], b["indices"] + b["arrays"], strict=True):
        np.testing.assert_array_equal(x, y)
    drawn = [k for k, w in a["weights"].items() if w.is_floating_point() and w.numel() > 1 and w.std() > 0]
    assert len(drawn) > 10
    assert [k for k in drawn if torch.equal(a["weights"][k], b["weights"][k])] == []


def test_fold1_runs_rejects_a_negative_seed(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fold1_runs.py"), "xchrom", "--seed", "-1", "--smoke", "1",
                        "--dir", str(tmp_path)], capture_output=True, text=True)
    assert (r.returncode, r.stderr.splitlines()[-1]) == (2, "fold1_runs.py: error: --seed must be 0 or more")
    assert list(tmp_path.iterdir()) == []


TIMING = {"training_loop_hours", "train_seconds", "train_pairs_per_s", "eval_seconds", "seconds"}


def without_timing(report):
    report = {k: v for k, v in report.items() if k not in TIMING}
    report["history"] = [{k: v for k, v in h.items() if k not in TIMING} for h in report["history"]]
    return report


def deterministic_fold1_run(*args):
    """fold1_runs.py in deterministic mode: without it, CPU training is not bitwise repeatable across processes."""
    code = "import runpy, sys, torch; torch.use_deterministic_algorithms(True); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts" / "fold1_runs.py"), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


@needs_fold1
@pytest.mark.parametrize("model", ["main", pytest.param("xchrom", marks=pytest.mark.slow)])
def test_fold1_runs_seed_0_is_the_default_and_keeps_todays_names(model, tmp_path):
    deterministic_fold1_run(model, "--smoke", 2, "--dir", tmp_path / "default")
    deterministic_fold1_run(model, "--smoke", 2, "--dir", tmp_path / "seed0", "--seed", 0)
    for d in ("default", "seed0"):
        assert sorted(p.name for p in (tmp_path / d).iterdir()) == [f"fold1_{model}", f"fold1_{model}.json"]
    default, seed0 = (json.loads((tmp_path / d / f"fold1_{model}.json").read_text()) for d in ("default", "seed0"))
    assert (default["config"]["seed"], default["config"]["data_seed"], default["runtime"]["gpu"]) == (0, 0, None)
    assert without_timing(default) == without_timing(seed0)


@pytest.mark.slow
@needs_fold1
def test_fold1_runs_seed_1_and_adaln_reg_write_only_their_own_files_and_gcs_prefixes(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "gsutil").write_text('#!/bin/sh\necho "$@" >> "$(dirname "$0")/calls"\n')
    (fake / "gsutil").chmod(0o755)
    runs = tmp_path / "runs"
    env = {**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    for args in (["xchrom", "--seed", 1], ["adaln_reg"]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fold1_runs.py"), *map(str, args), "--smoke", "2",
                            "--dir", str(runs), "--gcs", "gs://fake/fold1"], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-2000:]
    assert sorted(p.name for p in runs.iterdir()) == ["fold1_adaln_reg", "fold1_adaln_reg.json", "fold1_xchrom_s1", "fold1_xchrom_s1.json"]
    copies = [line.split() for line in (fake / "calls").read_text().splitlines()]
    assert {(c[3].rsplit("/", 1)[0], Path(c[2]).parent.name) for c in copies if c[1] == "cp"} == {
        ("gs://fake/fold1/fold1_xchrom_s1", "fold1_xchrom_s1"), ("gs://fake/fold1/fold1_adaln_reg", "fold1_adaln_reg")}
    x = json.loads((runs / "fold1_xchrom_s1.json").read_text())
    assert (x["config"]["model"], x["config"]["seed"], x["stopped_by"]) == ("xchrom", 1, "backstop")
    c = json.loads((runs / "fold1_adaln_reg.json").read_text())["config"]
    assert (c["model"], c["seed"], c["augment"], c["dropout"], c["tripwire"]) == ("adaln_reg", 0, True, 0.2, None)

@pytest.mark.slow
@pytest.mark.skipif(not (FL.fold_dir(1) / "fold.json").exists(), reason="run scripts/pbmc_folds.py")
def test_fold1_runs_no_tripwire_resumes_a_tripped_main_run_and_keeps_the_tripwire_record(tmp_path):
    every = 64 * 260 // 1024
    fold1_run("main", "--smoke", 4 * every, "--dir", tmp_path)
    tripped = json.loads((tmp_path / "fold1_main.json").read_text())
    first = [h["val_bce"] for h in tripped["history"]]
    assert (tripped["stopped_by"], len(first), tripped["config"]["tripwire"]) == ("tripwire", 3, [0.2355, 3])
    assert tripped["config"]["tripwire_check"] == {"threshold": 0.2355, "first_chr16_bce": first, "trips": True}
    assert f"resumed at step {3 * every}" in fold1_run("main", "--smoke", 4 * every, "--dir", tmp_path, "--no-tripwire")
    resumed = json.loads((tmp_path / "fold1_main.json").read_text())
    assert (resumed["stopped_by"], resumed["config"]["tripwire"]) == ("backstop", None)
    assert [h["step"] for h in resumed["history"]] == [every, 2 * every, 3 * every, 4 * every]
    assert [h["val_bce"] for h in resumed["history"][:3]] == first
    assert resumed["config"]["tripwire_check"] == tripped["config"]["tripwire_check"]
