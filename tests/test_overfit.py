import json
import os
import platform
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ml4fg.model import AdaLNModel, CrossAttnModel, build_keys, loss
from ml4fg.interpretation.core import zero_columns

OUT = Path(__file__).resolve().parents[1] / "results" / "trackM" / "overfit.json"
N_TF, PLANTED, R, M = 12, 0, 16, 32
MOTIF = "AAAGAGGAAGTG"
E_MAX, BASE, GAIN = 4.0, 0.1, 0.8
STEPS, LR = 400, 1e-3
EVAL_BATCHES = 8


def synthetic_batch(g):
    """Half the regions carry the motif; half the units express the planted TF at log1p(CP10k) ~ U(0, E_MAX).

    Distractor TFs are redrawn every batch, so only the planted TF carries information.
    """
    codes = torch.randint(0, 4, (R, 1344), generator=g)
    has = torch.arange(R) < R // 2
    motif = torch.tensor(["ACGT".index(c) for c in MOTIF])
    pos = torch.randint(0, 1344 - len(motif), (R,), generator=g)
    for r in range(R // 2):
        codes[r, pos[r] : pos[r] + len(motif)] = motif
    on = torch.rand(M, N_TF, generator=g) < 0.5
    expr = torch.log1p(torch.rand(M, N_TF, generator=g) * 50) * on
    planted = torch.where(torch.arange(M) < M // 2, torch.rand(M, generator=g) * E_MAX, torch.zeros(M))
    expr[:, PLANTED] = planted
    y = BASE + GAIN * (planted[:, None] / E_MAX) * has[None].float()
    return F.one_hot(codes, 4).float(), expr, y, has


def entropy(y):
    y = y.clamp(1e-7, 1 - 1e-7)
    return -(y * y.log() + (1 - y) * (1 - y).log()).mean()


def motif_effect(p, has):
    expressing = p[: M // 2]
    return (expressing[:, has].mean() - expressing[:, ~has].mean()).item()


def predict(model, seq, expr):
    inputs = build_keys(expr) if isinstance(model, CrossAttnModel) else (expr,)
    return model(seq, *inputs)


def scaled(expr, factor):
    out = expr.clone()
    out[:, PLANTED] *= factor
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name, cls", [("cross_attention", CrossAttnModel), ("adaln", AdaLNModel)])
def test_overfit_planted_motif_and_knockout(name, cls):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    model = cls(N_TF).to(dev)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)
    t0 = time.perf_counter()
    for _ in range(STEPS):
        seq, expr, y, _ = synthetic_batch(g)
        seq, expr, y = seq.to(dev), expr.to(dev), y.to(dev)
        value = loss(predict(model, seq, expr), y)
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    model.eval()
    g = torch.Generator().manual_seed(123)
    losses, floors, effects, effects_half, effects_ko, base_ko = [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            seq, expr, y, has = synthetic_batch(g)
            seq, expr, y, has = seq.to(dev), expr.to(dev), y.to(dev), has.to(dev)
            logits = predict(model, seq, expr)
            p = torch.sigmoid(logits)
            p_half = torch.sigmoid(predict(model, seq, scaled(expr, 0.5)))
            p_ko = torch.sigmoid(predict(model, seq, zero_columns(expr, [PLANTED])))
            losses.append(loss(logits, y).item())
            floors.append(entropy(y).item())
            effects.append(motif_effect(p, has))
            effects_half.append(motif_effect(p_half, has))
            effects_ko.append(motif_effect(p_ko, has))
            base_ko.append(p_ko[: M // 2][:, has].mean().item())

    mean = lambda v: sum(v) / len(v)
    result = {
        "device": dev,
        "torch": torch.__version__,
        "machine": platform.machine(),
        "steps": STEPS,
        "batch_regions": R,
        "batch_units": M,
        "n_tf": N_TF,
        "train_seconds": round(train_s, 1),
        "eval_loss": mean(losses),
        "label_entropy_floor": mean(floors),
        "loss_over_floor": mean(losses) / mean(floors),
        "planted_effect": mean(effects),
        "planted_effect_at_half_expression": mean(effects_half),
        "half_over_full_effect": mean(effects_half) / mean(effects),
        "planted_effect_after_knockout": mean(effects_ko),
        "motif_regions_pred_after_knockout": mean(base_ko),
        "expected_planted_effect": GAIN / 2,
        "base_rate": BASE,
    }
    if os.environ.get("ML4FG_WRITE_RESULTS") == "1":
        recorded = json.loads(OUT.read_text()) if OUT.exists() else {}
        recorded = {k: v for k, v in recorded.items() if k in ("cross_attention", "adaln")}
        recorded[name] = result
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")

    assert result["loss_over_floor"] <= 1.05
    assert result["planted_effect"] > 0.3
    assert 0.4 < result["half_over_full_effect"] < 0.6
    assert abs(result["planted_effect_after_knockout"]) < 0.1 * result["planted_effect"]
