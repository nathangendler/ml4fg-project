import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ml4fg.model import AdaLNModel, CrossAttnModel, build_keys, loss

OUT = Path(__file__).resolve().parents[1] / "results" / "trackM" / "memory_mps.json"
N_TF = 406
REGIONS, UNITS = 16, 64
MAX_EXPRESSED = 387
TIMED_STEPS = 3


def real_size_batch(dev):
    g = torch.Generator().manual_seed(0)
    seq = F.one_hot(torch.randint(0, 4, (REGIONS, 1344), generator=g), 4).float()
    n = torch.randint(250, MAX_EXPRESSED + 1, (UNITS,), generator=g)
    n[0] = MAX_EXPRESSED
    expr = torch.zeros(UNITS, N_TF)
    for i in range(UNITS):
        tfs = torch.randperm(N_TF, generator=g)[: n[i]]
        expr[i, tfs] = torch.log1p(1 + torch.rand(int(n[i]), generator=g) * 50)
    y = torch.rand(UNITS, REGIONS, generator=g)
    return seq.to(dev), expr.to(dev), y.to(dev)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="M.3 is checked on MPS")
def test_real_size_amp_step_on_mps():
    dev = "mps"
    seq, expr, y = real_size_batch(dev)
    key_idx, key_bias = build_keys(expr)
    assert key_idx.shape == (UNITS, 392)
    assert torch.isfinite(key_bias).sum(1).max().item() == MAX_EXPRESSED + 1
    result = {"torch": torch.__version__, "device": dev, "amp": "fp16", "regions": REGIONS, "units": UNITS,
              "n_tf": N_TF, "keys_with_null": MAX_EXPRESSED + 1, "keys_padded": key_idx.shape[1], "models": {}}
    for name, cls, inputs in [("cross_attention", CrossAttnModel, (key_idx, key_bias)), ("adaln", AdaLNModel, (expr,))]:
        torch.manual_seed(0)
        torch.mps.empty_cache()
        model = cls(N_TF).to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), 1e-4)
        scaler = torch.amp.GradScaler(dev)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=torch.float16):
                out = model(seq, *inputs)
            value = loss(out, y)
            scaler.scale(value).backward()
            scaler.step(opt)
            scaler.update()
            torch.mps.synchronize()
            return out, value

        scale = scaler.get_scale()
        before = [p.detach().clone() for p in model.parameters()]
        times = []
        for _ in range(TIMED_STEPS + 1):
            t0 = time.perf_counter()
            out, value = step()
            times.append(time.perf_counter() - t0)
            assert scaler.get_scale() == scale
        moved = [not torch.equal(b, p) for b, p in zip(before, model.parameters()) if p.grad is not None and p.grad.any()]
        assert moved and all(moved)
        assert out.shape == (UNITS, REGIONS) and out.dtype == torch.float16
        assert torch.isfinite(value)
        median = statistics.median(times[1:])
        result["models"][name] = {
            "first_step_s": round(times[0], 3),
            "median_step_s": round(median, 3),
            "pairs_per_s": round(REGIONS * UNITS / median),
            "mps_driver_allocated_GB": round(torch.mps.driver_allocated_memory() / 1e9, 2),
            "loss": value.item(),
        }
        del model, opt, scaler
    if os.environ.get("ML4FG_WRITE_RESULTS") == "1":
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, indent=1) + "\n")
