"""Steps 3.1 and 4.3: train the cross-attention model or the adaLN control on metacells.

Each batch is REGIONS x UNITS training (metacell, region) pairs. `Trunk.run` runs the stem once on the batch's
regions and expands its tokens across units. Training length is capped in pairs seen; BCE on validation
metacells x chr16 picks the best checkpoint and, given a patience, stops the run."""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from ml4fg.model import CrossAttnModel, build_keys
from ml4fg.model import loss as bce_loss

REGIONS, UNITS = 16, 64
LR, WEIGHT_DECAY, WARMUP, CLIP_NORM = 1e-3, 0.01, 0.05, 1.0


@dataclass
class Pairs:
    """Units x regions on one device: seqs (R, 1344, 4) uint8 one-hot, y (M, R) fraction open, expr (M, n_tf) log1p(CP10k)."""
    seqs: torch.Tensor
    y: torch.Tensor
    expr: torch.Tensor

    @classmethod
    def of(cls, seqs, y, expr, dev):
        t = lambda a, dtype: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
        return cls(t(seqs, torch.uint8), t(y, torch.float32), t(expr, torch.float32))


class Stream:
    """Draws from 0..n-1 in successive random permutations, so every index is drawn once per n draws and any 2n - 1
    consecutive draws hold every index. Indices left over from one permutation that start a batch are moved to the
    end of the next permutation, so a batch never repeats an index."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng, self.order = n, rng, np.empty(0, np.int64)

    def take(self, k: int) -> np.ndarray:
        assert k <= self.n
        out, self.order = self.order[:k], self.order[k:]
        if len(out) < k:
            perm = self.rng.permutation(self.n)
            used = np.isin(perm, out)
            perm = np.concatenate([perm[~used], perm[used]])
            need = k - len(out)
            out, self.order = np.concatenate([out, perm[:need]]), perm[need:]
        return out


def batches(n_regions: int, n_units: int, rng: np.random.Generator):
    """Endless (region indices, unit indices) per batch: REGIONS regions and UNITS units, each from its own Stream,
    so every unit has the same draw rate and each cell type is drawn in proportion to its metacell count."""
    regions, units = Stream(n_regions, rng), Stream(n_units, rng)
    while True:
        yield regions.take(REGIONS), units.take(UNITS)


def forward(model, seqs, expr):
    """Logits (units, regions) from uint8 one-hot seqs and log1p(CP10k) expr."""
    inputs = build_keys(expr) if isinstance(model, CrossAttnModel) else (expr,)
    return model(seqs.float(), *inputs)


@torch.no_grad()
def predict_logits(model, data: Pairs, regions=32, units=64) -> np.ndarray:
    """Logits (units, regions) in eval mode, in chunks of `regions` x `units`."""
    model.eval()
    M, R = data.y.shape
    amp = data.seqs.device.type == "cuda"
    out = np.empty((M, R), np.float32)
    for i in range(0, R, regions):
        for j in range(0, M, units):
            with torch.autocast(data.seqs.device.type, torch.float16, enabled=amp):
                out[j : j + units, i : i + regions] = forward(model, data.seqs[i : i + regions], data.expr[j : j + units]).float().cpu().numpy()
    return out


def val_bce(model, data: Pairs) -> float:
    return bce_loss(torch.from_numpy(predict_logits(model, data)), data.y.cpu()).item()


def warmup_cosine(steps: int):
    """LR factor for the step after `s` scheduler steps: linear warmup over the first WARMUP of the steps, then cosine
    decay that would reach 0 one step after the last."""
    warm = max(1, round(WARMUP * steps))
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))


def train(model, data: Pairs, val: Pairs, max_pairs: int, eval_every_pairs: int, patience=None, lr=LR,
          weight_decay=WEIGHT_DECAY, seed=0, log=print):
    """Train on `data` (training metacells x training regions) for max_pairs // (REGIONS x UNITS) steps, AdamW with a
    linear warmup and cosine decay over those steps, global gradient-norm clip, fp16 autocast on CUDA only. BCE on `val` every
    `eval_every_pairs` and after the last step; with a patience, stops after that many evaluations without a new best.
    Leaves `model` at its last step; returns the CPU state dict with the lowest validation BCE and the history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = data.seqs.device
    amp = dev.type == "cuda"
    model.to(dev)
    per_batch = REGIONS * UNITS
    steps, every = max_pairs // per_batch, max(1, eval_every_pairs // per_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(steps))
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    draws = batches(data.y.shape[1], data.y.shape[0], rng)
    best, best_state, bad, history = math.inf, None, 0, []
    t0, total, n = time.time(), torch.zeros((), device=dev), 0
    for step in range(1, steps + 1):
        model.train()
        r, u = (torch.from_numpy(i).to(dev) for i in next(draws))
        with torch.autocast(dev.type, torch.float16, enabled=amp):
            logits = forward(model, data.seqs[r], data.expr[u])
        value = bce_loss(logits, data.y[u[:, None], r[None]])
        opt.zero_grad(set_to_none=True)
        scaler.scale(value).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        scaler.step(opt)
        scaler.update()
        sched.step()
        total, n = total + value.detach(), n + 1
        if step % every and step != steps:
            continue
        train_bce = total.item() / n
        seconds = time.time() - t0
        v = val_bce(model, val)
        history.append({"step": step, "pairs": step * per_batch, "train_bce": train_bce, "val_bce": v,
                        "lr": sched.get_last_lr()[0], "train_pairs_per_s": n * per_batch / seconds, "seconds": time.time() - t0})
        log(history[-1])
        t0, total, n = time.time(), torch.zeros((), device=dev), 0
        if v < best:
            best, best_state, bad = v, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, 0
        elif patience is not None:
            bad += 1
            if bad >= patience:
                break
    assert best_state is not None, "no finite validation BCE"
    return best_state, history
