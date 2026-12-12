"""Step 2.5: train the XChrom port on metacells, with either RNA PCs or the TF vector as cell input."""
import copy
import math
import time

import numpy as np
import torch

from ml4fg import metrics as M
from ml4fg.checkpoint import rng_state, set_rng_state
from ml4fg.folds import tf_cp10k
from ml4fg.grid import grid_cell
from ml4fg.model import loss as bce_loss
from ml4fg.model import region_offsets
from ml4fg.xchrom import XChrom, zero_cell_output

LR, BETAS, ADAM_EPS, CLIPNORM = 0.01, (0.95, 0.9995), 1e-7, 1.0
# The v2 runs, plain and deviation, train at 1e-3: at 0.01 their cell-layer ReLUs die (docs/DEVIATIONS.md).
V2_LR = 1e-3
DECAY_STEPS, DECAY_RATE = 10000, 0.9


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cell_inputs(mc, kind: str, train: np.ndarray) -> np.ndarray:
    """(metacells, n_in) cell input. "rna": member-mean PCs z-scored per PC with training-metacell mean and SD;
    "tf": log1p(CP10k) over the fold's TF list."""
    if kind == "rna":
        pcs = np.asarray(mc.obsm["X_pca"], np.float64)
        mu, sd = pcs[train].mean(0), pcs[train].std(0)
        return ((pcs - mu) / sd).astype(np.float32)
    if kind == "tf":
        return np.log1p(np.asarray(tf_cp10k(mc), np.float64)).astype(np.float32)
    raise ValueError(kind)


def gate_data(fold, kind: str, n_fit: int, seed: int) -> dict:
    """Inputs for the fold's XChrom gate, from the validation grid cells. `fit` holds the positions, within the
    train-chromosome columns of `cell`, of `n_fit` regions drawn with `default_rng(seed)`; the model trains on
    training metacells x those regions and picks its checkpoint on validation metacells x chr16. `score_offset` is
    each train-chromosome region's training-metacell offset, for a deviation model scored on `score_seqs`."""
    cell = grid_cell(fold, "val_metacells_x_train_chroms")
    stop = grid_cell(fold, "val_metacells_x_chr16")
    mc, seqs = fold["metacells"], fold["sequences"]
    cells = cell_inputs(mc, kind, mc.obs["split"].to_numpy() == "train")
    cols = np.where(cell.regions)[0]
    fit = np.sort(np.random.default_rng(seed).choice(len(cols), min(n_fit, len(cols)), replace=False))
    return {
        "cell": cell,
        "fit": fit,
        "train": (seqs[cols[fit]], cell.obs_train[:, fit].astype(np.float32), cells[cell.train_units]),
        "val": (seqs[stop.regions], stop.obs.astype(np.float32), cells[stop.units]),
        "score_seqs": seqs[cols],
        "score_cells": cells[cell.units],
        "score_offset": region_offsets(cell.obs_train)[1],
    }


def keras_init(model: XChrom) -> None:
    """XChrom's Keras initializers: he_normal (truncated normal) for the sequence tower, glorot_uniform and zero bias for the cell and depth layers."""
    for m in list(model.tower.modules()) + [model.dense]:
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear)):
            fan_in = m.weight[0].numel()
            std = math.sqrt(2.0 / fan_in) / 0.87962566103423978
            torch.nn.init.trunc_normal_(m.weight, std=std, a=-2 * std, b=2 * std)
    for m in list(model.cell) + ([model.depth] if model.depth is not None else []):
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.zeros_(m.bias)
    if model.deviation:
        zero_cell_output(model)


def predict_logits(model, seqs, cells, dev, batch=512, offset=None) -> np.ndarray:
    """Logits (metacells, regions); `seqs` is a uint8 one-hot array. A deviation model adds `offset` (regions,), the
    training-metacell offsets, or its mean head's logits where `offset` is None."""
    model.eval()
    c = torch.from_numpy(cells).to(dev)
    o = None if offset is None else torch.from_numpy(offset).to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            s = torch.from_numpy(seqs[i : i + batch]).to(dev).float()
            if model.deviation:
                logits = model(s, c, offset=None if o is None else o[i : i + batch])[0]
            else:
                logits = model(s, c)
            out.append(logits.cpu().numpy())
    return np.concatenate(out, 1)


def predict(model, seqs, cells, dev, offset=None) -> np.ndarray:
    """Predicted fraction open (metacells, regions)."""
    return M.sigmoid(predict_logits(model, seqs, cells, dev, offset=offset))


def train(model, seqs, y, cells, val, dev, max_epochs, eval_every=1, patience=None, lr=LR, batch=128, seed=0, log=print,
          checkpoints=None, max_hours=None, pearson=False):
    """Train on (training metacells x `seqs` regions) with BCE against fraction open `y` (metacells, regions),
    computing BCE on `val` = (seqs, y, cells) or (seqs, y, cells, offset) every `eval_every` epochs and after the
    last; with `pearson`, also its mean per-region Pearson (`val_pearson`, reported only). With a `patience`, stops
    after that many evaluations without a new lowest validation BCE; with `max_hours`, after the first epoch that
    brings the hours spent in this loop, counted across resumes, to that many. Given `Checkpoints`, saves the full
    state after every epoch and first resumes from the newest one that loads (step 4.2). Leaves `model` at its last
    epoch; returns the state dict with the lowest validation BCE (None if stopped by the budget before an evaluation),
    the history, and what stopped the run: "patience", "backstop" (max_epochs) or "budget".
    A deviation model trains on `y`'s per-region mean and offset (`region_offsets`; `y` holds only training
    metacells): BCE of offset + deviation against `y` plus BCE of its mean head against the mean (`train_bce` records
    the first), and is validated with `val`'s offset, or its mean head's where `val` has none."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=BETAS, eps=ADAM_EPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: DECAY_RATE ** (step / DECAY_STEPS))
    c = torch.from_numpy(cells).to(dev)
    yt = torch.from_numpy(y).to(dev)
    st = torch.from_numpy(seqs).to(dev)
    if model.deviation:
        mean, offset = (torch.from_numpy(a).to(dev) for a in region_offsets(y))
    config = {"lr": lr, "batch": batch, "seed": seed, "y_shape": y.shape}
    s = {"epoch": 0, "best": math.inf, "best_state": None, "history": [], "stale": 0, "total": 0.0, "n": 0, "seconds": 0.0,
         "hours": 0.0}
    state = checkpoints.latest() if checkpoints is not None else None
    if state is not None:
        assert state["config"] == config, f"checkpoint {state['config']} does not match this run's {config}"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.bit_generator.state = state["sampler"]
        set_rng_state(state["rng"])
        s = state["loop"]

    def stopped_by():
        if patience is not None and s["stale"] >= patience:
            return "patience"
        if s["epoch"] >= max_epochs:
            return "backstop"
        if max_hours is not None and s["hours"] >= max_hours:
            return "budget"
        return None

    clock = time.monotonic()
    while stopped_by() is None:
        t0 = time.time()
        s["epoch"] += 1
        epoch = s["epoch"]
        model.train()
        order = torch.from_numpy(rng.permutation(len(seqs))).to(dev)
        total = torch.zeros((), device=dev)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch].sort().values
            if model.deviation:
                logits, mean_logits = model(st[idx].float(), c, offset=offset[idx])
                value = bce_loss(logits, yt[:, idx])
                l = value + bce_loss(mean_logits, mean[idx])
            else:
                value = l = bce_loss(model(st[idx].float(), c), yt[:, idx])
            opt.zero_grad(set_to_none=True)
            l.backward()
            for p in model.parameters():
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_(p, CLIPNORM)
            opt.step()
            sched.step()
            total = total + value.detach() * len(idx)
        s["total"], s["n"] = s["total"] + total.item(), s["n"] + len(seqs)
        s["seconds"] += time.time() - t0
        if not (epoch % eval_every and epoch != max_epochs):
            val_logits = predict_logits(model, val[0], val[2], dev, offset=val[3] if len(val) > 3 else None)
            val_bce = bce_loss(torch.from_numpy(val_logits), torch.from_numpy(val[1])).item()
            s["history"].append({"epoch": epoch, "train_bce": s["total"] / s["n"], "val_bce": val_bce, "seconds": s["seconds"]}
                                | ({"val_pearson": M.score(M.sigmoid(val_logits), val[1])["pearson_mean"]} if pearson else {}))
            log(s["history"][-1])
            s["total"], s["n"], s["seconds"] = 0.0, 0, 0.0
            if val_bce < s["best"]:
                s["best"], s["best_state"], s["stale"] = val_bce, copy.deepcopy(model.state_dict()), 0
            else:
                s["stale"] += 1
        now = time.monotonic()
        s["hours"], clock = s["hours"] + (now - clock) / 3600, now
        if checkpoints is not None:
            checkpoints.save(copy.deepcopy({"config": config, "model": model.state_dict(), "opt": opt.state_dict(),
                                            "sched": sched.state_dict(), "sampler": rng.bit_generator.state,
                                            "rng": rng_state(), "loop": s}))
    assert s["best_state"] is not None or stopped_by() == "budget", "no finite validation BCE"
    return s["best_state"], s["history"], stopped_by()


def build(n_in: int, deviation=False) -> XChrom:
    model = XChrom(n_in, deviation=deviation)
    keras_init(model)
    return model
