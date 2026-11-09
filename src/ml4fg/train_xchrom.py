"""Step 2.5: train the XChrom port on metacells, with either RNA PCs or the TF vector as cell input."""
import copy
import math
import time

import numpy as np
import torch

from ml4fg.folds import fraction_open, tf_cp10k
from ml4fg.model import loss as bce_loss
from ml4fg.xchrom import XChrom

LR, BETAS, ADAM_EPS, CLIPNORM = 0.01, (0.95, 0.9995), 1e-7, 1.0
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


def targets(mc, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return fraction_open(mc)[rows][:, cols].toarray().astype(np.float32)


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


def predict_logits(model, seqs, cells, dev, batch=512) -> np.ndarray:
    """Logits (metacells, regions); `seqs` is a uint8 one-hot array."""
    model.eval()
    c = torch.from_numpy(cells).to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            out.append(model(torch.from_numpy(seqs[i : i + batch]).to(dev).float(), c).cpu().numpy())
    return np.concatenate(out, 1)


def predict(model, seqs, cells, dev) -> np.ndarray:
    """Predicted fraction open (metacells, regions)."""
    return 1 / (1 + np.exp(-predict_logits(model, seqs, cells, dev).astype(np.float64)))


def train(model, seqs, y, cells, val, dev, max_epochs, patience, batch=128, seed=0, log=print):
    """Train on (training metacells x `seqs` regions) with BCE against fraction open `y` (metacells, regions).
    Early stopping on BCE over `val` = (seqs, y, cells). Returns the best-validation model and its history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS, eps=ADAM_EPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: DECAY_RATE ** (step / DECAY_STEPS))
    c = torch.from_numpy(cells).to(dev)
    yt = torch.from_numpy(y).to(dev)
    st = torch.from_numpy(seqs).to(dev)
    best, best_state, bad, history = math.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        t0, total = time.time(), torch.zeros((), device=dev)
        order = torch.from_numpy(rng.permutation(len(seqs))).to(dev)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch].sort().values
            l = bce_loss(model(st[idx].float(), c), yt[:, idx])
            opt.zero_grad(set_to_none=True)
            l.backward()
            for p in model.parameters():
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_(p, CLIPNORM)
            opt.step()
            sched.step()
            total += l.detach() * len(idx)
        val_bce = bce_loss(torch.from_numpy(predict_logits(model, val[0], val[2], dev)), torch.from_numpy(val[1])).item()
        history.append({"epoch": epoch + 1, "train_bce": total.item() / len(seqs), "val_bce": val_bce, "seconds": time.time() - t0})
        log(history[-1])
        if val_bce < best:
            best, best_state, bad = val_bce, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def build(n_in: int) -> XChrom:
    model = XChrom(n_in)
    keras_init(model)
    return model
