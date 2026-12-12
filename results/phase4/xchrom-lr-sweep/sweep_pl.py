import json
import sys
import time

import h5py
import numpy as np
import torch

from ml4fg import metrics as M, train_xchrom as tx
from ml4fg.folds import load_fold
from ml4fg.grid import grid_cell
from ml4fg.model import loss as bce_loss, region_offsets
from ml4fg.paths import fold_root

labels, seed, n_fit, n_steps = sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
PROBES = {0, 1, 3, 10, 20, 40, 64, 100, 128, 160, n_steps}
dev = torch.device(sys.argv[5] if len(sys.argv) > 5 else "mps")
torch.set_num_threads(8)
root = fold_root("v2", 30, 1)
fold = load_fold(1, sequences=False, root=root)
mc = fold["metacells"]
cell = grid_cell(fold, "val_metacells_x_train_chroms")
cells_all = tx.cell_inputs(mc, "tf", mc.obs["split"].to_numpy() == "train")
cols = np.where(cell.regions)[0]
fit = np.sort(np.random.default_rng(0).choice(len(cols), n_fit, replace=False))
with h5py.File(root / "sequences.h5") as h:
    seqs = h["onehot"][cols[fit]]
y = cell.obs_train[:, fit].astype(np.float32)
vy = cell.obs[:, fit].astype(np.float32)
mean, offset = (torch.from_numpy(a).to(dev) for a in region_offsets(y))
st = torch.from_numpy(seqs).float().to(dev)
yt = torch.from_numpy(y).to(dev)
c = torch.from_numpy(cells_all[cell.train_units]).to(dev)
vc = torch.from_numpy(cells_all[cell.units]).to(dev)


def make(label):
    torch.manual_seed(seed)
    model = tx.build(c.shape[1], deviation=label not in ("P", "PL"))
    last = model.cell[-1]
    if label in ("Z", "W", "L", "K"):
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
    elif label == "S":
        torch.nn.init.normal_(last.weight, std=1e-3)
        torch.nn.init.zeros_(last.bias)
    if label == "K":
        model.cell[2] = torch.nn.LeakyReLU(0.01)
    lr = 1e-3 if label in ("L", "PL") else tx.LR
    warm = label in ("W", "W+R")
    return model.to(dev), lr, warm


@torch.no_grad()
def probe(model, label, step):
    model.eval()
    norm, lin1, _, _ = model.cell
    alive = int((lin1(norm(vc)) > 0).any(0).sum())
    out = []
    for i in range(0, n_fit, 512):
        s = st[i : i + 512]
        logits = model(s, vc, offset=offset[i : i + 512])[0] if model.deviation else model(s, vc)
        out.append(logits.cpu().numpy())
    score = M.score(M.sigmoid(np.concatenate(out, 1)), vy)
    print(json.dumps({"label": label, "seed": seed, "step": step, "alive": alive, "pearson": score["pearson_mean"],
                      "n_constant": score["n_constant_pred"]}), flush=True)


for label in labels:
    t = time.time()
    model, lr, warm = make(label)
    probe(model, label, 0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=tx.BETAS, eps=tx.ADAM_EPS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 100) if warm else 1.0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    step = 0
    while step < n_steps:
        order = torch.from_numpy(rng.permutation(n_fit)).to(dev)
        for i in range(0, n_fit, 128):
            model.train()
            b = order[i : i + 128].sort().values
            if model.deviation:
                logits, mean_logits = model(st[b], c, offset=offset[b])
                l = bce_loss(logits, yt[:, b]) + bce_loss(mean_logits, mean[b])
            else:
                l = bce_loss(model(st[b], c), yt[:, b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            for p in model.parameters():
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_(p, tx.CLIPNORM)
            opt.step()
            sched.step()
            step += 1
            if step in PROBES:
                probe(model, label, step)
            if step >= n_steps:
                break
    print(json.dumps({"label": label, "seconds": round(time.time() - t, 1)}), flush=True)
