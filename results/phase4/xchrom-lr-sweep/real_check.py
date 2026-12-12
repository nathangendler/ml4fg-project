import json
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, "/Users/nathangendler/vscode/ml4fg-project/src")
from ml4fg import metrics as M, train_xchrom as tx
from ml4fg.folds import load_fold
from ml4fg.grid import grid_cell
from ml4fg.model import loss as bce_loss, region_offsets
from ml4fg.paths import ROOT, fold_root

n_fit, n_steps, zero = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "zero"
torch.set_num_threads(8)
torch.manual_seed(0)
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
cells = cells_all[cell.train_units]
vcells = cells_all[cell.units]
vy = cell.obs[:, fit].astype(np.float32)
mean, offset = (torch.from_numpy(a) for a in region_offsets(y))
st, yt, c, vc = torch.from_numpy(seqs).float(), torch.from_numpy(y), torch.from_numpy(cells), torch.from_numpy(vcells)
print(json.dumps({"y": list(y.shape), "val_y": list(vy.shape), "n_in": cells.shape[1],
                  "cells_sd_over_metacells_mean": float(cells.std(0).mean())}), flush=True)


def ckpt_probe():
    path = ROOT / "data/processed/phase7/pbmc-v2/pbmc/fold1/xchrom_tf/v2-size30-deviation/seed0/ckpt-000010.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    sd = state["model"] if "model" in state else state["state"]["model"]
    m = tx.build(cells.shape[1], deviation=True)
    m.load_state_dict(sd)
    m.eval()
    probe(m, "ckpt-000010")


@torch.no_grad()
def probe(m, tag):
    m.eval()
    norm, lin1, relu, lin2 = m.cell
    h = relu(lin1(norm(vc)))
    emb = lin2(h)
    peaks = m.peak_embedding(st)
    dev = (emb @ peaks.T).numpy()
    logits = dev + offset.numpy()[None]
    s = M.score(M.sigmoid(logits), vy)
    print(json.dumps({"tag": tag, "relu_alive_frac": float((h > 0).any(0).float().mean()),
                      "relu_active_frac": float((h > 0).float().mean()), "h_sd_over_cells": float(h.std(0).mean()),
                      "lin2_w_norm": float(lin2.weight.norm()), "lin2_b_norm": float(lin2.bias.norm()),
                      "lin1_w_norm": float(lin1.weight.norm()), "lin1_b_mean": float(lin1.bias.mean()),
                      "emb_sd_over_cells": float(emb.std(0).mean()), "emb_norm_mean": float(emb.norm(dim=1).mean()),
                      "peaks_norm_mean": float(peaks.norm(dim=1).mean()),
                      "dev_sd_over_cells_mean": float(dev.std(0).mean()), "dev_absmean": float(np.abs(dev).mean()),
                      "val_pearson_mean": s["pearson_mean"], "n_constant_pred": s["n_constant_pred"]}), flush=True)


model = tx.build(cells.shape[1], deviation=True)
if zero:
    torch.nn.init.zeros_(model.cell[-1].weight)
    torch.nn.init.zeros_(model.cell[-1].bias)
probe(model, "init")
model.train()
idx = torch.arange(min(128, n_fit))
logits, mean_logits = model(st[idx], c, offset=offset[idx])
g = torch.sigmoid(logits.detach()) - yt[:, idx]
print(json.dumps({"init_resid_sum_over_cells_absmean": float(g.sum(0).abs().mean()),
                  "init_resid_absmean": float(g.abs().mean())}), flush=True)
dev_loss = bce_loss(logits, yt[:, idx])
model.zero_grad()
dev_loss.backward(retain_graph=True)
g_dev = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None and n.startswith(("cell", "dense", "mean_head"))}
model.zero_grad()
bce_loss(mean_logits, mean[idx]).backward()
g_mean = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None and n.startswith(("cell", "dense", "mean_head"))}
print(json.dumps({"init_grad_norm_deviation_bce": g_dev, "init_grad_norm_mean_bce": g_mean}), flush=True)

opt = torch.optim.Adam(model.parameters(), lr=tx.LR, betas=tx.BETAS, eps=tx.ADAM_EPS)
rng = np.random.default_rng(0)
step = 0
while step < n_steps:
    order = torch.from_numpy(rng.permutation(n_fit))
    for i in range(0, n_fit, 128):
        model.train()
        b = order[i : i + 128].sort().values
        logits, mean_logits = model(st[b], c, offset=offset[b])
        value = bce_loss(logits, yt[:, b])
        l = value + bce_loss(mean_logits, mean[b])
        opt.zero_grad(set_to_none=True)
        l.backward()
        gn = {n: float(p.grad.norm()) for n, p in model.named_parameters() if n.startswith("cell.")}
        for p in model.parameters():
            if p.grad is not None:
                torch.nn.utils.clip_grad_norm_(p, tx.CLIPNORM)
        opt.step()
        step += 1
        if step in (1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 60, 80) or step == n_steps:
            print(json.dumps({"step": step, "train_dev_bce": float(value.detach()), "grad_cell": gn}), flush=True)
            probe(model, f"step{step}")
        if step >= n_steps:
            break
