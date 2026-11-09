"""Step 3.2 debug: gradient reach on one real fold 1 chr21 batch, and an overfit run on 16 chr21 regions x all training
metacells with weight decay off, scored on those same pairs against the per-region mean and the label-entropy floor.
The recorded result used the `ml4fg.train` schedule of commit 5602e6b (warmup then cosine decay)."""
import json
import time

import numpy as np
import torch

from ml4fg import train as T
from ml4fg.folds import load_fold
from ml4fg.model import CrossAttnModel
from ml4fg.paths import ROOT
from ml4fg.train_xchrom import device

fold = load_fold(1)
dev = device()
d = T.small_run_data(fold, "chr21", dev)
n_tf = len(fold["metacells"].uns["tfs"])
out = {}

torch.manual_seed(0)
m = CrossAttnModel(n_tf).to(dev).train()
r, u = (torch.from_numpy(i).to(dev) for i in next(T.batches(d["train"].y.shape[1], d["train"].y.shape[0], 0)))
T.bce_loss(T.forward(m, d["train"].seqs[r], d["train"].expr[u]), d["train"].y[u[:, None], r[None]]).backward()
no_grad = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
out["params"] = sum(1 for _ in m.parameters())
out["params_without_gradient"] = no_grad
emb = m.tf_emb.weight.grad.abs().sum(1).cpu()
out["tf_emb_rows_with_gradient"] = int((emb > 0).sum())
out["tf_emb_rows_expressed_in_batch_plus_null"] = int(((d["train"].expr[u] > 0).any(0)).sum().item()) + 1

y = d["train"].y.cpu().numpy()
sub = np.arange(16)
y16 = y[:, sub]
ent = lambda q: float(-(q * np.log(np.clip(q, 1e-7, 1)) + (1 - q) * np.log(np.clip(1 - q, 1e-7, 1))).mean())
rm = np.clip(y16.mean(0, keepdims=True), 1e-7, 1 - 1e-7)
out["overfit"] = {"regions": 16, "units": int(y.shape[0]), "label_entropy_floor": ent(y16),
                  "region_mean_bce": float(-(y16 * np.log(rm) + (1 - y16) * np.log(1 - rm)).mean())}
data = T.Pairs(d["train"].seqs[torch.as_tensor(sub, device=dev)], d["train"].y[:, torch.as_tensor(sub, device=dev)], d["train"].expr)
torch.manual_seed(0)
m = CrossAttnModel(n_tf)
t0 = time.time()
run = T.Trainer(m, data, data, 600 * T.PER_BATCH, 100 * T.PER_BATCH, weight_decay=0.0).run(log=lambda h: print(json.dumps({k: h[k] for k in ("step", "train_bce", "val_bce")}), flush=True))
out["overfit"]["history"] = [{k: h[k] for k in ("step", "train_bce", "val_bce")} for h in run.history]
out["overfit"]["seconds"] = time.time() - t0
print(json.dumps(out, indent=1))
(ROOT / "results" / "phase3" / "small_run_debug.json").write_text(json.dumps(out, indent=1) + "\n")
