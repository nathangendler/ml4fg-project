"""Step 2.5 reduced Mac run: XChrom (RNA PCs) and XChrom given TF input, fold 1, validation numbers only.

Trains on training metacells x a random subset of train-chromosome regions and tracks BCE on validation metacells
x chr16. The gate scores validation metacells x that region subset (the train-chromosome regions the model saw)
against the per-region mean, at the best-chr16 checkpoint and at the last epoch; all train-chromosome regions and
the within-type mean are reported, not gated.
"""
import argparse
import json
import platform

import numpy as np
import torch

from ml4fg import train_xchrom as tx
from ml4fg.baselines import region_mean, type_mean
from ml4fg.folds import load_fold
from ml4fg.metrics import score
from ml4fg.paths import ROOT

p = argparse.ArgumentParser()
p.add_argument("--kinds", nargs="+", default=["rna", "tf"])
p.add_argument("--n-train-regions", type=int, default=512)
p.add_argument("--max-epochs", type=int, default=600)
p.add_argument("--eval-every", type=int, default=10)
p.add_argument("--lr", type=float, default=tx.LR)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

OUT = ROOT / "results" / "phase2" / "xchrom_fold1_val.json"
CKPT = ROOT / "data" / "processed" / "xchrom_fold1"
FOLD = 1

fold = load_fold(FOLD)
data = {kind: tx.gate_data(fold, kind, args.n_train_regions, args.seed) for kind in args.kinds}
d0 = next(iter(data.values()))
cell, fit = d0["cell"], d0["fit"]
types = cell.unit_table["cell_type"].astype(str).to_numpy()
train_types = cell.train_table["cell_type"].astype(str).to_numpy()
assert set(types) <= set(train_types)
sets = {"fit_regions": fit, "all_train_chroms": np.arange(cell.obs.shape[1])}
baseline_pred = {
    "region_mean": region_mean(cell.obs_train, len(types)),
    "type_mean": type_mean(cell.obs_train, train_types, types),
}

dev = tx.device()
config = {
    "n_train_metacells": len(cell.train_units),
    "n_val_metacells": len(cell.units),
    "n_fit_regions": len(fit),
    "n_train_chrom_regions": cell.obs.shape[1],
    "n_chr16_regions": int(data[args.kinds[0]]["val"][1].shape[1]),
    "region_subset_seed": args.seed,
    "max_epochs": args.max_epochs,
    "eval_every_epochs": args.eval_every,
    "early_stopping": "none; the best-chr16 checkpoint and the last epoch are both scored",
    "batch_regions": 128,
}
old = json.loads(OUT.read_text()) if OUT.exists() else {}


def same_protocol(entry):
    """An earlier model entry is kept only if it ran under this config (cell input and lr aside)."""
    run = {k: v for k, v in entry.get("config", {}).items() if k not in ("cell_input", "lr")}
    return run == config


report = {
    "fold": FOLD,
    "scope": "validation metacells x train chromosomes; validation metacells x chr16 for checkpoint selection; no test cells or test chromosomes",
    "gate": "a model passes at a checkpoint when it beats region_mean on bce (lower) and pooled_auroc (higher) on fit_regions",
    "config": config,
    "runtime": {"device": str(dev), "torch": torch.__version__, "machine": platform.machine()},
    "baselines": {name: {b: score(pred[:, cols], cell.obs[:, cols]) for b, pred in baseline_pred.items()} for name, cols in sets.items()},
    "models": {k: m for k, m in old.get("models", {}).items() if same_protocol(m)},
}
if "earlier_runs" in old:
    report["earlier_runs"] = old["earlier_runs"]
print(json.dumps(report["baselines"], indent=2))


def checkpoint_scores(model, d):
    pred = tx.predict(model, d["score_seqs"], d["score_cells"], dev)
    out = {}
    for name, cols in sets.items():
        s = score(pred[:, cols], cell.obs[:, cols])
        for b in baseline_pred:
            base = report["baselines"][name][b]
            s[f"beats_{b}"] = {"bce": s["bce"] < base["bce"], "pooled_auroc": s["pooled_auroc"] > base["pooled_auroc"]}
        out[name] = s
    return out


CKPT.mkdir(parents=True, exist_ok=True)
for kind, d in data.items():
    name = f"xchrom_{kind}" if args.lr == tx.LR else f"xchrom_{kind}_lr{args.lr:g}"
    torch.manual_seed(args.seed)
    model = tx.build(d["train"][2].shape[1])
    best_state, history, _ = tx.train(model, *d["train"], d["val"], dev, args.max_epochs, eval_every=args.eval_every, lr=args.lr, seed=args.seed)
    best_epoch = min(history, key=lambda h: h["val_bce"])["epoch"]
    torch.save(model.state_dict(), CKPT / f"{name}_last.pt")
    torch.save(best_state, CKPT / f"{name}_best.pt")
    entry = {"config": config | {"cell_input": kind, "lr": args.lr}, "n_in": int(d["train"][2].shape[1]), "history": history, "checkpoints": {}}
    entry["checkpoints"]["last"] = {"epoch": history[-1]["epoch"], "scores": checkpoint_scores(model, d)}
    model.load_state_dict(best_state)
    entry["checkpoints"]["best_chr16"] = {"epoch": best_epoch, "scores": checkpoint_scores(model, d)}
    entry["pass"] = {c: all(v["scores"]["fit_regions"]["beats_region_mean"].values()) for c, v in entry["checkpoints"].items()}
    report["models"][name] = entry
    report["result"] = {k: m["pass"] for k, m in report["models"].items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(name, json.dumps(entry["pass"]), flush=True)
