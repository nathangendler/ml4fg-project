"""Step 3.2 small real run: the cross-attention model on fold 1, training metacells x one train chromosome's regions.

The gate scores validation metacells x that chromosome's regions against the per-region mean (BCE and pooled
AUROC), at the best validation-metacells x chr16 checkpoint and at the last step; the within-type mean is reported,
not gated. Validation numbers only. The defaults are the recorded run.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from ml4fg import train as T
from ml4fg.baselines import region_mean, type_mean
from ml4fg.folds import load_fold
from ml4fg.grid import grid_cell
from ml4fg.metrics import score, sigmoid
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.paths import ROOT
from ml4fg.train_xchrom import cell_inputs, device

MODELS = {"cross_attention": CrossAttnModel, "adaln": AdaLNModel}

p = argparse.ArgumentParser()
p.add_argument("--chrom", default="chr21")
p.add_argument("--n-regions", type=int, default=None, help="train on a random subset of the chromosome's regions")
p.add_argument("--models", nargs="+", default=["cross_attention"], choices=list(MODELS))
p.add_argument("--max-pairs", type=int, default=2_867_200)
p.add_argument("--eval-every-pairs", type=int, default=573_440)
p.add_argument("--patience", type=int, default=None)
p.add_argument("--lr", type=float, default=T.LR)
p.add_argument("--weight-decay", type=float, default=T.WEIGHT_DECAY)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=str(ROOT / "results" / "phase3" / "small_run_fold1.json"))
args = p.parse_args()

FOLD = 1
CKPT = ROOT / "data" / "processed" / "phase3"

fold = load_fold(FOLD)
mc, seqs = fold["metacells"], fold["sequences"]
cell = grid_cell(fold, "val_metacells_x_train_chroms")
stop = grid_cell(fold, "val_metacells_x_chr16")
cols = np.where(cell.regions)[0]
on_chrom = np.where(fold["regions"]["chrom"].to_numpy()[cols] == args.chrom)[0]
assert len(on_chrom), f"{args.chrom} is not a train chromosome"
fit = on_chrom if args.n_regions is None else np.sort(np.random.default_rng(args.seed).choice(on_chrom, args.n_regions, replace=False))
sets = {"fit_regions": fit, "chrom_regions": on_chrom}
expr = cell_inputs(mc, "tf", mc.obs["split"].to_numpy() == "train")
dev = device()
data = T.Pairs.of(seqs[cols[fit]], cell.obs_train[:, fit], expr[cell.train_units], dev)
val = T.Pairs.of(seqs[stop.regions], stop.obs, expr[stop.units], dev)
score_on = T.Pairs.of(seqs[cols[on_chrom]], cell.obs[:, on_chrom], expr[cell.units], dev)
in_chrom = {name: np.searchsorted(on_chrom, c) for name, c in sets.items()}

types = cell.unit_table["cell_type"].astype(str).to_numpy()
train_types = cell.train_table["cell_type"].astype(str).to_numpy()
assert set(types) <= set(train_types)
baseline_pred = {
    "region_mean": region_mean(cell.obs_train[:, on_chrom], len(types)),
    "type_mean": type_mean(cell.obs_train[:, on_chrom], train_types, types),
}
baselines = {name: {b: score(pred[:, c], cell.obs[:, on_chrom][:, c]) for b, pred in baseline_pred.items()} for name, c in in_chrom.items()}
train_region_mean_bce = score(region_mean(cell.obs_train[:, fit], len(train_types)), cell.obs_train[:, fit])["bce"]
n_fit = len(fit)
config = {
    "chrom": args.chrom,
    "n_chrom_regions": len(on_chrom),
    "n_fit_regions": n_fit,
    "n_train_metacells": len(cell.train_units),
    "n_val_metacells": len(cell.units),
    "n_chr16_regions": int(stop.obs.shape[1]),
    "batch": {"regions": T.REGIONS, "units": T.UNITS},
    "max_pairs": args.max_pairs,
    "steps": args.max_pairs // (T.REGIONS * T.UNITS),
    "region_visits": args.max_pairs // (T.REGIONS * T.UNITS) * T.REGIONS / n_fit,
    "passes_over_pairs": args.max_pairs / (n_fit * len(cell.train_units)),
    "eval_every_pairs": args.eval_every_pairs,
    "patience": args.patience,
    "lr": args.lr,
    "weight_decay": args.weight_decay,
    "warmup": T.WARMUP,
    "clip_norm": T.CLIP_NORM,
    "seed": args.seed,
}
report = {
    "fold": FOLD,
    "scope": "validation metacells x one train chromosome's regions (gate); validation metacells x chr16 (checkpoint selection); no test cells or test chromosomes",
    "gate": "a model passes at a checkpoint when it beats region_mean on bce (lower) and pooled_auroc (higher) on fit_regions",
    "config": config,
    "runtime": {"device": str(dev), "torch": torch.__version__, "machine": platform.machine()},
    "baselines": baselines,
    "train_pairs_region_mean_bce": train_region_mean_bce,
    "models": {},
}
print(json.dumps(config), json.dumps(baselines["fit_regions"]["region_mean"]), flush=True)


def checkpoint_scores(model):
    pred = sigmoid(T.predict_logits(model, score_on))
    out = {"train_pairs_bce": T.val_bce(model, data)}
    for name, c in in_chrom.items():
        s = score(pred[:, c], score_on.y.cpu().numpy()[:, c])
        s["beats"] = {b: {"bce": s["bce"] < v["bce"], "pooled_auroc": s["pooled_auroc"] > v["pooled_auroc"]} for b, v in baselines[name].items()}
        out[name] = s
    return out


CKPT.mkdir(parents=True, exist_ok=True)
for name in args.models:
    torch.manual_seed(args.seed)
    model = MODELS[name](len(mc.uns["tfs"]))
    t0 = time.time()
    best_state, history = T.train(model, data, val, args.max_pairs, args.eval_every_pairs, args.patience, args.lr,
                                  args.weight_decay, args.seed, log=lambda h: print(name, json.dumps(h), flush=True))
    entry = {"train_seconds": time.time() - t0, "history": history, "checkpoints": {}}
    torch.save(model.state_dict(), CKPT / f"{name}_{args.chrom}_last.pt")
    torch.save(best_state, CKPT / f"{name}_{args.chrom}_best.pt")
    entry["checkpoints"]["last"] = {"step": history[-1]["step"], "scores": checkpoint_scores(model)}
    model.load_state_dict(best_state)
    entry["checkpoints"]["best_chr16"] = {"step": min(history, key=lambda h: h["val_bce"])["step"], "scores": checkpoint_scores(model)}
    entry["pass"] = {c: all(v["scores"]["fit_regions"]["beats"]["region_mean"].values()) for c, v in entry["checkpoints"].items()}
    report["models"][name] = entry
    print(name, json.dumps(entry["pass"]), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
