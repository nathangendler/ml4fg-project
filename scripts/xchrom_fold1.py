"""Step 2.5 reduced Mac run: XChrom (RNA PCs) and XChrom given TF input, fold 1, validation numbers only.

Trains on training metacells x a random subset of train-chromosome regions, early-stops on validation metacells x chr16,
and scores validation metacells x train chromosomes against the per-region mean (gate) and the within-type mean (reported).
"""
import argparse
import json
import platform

import numpy as np
import torch

from ml4fg import train_xchrom as tx
from ml4fg.baselines import region_mean, type_mean
from ml4fg.metrics import score
from ml4fg.folds import load_fold
from ml4fg.paths import ROOT

p = argparse.ArgumentParser()
p.add_argument("--kinds", nargs="+", default=["rna", "tf"])
p.add_argument("--n-train-regions", type=int, default=16384)
p.add_argument("--max-epochs", type=int, default=15)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

OUT = ROOT / "results" / "phase2" / "xchrom_fold1_val.json"
CKPT = ROOT / "data" / "processed" / "xchrom_fold1"
FOLD = 1

fold = load_fold(FOLD)
mc, regions, seqs = fold["metacells"], fold["regions"], fold["sequences"]
split = mc.obs["split"].values
train_mc, val_mc = np.where(split == "train")[0], np.where(split == "val")[0]
train_chrom = np.where(regions["split"].values == "train")[0]
chr16 = np.where(regions["split"].values == "val")[0]
rng = np.random.default_rng(args.seed)
fit_regions = np.sort(rng.choice(train_chrom, min(args.n_train_regions, len(train_chrom)), replace=False))

obs_train_fit = tx.targets(mc, train_mc, fit_regions)
obs_train_all = tx.targets(mc, train_mc, train_chrom)
obs_val_fit = tx.targets(mc, val_mc, fit_regions)
obs_val_all = tx.targets(mc, val_mc, train_chrom)
obs_val_chr16 = tx.targets(mc, val_mc, chr16)
fit_in_all = np.searchsorted(train_chrom, fit_regions)

types = mc.obs["cell_type"].astype(str).values
assert set(types[val_mc]) <= set(types[train_mc])
region_mean_all = region_mean(obs_train_all, len(val_mc))
type_mean_all = type_mean(obs_train_all, types[train_mc], types[val_mc])

sets = {
    "fit_regions": (fit_in_all, obs_val_fit),
    "all_train_chroms": (np.arange(len(train_chrom)), obs_val_all),
}
dev = tx.device()
report = json.loads(OUT.read_text()) if OUT.exists() else {}
report.update({
    "fold": FOLD,
    "scope": "validation metacells x train chromosomes; early stopping on validation metacells x chr16; no test cells or test chromosomes",
    "gate": "each model beats region_mean on bce (lower) and pooled_auroc (higher) on fit_regions",
    "config": {
        "n_train_metacells": len(train_mc),
        "n_val_metacells": len(val_mc),
        "n_fit_regions": len(fit_regions),
        "n_train_chrom_regions": len(train_chrom),
        "n_chr16_regions": len(chr16),
        "region_subset_seed": args.seed,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_regions": 128,
        "lr": tx.LR,
        "device": str(dev),
        "torch": torch.__version__,
        "machine": platform.machine(),
    },
    "baselines": {
        name: {
            "region_mean": score(region_mean_all[:, cols], obs),
            "type_mean": score(type_mean_all[:, cols], obs),
        }
        for name, (cols, obs) in sets.items()
    },
})
report.setdefault("models", {})
print(json.dumps(report["baselines"], indent=2))

CKPT.mkdir(parents=True, exist_ok=True)
for kind in args.kinds:
    cells = tx.cell_inputs(mc, kind, split == "train")
    model = tx.build(cells.shape[1])
    model, history = tx.train(
        model, seqs[fit_regions], obs_train_fit, cells[train_mc], (seqs[chr16], obs_val_chr16, cells[val_mc]),
        dev, args.max_epochs, args.patience, seed=args.seed,
    )
    torch.save(model.state_dict(), CKPT / f"xchrom_{kind}.pt")
    pred_all = tx.predict(model, seqs[train_chrom], cells[val_mc], dev)
    entry = {"cell_input": kind, "n_in": int(cells.shape[1]), "history": history,
             "best_val_chr16_bce": min(h["val_bce"] for h in history), "scores": {}}
    for name, (cols, obs) in sets.items():
        s = score(pred_all[:, cols], obs)
        base = report["baselines"][name]
        s["beats_region_mean"] = {"bce": s["bce"] < base["region_mean"]["bce"],
                                  "pooled_auroc": s["pooled_auroc"] > base["region_mean"]["pooled_auroc"]}
        s["beats_type_mean"] = {"bce": s["bce"] < base["type_mean"]["bce"],
                                "pooled_auroc": s["pooled_auroc"] > base["type_mean"]["pooled_auroc"]}
        entry["scores"][name] = s
    entry["pass"] = all(entry["scores"]["fit_regions"]["beats_region_mean"].values())
    report["models"][f"xchrom_{kind}"] = entry
    report["result"] = {k: "pass" if m["pass"] else "fail" for k, m in report["models"].items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(kind, json.dumps(entry["scores"], indent=2))
