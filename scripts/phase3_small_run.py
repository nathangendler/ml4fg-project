"""Step 3.2 small real run: the cross-attention model on fold 1, training metacells x all chr21 regions.

The gate scores validation metacells x the chr21 regions against the per-region mean (BCE and pooled AUROC). The
result of record is the best validation-metacells x chr16 checkpoint, the step 4.3 selection rule; the last step is a
diagnostic; by owner decision the gate counts as passed on the last step (`OWNER_DECISION`). The within-type mean is
reported, not gated. Validation numbers only. The recorded run used the `ml4fg.train` schedule of commit 5602e6b
(warmup then cosine decay), so a rerun at a later commit trains with the current schedule. A rerun writes
`small_run_fold1_rerun.json` and leaves the result of record, `small_run_fold1.json`, as it is.
"""
import json
import platform
import time

import torch

from ml4fg import train as T
from ml4fg.baselines import region_mean, type_mean
from ml4fg.folds import load_fold
from ml4fg.metrics import score, sigmoid
from ml4fg.model import CrossAttnModel
from ml4fg.paths import ROOT
from ml4fg.train_xchrom import device

FOLD, CHROM, SEED = 1, "chr21", 0
MAX_PAIRS, EVAL_EVERY_PAIRS = 2_867_200, 573_440
OUT = ROOT / "results" / "phase3" / "small_run_fold1_rerun.json"
OWNER_DECISION = ("Owner decision, docs/DECISIONS.md line of 2026-11-09 'Owner decision, step 3.2 gate': the gate counts as passed on the "
                  "last-step diagnostic, as a single-chromosome sanity check; the best_chr16 failure stands in the record.")
CKPT = ROOT / "data" / "processed" / "phase3"

fold = load_fold(FOLD)
dev = device()
d = T.small_run_data(fold, CHROM, dev)
cell, on = d["cell"], d["regions"]
obs = cell.obs[:, on]
types = cell.unit_table["cell_type"].astype(str).to_numpy()
train_types = cell.train_table["cell_type"].astype(str).to_numpy()
assert set(types) <= set(train_types)
baselines = {
    "region_mean": score(region_mean(cell.obs_train[:, on], len(types)), obs),
    "type_mean": score(type_mean(cell.obs_train[:, on], train_types, types), obs),
}
n_regions, n_train = len(on), len(cell.train_units)
config = {
    "chrom": CHROM,
    "n_regions": n_regions,
    "n_train_metacells": n_train,
    "n_val_metacells": len(cell.units),
    "n_chr16_regions": int(d["chr16"].y.shape[1]),
    "batch": {"regions": T.REGIONS, "units": T.UNITS},
    "max_pairs": MAX_PAIRS,
    "steps": MAX_PAIRS // T.PER_BATCH,
    "region_visits": MAX_PAIRS // T.PER_BATCH * T.REGIONS / n_regions,
    "passes_over_pairs": MAX_PAIRS / (n_regions * n_train),
    "eval_every_pairs": EVAL_EVERY_PAIRS,
    "patience": None,
    "lr": T.LR,
    "weight_decay": T.WEIGHT_DECAY,
    "weight_decay_excludes": "norms, biases, embeddings",
    "warmup_steps": T.WARMUP_STEPS,
    "plateau_evals": T.PLATEAU_EVALS,
    "min_lr": T.MIN_LR,
    "clip_norm": T.CLIP_NORM,
    "bn_recompute_regions": min(T.BN_REGIONS, n_regions),
    "seed": SEED,
}
report = {
    "fold": FOLD,
    "scope": "validation metacells x chr21 regions (gate, and gate_bce in history); validation metacells x chr16 (checkpoint selection); no test cells or test chromosomes",
    "gate": "the best_chr16 checkpoint passes when it beats region_mean on bce (lower) and pooled_auroc (higher); last is a diagnostic",
    "owner_decision": OWNER_DECISION,
    "config": config,
    "runtime": {"device": str(dev), "torch": torch.__version__, "machine": platform.machine()},
    "baselines": baselines,
    "train_pairs_region_mean_bce": score(region_mean(cell.obs_train[:, on], n_train), cell.obs_train[:, on])["bce"],
}
print(json.dumps(config), json.dumps(baselines["region_mean"]), flush=True)


def checkpoint_scores(model):
    s = score(sigmoid(T.predict_logits(model, d["gate"])), obs)
    s["beats"] = {b: {"bce": s["bce"] < v["bce"], "pooled_auroc": s["pooled_auroc"] > v["pooled_auroc"]} for b, v in baselines.items()}
    s["margin_over_region_mean"] = {"bce": baselines["region_mean"]["bce"] - s["bce"], "pooled_auroc": s["pooled_auroc"] - baselines["region_mean"]["pooled_auroc"]}
    s["train_pairs_bce"] = T.bce(model, d["train"])
    return s


torch.manual_seed(SEED)
model = CrossAttnModel(len(fold["metacells"].uns["tfs"]))
t0 = time.time()
run = T.Trainer(model, d["train"], d["chr16"], MAX_PAIRS, EVAL_EVERY_PAIRS, seed=SEED, monitor={"gate": d["gate"]})
run.run(log=lambda h: print(json.dumps(h), flush=True))
entry = {"wall_seconds": time.time() - t0, "history": run.history, "checkpoints": {}}
CKPT.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), CKPT / "cross_attention_chr21_rerun_last.pt")
torch.save(run.best_state, CKPT / "cross_attention_chr21_rerun_best.pt")
entry["checkpoints"]["last"] = {"step": run.history[-1]["step"], "scores": checkpoint_scores(model)}
model.load_state_dict(run.best_state)
entry["checkpoints"]["best_chr16"] = {"step": min(run.history, key=lambda h: h["val_bce"])["step"], "scores": checkpoint_scores(model)}
entry["pass"] = all(entry["checkpoints"]["best_chr16"]["scores"]["beats"]["region_mean"].values())
report["models"] = {"cross_attention": entry}
print(json.dumps({"pass": entry["pass"]}), flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2) + "\n")
