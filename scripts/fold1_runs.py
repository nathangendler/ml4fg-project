"""Step 4.3: train one model on fold 1 to convergence and score its best validation-metacells x chr16 checkpoint.

Every model evaluates once per pass over its training (metacell, region) pairs, stops after PATIENCE evaluations
without a new lowest chr16 BCE or at the --max-passes backstop, and the main model also stops at the tripwire. A run
checkpoints under data/processed/phase4/ (copied to --gcs when given) and resumes from the newest checkpoint there,
so rerunning a finished model only rescores it. Writes results/phase4/fold1_<model>.json: the best-chr16 checkpoint
scored on validation metacells x chr16 and x the train-chromosome regions, next to the per-region and within-type
means. Validation numbers only.

--smoke STEPS checks the wiring on CPU with 64 train-chromosome and 64 chr16 regions, for STEPS steps (one epoch for
XChrom); it writes under data/processed/phase4_smoke/ and leaves results/ alone.
"""
import argparse
import json
import platform

import numpy as np
import torch

from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.baselines import region_mean, type_mean
from ml4fg.checkpoint import Checkpoints, gsutil_copy
from ml4fg.folds import load_fold
from ml4fg.grid import grid_cell
from ml4fg.metrics import score, sigmoid
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.paths import ROOT

FOLD, SEED, PATIENCE = 1, 0, 10
TRIPWIRE = (0.2355, 3)
SMOKE_REGIONS = 64
TRANSFORMERS = {"main": CrossAttnModel, "adaln": AdaLNModel}
XCHROM_INPUT = {"xchrom": "rna", "xchrom_tf": "tf"}

p = argparse.ArgumentParser()
p.add_argument("model", choices=[*TRANSFORMERS, *XCHROM_INPUT])
p.add_argument("--max-passes", type=int, default=50, help="backstop ceiling, in passes over the training pairs")
p.add_argument("--gcs", help="gs://bucket/prefix that receives a copy of every checkpoint")
p.add_argument("--smoke", type=int, metavar="STEPS")
args = p.parse_args()

smoke = args.smoke is not None
dev = torch.device("cpu") if smoke else tx.device()
base = ROOT / "data" / "processed" / ("phase4_smoke" if smoke else "phase4")
out = base / f"fold1_{args.model}.json" if smoke else ROOT / "results" / "phase4" / f"fold1_{args.model}.json"
name = f"fold1_{args.model}"
ckpt = Checkpoints(base / name, mirror=gsutil_copy(f"{args.gcs}/{name}") if args.gcs else None)
fold = load_fold(FOLD)


def log(h):
    print(json.dumps(h), flush=True)


config = {"model": args.model, "patience": PATIENCE, "max_passes": args.max_passes, "seed": SEED, "smoke_steps": args.smoke,
          "eval_every": "one pass over the training (metacell, region) pairs"}

if args.model in TRANSFORMERS:
    d = T.fold_data(fold, dev, SMOKE_REGIONS if smoke else None, SEED)
    stop, cols = d["stop"], {"chr16": d["chr16_regions"], "train_chroms": d["regions"]}
    pass_pairs = d["train"].y.numel()
    max_pairs = args.smoke * T.PER_BATCH if smoke else args.max_passes * pass_pairs
    tripwire = TRIPWIRE if args.model == "main" else None
    torch.manual_seed(SEED)
    model = TRANSFORMERS[args.model](len(fold["metacells"].uns["tfs"]))
    run = T.Trainer(model, d["train"], d["chr16"], max_pairs, pass_pairs, patience=PATIENCE, seed=SEED, tripwire=tripwire)
    state = ckpt.latest()
    if state is not None:
        run.load_state_dict(state)
        print(f"resumed at step {run.step}", flush=True)
    run.run(log, checkpoints=ckpt)
    model.load_state_dict(run.best_state)
    pred = {"chr16": T.predict_logits(model, d["chr16"], run.amp), "train_chroms": T.predict_logits(model, d["val"], run.amp)}
    history, best_at = run.history, {"step": min(run.history, key=lambda h: h["val_bce"])["step"]}
    config |= {"pairs_per_pass": pass_pairs, "max_pairs": max_pairs, "batch": {"regions": T.REGIONS, "units": T.UNITS},
               "tripwire": tripwire, "tripped": run.tripped, "amp": run.amp, "lr": T.LR, "warmup_steps": T.WARMUP_STEPS,
               "plateau_evals": T.PLATEAU_EVALS, "min_lr": T.MIN_LR}
else:
    d = tx.gate_data(fold, XCHROM_INPUT[args.model], SMOKE_REGIONS if smoke else np.iinfo(np.int64).max, SEED)
    stop = grid_cell(fold, "val_metacells_x_chr16")
    cols = {"chr16": np.arange(stop.obs.shape[1]), "train_chroms": d["fit"]}
    max_epochs = 1 if smoke else args.max_passes
    model = tx.build(d["train"][2].shape[1])
    best_state, history = tx.train(model, *d["train"], d["val"], dev, max_epochs, patience=PATIENCE, seed=SEED, log=log,
                                   checkpoints=ckpt)
    model.load_state_dict(best_state)
    pred = {"chr16": tx.predict_logits(model, d["val"][0], d["val"][2], dev),
            "train_chroms": tx.predict_logits(model, d["score_seqs"][d["fit"]], d["score_cells"], dev)}
    best_at = {"epoch": min(history, key=lambda h: h["val_bce"])["epoch"]}
    config |= {"cell_input": XCHROM_INPUT[args.model], "max_epochs": max_epochs, "lr": tx.LR, "batch_regions": 128, "amp": False}

cells = {"chr16": stop, "train_chroms": d["cell"]}
scores = {}
for k, cell in cells.items():
    obs, train = cell.obs[:, cols[k]], cell.obs_train[:, cols[k]]
    types = cell.unit_table["cell_type"].astype(str).to_numpy()
    scores[k] = {"model": score(sigmoid(pred[k]), obs), "region_mean": score(region_mean(train, len(types)), obs),
                 "type_mean": score(type_mean(train, cell.train_table["cell_type"].astype(str).to_numpy(), types), obs)}
    config[f"n_{k}_regions"] = len(cols[k])
if not smoke:
    assert round(scores["chr16"]["region_mean"]["bce"], 4) == TRIPWIRE[0], scores["chr16"]["region_mean"]["bce"]
report = {
    "fold": FOLD,
    "scope": "validation metacells x chr16 (checkpoint selection, chr16) and x the train-chromosome regions (train_chroms); no test cells or test chromosomes",
    "model_of_record": "the checkpoint with the lowest validation-metacells x chr16 BCE",
    "config": config,
    "runtime": {"device": str(dev), "torch": torch.__version__, "machine": platform.machine()},
    "best": best_at,
    "scores": scores,
    "history": history,
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v["model"]["bce"] for k, v in scores.items()}), out, flush=True)
