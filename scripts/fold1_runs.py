"""Step 4.3: train one model on fold 1 to convergence and score its best validation-metacells x chr16 checkpoint.

Every model evaluates once per pass over its training (metacell, region) pairs and stops after PATIENCE evaluations
without a new lowest chr16 BCE, at the --max-passes backstop, after --max-hours of training loop counted across
resumes (the $10 cap), or, for the main model, at the tripwire unless --no-tripwire; the report's `stopped_by` names
which, and the main model's report always records the tripwire check on its first 3 evaluations. A run
checkpoints under data/processed/phase4/ (copied to --gcs when given) and resumes from the newest checkpoint there,
so rerunning a finished model only rescores it, and a run stopped by the budget continues under a larger
--max-hours. Resume reads local files only: on a new disk, first copy the checkpoints back with
`gsutil cp 'gs://<prefix>/fold1_<model>[_s<N>]/*' data/processed/phase4/fold1_<model>[_s<N>]/`. Writes
results/phase4/fold1_<model>[_s<N>].json: the best-chr16 checkpoint scored on validation metacells x chr16 and x the
train-chromosome regions, next to the per-region and within-type means. Validation numbers only.

`main_reg` and `adaln_reg` are the main and adaLN models with XChrom's training regularization (sequence augmentation
in the training batches, dropout 0.2 on each transformer block's residual branches) and no tripwire; each writes only
its own fold1_<model> paths.

--seed N (default 0) sets the starting weights, the batch order and the augmentation and dropout draws; the regions,
metacells and scoring do not depend on it. A non-zero seed appends _s<N> to the run's name, so its report, checkpoint
directory and GCS prefix are fold1_<model>_s<N>, and a driver should log it to logs/fold1_<model>_s<N>.log.

--smoke STEPS checks the wiring on CPU with 64 train-chromosome and 64 chr16 regions, for STEPS steps (one epoch for
XChrom); it writes under data/processed/phase4_smoke/ (or --dir) and leaves results/ alone.
"""
import argparse
import json
import platform
from pathlib import Path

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
from ml4fg.xchrom import DROPOUT

FOLD, DATA_SEED, PATIENCE = 1, 0, 10
TRIPWIRE = (0.2355, 3)
SMOKE_REGIONS = 64
TRANSFORMERS = {"main": CrossAttnModel, "adaln": AdaLNModel, "main_reg": CrossAttnModel, "adaln_reg": AdaLNModel}
REGULARIZATION = {m: {"augment": True, "dropout": DROPOUT} for m in ("main_reg", "adaln_reg")}
XCHROM_INPUT = {"xchrom": "rna", "xchrom_tf": "tf"}

p = argparse.ArgumentParser()
p.add_argument("model", choices=[*TRANSFORMERS, *XCHROM_INPUT])
p.add_argument("--max-passes", type=int, default=50, help="backstop ceiling, in passes over the training pairs")
p.add_argument("--max-hours", type=float, help="budget: hours of training loop for this model, counted across resumes")
p.add_argument("--no-tripwire", action="store_true",
               help="main model: train without the tripwire, also when resuming a run it stopped (owner decision 2026-11-10)")
p.add_argument("--seed", type=int, default=0, help="training seed: starting weights, batch order, augmentation and dropout draws")
p.add_argument("--gcs", help="gs://bucket/prefix that receives a copy of every checkpoint")
p.add_argument("--smoke", type=int, metavar="STEPS")
p.add_argument("--dir", help="smoke only: directory for checkpoints and the report")
args = p.parse_args()
if args.seed < 0:
    p.error("--seed must be 0 or more")

smoke = args.smoke is not None
transformer = args.model in TRANSFORMERS
dev = torch.device("cpu") if smoke else tx.device()
assert args.dir is None or smoke, "--dir is for smoke tests"
base = Path(args.dir) if args.dir else ROOT / "data" / "processed" / ("phase4_smoke" if smoke else "phase4")
name = f"fold1_{args.model}" + (f"_s{args.seed}" if args.seed else "")
out = base / f"{name}.json" if smoke else ROOT / "results" / "phase4" / f"{name}.json"
ckpt = Checkpoints(base / name, mirror=gsutil_copy(f"{args.gcs}/{name}") if args.gcs else None)
fold = load_fold(FOLD)
n_regions = SMOKE_REGIONS if smoke else None


def log(h):
    print(json.dumps(h), flush=True)


if transformer:
    d = T.fold_data(fold, dev, n_regions, DATA_SEED)
    stop, cols = d["stop"], {"chr16": d["chr16_regions"], "train_chroms": d["regions"]}
else:
    d = tx.gate_data(fold, XCHROM_INPUT[args.model], n_regions or np.iinfo(np.int64).max, DATA_SEED)
    stop = grid_cell(fold, "val_metacells_x_chr16")
    cols = {"chr16": np.arange(stop.obs.shape[1]), "train_chroms": d["fit"]}
cells = {"chr16": stop, "train_chroms": d["cell"]}
scores = {}
for k, cell in cells.items():
    obs, train = cell.obs[:, cols[k]], cell.obs_train[:, cols[k]]
    types = cell.unit_table["cell_type"].astype(str).to_numpy()
    scores[k] = {"region_mean": score(region_mean(train, len(types)), obs),
                 "type_mean": score(type_mean(train, cell.train_table["cell_type"].astype(str).to_numpy(), types), obs)}
if not smoke:
    assert round(scores["chr16"]["region_mean"]["bce"], 4) == TRIPWIRE[0], scores["chr16"]["region_mean"]["bce"]

config = {"model": args.model, "patience": PATIENCE, "max_passes": args.max_passes, "max_hours": args.max_hours,
          "seed": args.seed, "data_seed": DATA_SEED, "smoke_steps": args.smoke, "eval_every": "one pass over the training (metacell, region) pairs",
          **{f"n_{k}_regions": len(c) for k, c in cols.items()}}
torch.manual_seed(args.seed)
if transformer:
    pass_pairs = d["train"].y.numel()
    max_pairs = args.smoke * T.PER_BATCH if smoke else args.max_passes * pass_pairs
    tripwire = TRIPWIRE if args.model == "main" and not args.no_tripwire else None
    reg = REGULARIZATION.get(args.model, {"augment": False, "dropout": 0.0})
    model = TRANSFORMERS[args.model](len(fold["metacells"].uns["tfs"]), dropout=reg["dropout"])
    run = T.Trainer(model, d["train"], d["chr16"], max_pairs, pass_pairs, patience=PATIENCE, seed=args.seed, tripwire=tripwire,
                    max_hours=args.max_hours, augment=reg["augment"])
    state = ckpt.latest()
    if state is not None:
        run.load_state_dict(state)
        if tripwire is None:
            run.tripped = False
        print(f"resumed at step {run.step}", flush=True)
    run.run(log, checkpoints=ckpt)
    best_state, history, stopped_by, hours = run.best_state, run.history, run.stopped_by, run.hours
    inputs = {"chr16": d["chr16"], "train_chroms": d["val"]}
    best_at = {"step": min(history, key=lambda h: h["val_bce"])["step"]} if history else None
    dropout = {b.drop.p for b in model.blocks}
    assert len(dropout) == 1, dropout
    config |= {"pairs_per_pass": pass_pairs, "max_pairs": max_pairs, "batch": {"regions": T.REGIONS, "units": T.UNITS},
               "tripwire": tripwire, "amp": run.amp, "lr": T.LR, "warmup_steps": T.WARMUP_STEPS,
               "plateau_evals": T.PLATEAU_EVALS, "min_lr": T.MIN_LR, "augment": run.augment, "dropout": dropout.pop()}
    if args.model == "main":
        first = [h["val_bce"] for h in history[: TRIPWIRE[1]]]
        config["tripwire_check"] = {"threshold": TRIPWIRE[0], "first_chr16_bce": first,
                                    "trips": len(first) == TRIPWIRE[1] and min(first) >= TRIPWIRE[0]}
else:
    max_epochs = 1 if smoke else args.max_passes
    model = tx.build(d["train"][2].shape[1])
    best_state, history, stopped_by = tx.train(model, *d["train"], d["val"], dev, max_epochs, patience=PATIENCE, seed=args.seed,
                                               log=log, checkpoints=ckpt, max_hours=args.max_hours)
    hours = ckpt.latest()["loop"]["hours"]
    inputs = {"chr16": (d["val"][0], d["val"][2]), "train_chroms": (d["score_seqs"][d["fit"]], d["score_cells"])}
    best_at = {"epoch": min(history, key=lambda h: h["val_bce"])["epoch"]} if history else None
    config |= {"cell_input": XCHROM_INPUT[args.model], "max_epochs": max_epochs, "lr": tx.LR, "batch_regions": 128, "amp": False}

if best_state is not None:
    model.load_state_dict(best_state)
    for k, cell in cells.items():
        logits = T.predict_logits(model, inputs[k], run.amp) if transformer else tx.predict_logits(model, *inputs[k], dev)
        scores[k]["model"] = score(sigmoid(logits), cell.obs[:, cols[k]])
report = {
    "fold": FOLD,
    "scope": "validation metacells x chr16 (checkpoint selection, chr16) and x the train-chromosome regions (train_chroms); no test cells or test chromosomes",
    "model_of_record": "the checkpoint with the lowest validation-metacells x chr16 BCE",
    "stopped_by": stopped_by,
    "training_loop_hours": hours,
    "config": config,
    "runtime": {"device": str(dev), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                "torch": torch.__version__, "machine": platform.machine()},
    "best": best_at,
    "scores": scores,
    "history": history,
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"stopped_by": stopped_by, **{k: v.get("model", {}).get("bce") for k, v in scores.items()}}), out, flush=True)
