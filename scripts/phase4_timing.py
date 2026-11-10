"""Step 4.1: time each fold 1 model on one GPU through the training and evaluation code the step 4.3 runs use.

main and adaln: a `train.Trainer` on training metacells x all train-chromosome regions (fp16 autocast and a GradScaler
on CUDA). Training pairs per second over --seconds after --warmup steps; peak memory over one training step whose 64
units are the training metacells with the most expressed TFs, so the keys are padded to the fold's maximum (the
largest and smallest expressed-TF counts among the units that step drew are recorded); the time of one `Trainer.evaluate` (stem
BatchNorm recompute, then BCE on validation metacells x chr16).

The runtime records the git HEAD and dirty flag, or, in a `git archive` with no .git, the commit in a VERSION file:
ship with `git archive --add-virtual-file=VERSION:$(git rev-parse HEAD) HEAD`.

xchrom and xchrom_tf: `train_xchrom.train` (fp32) for one epoch over training metacells x the first n train-chromosome
regions, n all of them when a full epoch fits in --seconds, with one chr16 region as its validation set so the timed
epoch is training; peak memory over that epoch; the time of one BCE on validation metacells x chr16, as
`train_xchrom.train` computes it.

--smoke runs a few steps on CPU with 32 train-chromosome and 16 chr16 regions, and needs --out.
"""
import argparse
import itertools
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ml4fg import train as T
from ml4fg import train_xchrom as tx
from ml4fg.folds import load_fold
from ml4fg.grid import grid_cell
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.model import loss as bce_loss
from ml4fg.paths import ROOT

FOLD, SEED, XCHROM_BATCH = 1, 0, 128
TRANSFORMERS = {"main": CrossAttnModel, "adaln": AdaLNModel}
XCHROM_INPUT = {"xchrom": "rna", "xchrom_tf": "tf"}

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=[*TRANSFORMERS, *XCHROM_INPUT], choices=[*TRANSFORMERS, *XCHROM_INPUT])
p.add_argument("--seconds", type=float, default=150.0, help="timed training per model")
p.add_argument("--warmup", type=int, default=50, help="untimed training steps per model")
p.add_argument("--smoke", action="store_true")
p.add_argument("--out", type=Path)
args = p.parse_args()
if args.out is None:
    if args.smoke:
        p.error("--smoke needs --out")
    args.out = ROOT / "results" / "phase4" / "timing_t4.json"

dev = torch.device("cpu") if args.smoke else tx.device()
cuda = dev.type == "cuda"


def sync():
    if cuda:
        torch.cuda.synchronize()


def reset_peak():
    if cuda:
        torch.cuda.reset_peak_memory_stats()


def peak() -> dict:
    sync()
    if not cuda:
        return {"max_memory_allocated_gb": None, "max_memory_reserved_gb": None}
    return {"max_memory_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "max_memory_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


fold = load_fold(FOLD)
mc, seqs = fold["metacells"], fold["sequences"]
cell = grid_cell(fold, "val_metacells_x_train_chroms")
stop = grid_cell(fold, "val_metacells_x_chr16")
cols, cols16 = np.where(cell.regions)[0], np.where(stop.regions)[0]
n_regions, n16 = (32, 16) if args.smoke else (len(cols), len(cols16))
pass_pairs = len(cols) * len(cell.train_units)
is_train = mc.obs["split"].to_numpy() == "train"
results = {}


def recorded(draws, seen):
    """Yields from `draws`, appending each batch to `seen`."""
    for batch in draws:
        seen.append(batch)
        yield batch


def git(*cmd):
    try:
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_version() -> dict:
    """The git HEAD and dirty flag of a checkout; in a `git archive` shipped with a VERSION file, that file's commit."""
    head = git("rev-parse", "HEAD")
    if head is not None:
        return {"git_head": head, "git_dirty": bool(git("status", "--porcelain")), "source": "git"}
    version = ROOT / "VERSION"
    return {"git_head": version.read_text().strip() if version.exists() else None, "git_dirty": None, "source": "VERSION"}


def nvidia_smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


report = {
    "fold": FOLD,
    "smoke": args.smoke,
    "scope": "fold 1 training metacells x train-chromosome regions (training); validation metacells x chr16 (evaluation)",
    "config": {"seconds": args.seconds, "warmup_steps": args.warmup, "seed": SEED, "n_train_metacells": len(cell.train_units),
               "n_val_metacells": len(stop.units), "n_train_chrom_regions": len(cols), "n_chr16_regions": len(cols16),
               "regions_used": n_regions, "chr16_regions_used": n16, "pairs_per_pass": pass_pairs, "transformer_batch": {"regions": T.REGIONS, "units": T.UNITS},
               "xchrom_batch_regions": XCHROM_BATCH},
    "runtime": {"device": str(dev), "gpu": nvidia_smi(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(), "machine": platform.machine(),
                "code": code_version()},
    "models": results,
}
args.out.parent.mkdir(parents=True, exist_ok=True)

for name in args.models:
    torch.manual_seed(SEED)
    if name in TRANSFORMERS:
        expr = tx.cell_inputs(mc, "tf", is_train)
        train = T.Pairs.of(seqs[cols[:n_regions]], cell.obs_train[:, :n_regions], expr[cell.train_units], dev)
        chr16 = T.Pairs.of(seqs[cols16[:n16]], stop.obs[:, :n16], expr[stop.units], dev)
        model = TRANSFORMERS[name](len(mc.uns["tfs"]))
        run = T.Trainer(model, train, chr16, 2**62, 2**62, seed=SEED)
        for _ in range(args.warmup):
            run.train_step()
        sync()
        t0, steps = time.perf_counter(), 0
        while time.perf_counter() - t0 < args.seconds:
            run.train_step()
            steps += 1
        sync()
        seconds = time.perf_counter() - t0
        n_keys = (train.expr > 0).sum(1)
        top = torch.argsort(n_keys, descending=True, stable=True)[: T.UNITS].cpu().numpy()
        seen = []
        run.draws = recorded(itertools.chain([(next(run.draws)[0], top)], run.draws), seen)
        reset_peak()
        run.train_step()
        units = torch.from_numpy(seen[0][1]).to(dev)
        memory = peak() | {"keys_padded": int(-(-(int(n_keys.max()) + 1) // 8) * 8), "max_expressed_tfs": int(n_keys.max()),
                           "measured_step_expressed_tfs": {"max": int(n_keys[units].max()), "min": int(n_keys[units].min())}}
        evals = []
        for _ in range(2):
            sync()
            run.evaluate(log=lambda h: None)
            sync()
            evals.append(run.history[-1]["eval_seconds"])
            run.train_step()
        results[name] = {"path": "train.Trainer.train_step / Trainer.evaluate", "amp_fp16": run.amp, "timed_steps": steps,
                         "timed_pairs": steps * T.PER_BATCH, "timed_seconds": seconds, "pairs_per_s": steps * T.PER_BATCH / seconds,
                         "peak_step": memory, "eval_seconds": evals, "last_loss": run.history[-1]["train_bce"]}
    else:
        d = tx.gate_data(fold, XCHROM_INPUT[name], np.iinfo(np.int64).max, SEED)
        x_seqs, y, cells = d["train"]
        val = (d["val"][0][:n16], d["val"][1][:, :n16], d["val"][2])
        one = (val[0][:1], val[1][:, :1], val[2])
        model = tx.build(cells.shape[1])
        warm = min(args.warmup * XCHROM_BATCH, n_regions)
        sync()
        t0 = time.perf_counter()
        tx.train(model, x_seqs[:warm], y[:, :warm], cells, one, dev, 1, log=lambda h: None)
        sync()
        rate = warm / (time.perf_counter() - t0)
        n = min(n_regions, max(XCHROM_BATCH, int(rate * args.seconds) // XCHROM_BATCH * XCHROM_BATCH))
        reset_peak()
        t0 = time.perf_counter()
        tx.train(model, x_seqs[:n], y[:, :n], cells, one, dev, 1, log=lambda h: None)
        sync()
        seconds = time.perf_counter() - t0
        memory = peak()
        evals = []
        for _ in range(2):
            sync()
            t1 = time.perf_counter()
            v = bce_loss(torch.from_numpy(tx.predict_logits(model, val[0], val[2], dev)), torch.from_numpy(val[1])).item()
            sync()
            evals.append(time.perf_counter() - t1)
        results[name] = {"path": "train_xchrom.train / train_xchrom.predict_logits", "amp_fp16": False, "timed_regions": n,
                         "full_epoch": n == len(cols), "timed_pairs": n * len(cell.train_units), "timed_seconds": seconds,
                         "pairs_per_s": n * len(cell.train_units) / seconds, "peak_epoch": memory, "eval_seconds": evals,
                         "val_bce": v}
    print(name, json.dumps(results[name]), flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    del model
    if cuda:
        torch.cuda.empty_cache()

