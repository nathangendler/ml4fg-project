"""Step 2.4: the PyTorch XChrom port against the original TensorFlow model on the Zenodo `2_cross_samples` weights."""
import json
import subprocess
import sys

import numpy as np
import torch

from ml4fg.manifest import verified
from ml4fg.paths import ROOT
from ml4fg.seqs import load_sequences
from ml4fg.xchrom import WEIGHTS_SHA256, XChrom, checked_weights, keras_tower_filters, load_keras_weights

N_SEQ, N_CELLS, SEED, TOL = 1000, 64, 0, 1e-4
WEIGHTS = checked_weights()
N_FIXTURE = 32
SRC = verified("data/raw/xchrom/src/_utils.py").parent
verified("data/raw/xchrom/src/_scbasset_utils.py")
verified("data/raw/xchrom/2_cross_samples.zip")
WORK = ROOT / "data" / "processed" / "xchrom_parity"
OUT = ROOT / "results" / "phase2" / "xchrom_parity.json"
FIXTURE = ROOT / "tests" / "data" / "xchrom_tf_logits.npz"

rng = np.random.default_rng(SEED)
real = load_sequences()
inputs = {
    "random": np.eye(4, dtype=np.float32)[rng.integers(0, 4, (N_SEQ, 1344))],
    "pbmc": real[np.sort(rng.choice(len(real), N_SEQ, replace=False))].astype(np.float32),
}
cells = rng.standard_normal((N_CELLS, 32)).astype(np.float32)
depth = rng.standard_normal(N_CELLS).astype(np.float32)

port = XChrom(32, depth=True)
load_keras_weights(port, WEIGHTS)
port.eval()

WORK.mkdir(parents=True, exist_ok=True)
report = {
    "weights": str(WEIGHTS.relative_to(ROOT)),
    "weights_sha256": WEIGHTS_SHA256,
    "keras_tower_filters": keras_tower_filters(),
    "n_cells": N_CELLS,
    "seed": SEED,
    "tolerance": TOL,
    "torch_version": torch.__version__,
    "inputs": {},
}
for name, seq in inputs.items():
    np.savez(WORK / f"{name}_in.npz", seq=seq, cells=cells, depth=depth)
    subprocess.run(
        ["conda", "run", "-n", "xchrom-tf", "python", "-I", str(ROOT / "scripts" / "xchrom_parity_tf.py"),
         str(SRC), str(WEIGHTS), str(WORK / f"{name}_in.npz"), str(WORK / f"{name}_tf.npz")],
        check=True,
    )
    ref = np.load(WORK / f"{name}_tf.npz")
    with torch.no_grad():
        ours = port(torch.from_numpy(seq), torch.from_numpy(cells), torch.from_numpy(depth)).T.numpy()
    diff = np.abs(ours - ref["logits"])
    report["tf_version"] = str(ref["tf_version"])
    report["inputs"][name] = {
        "n_sequences": len(seq),
        "max_abs_logit_diff": float(diff.max()),
        "mean_abs_logit_diff": float(diff.mean()),
        "max_abs_prob_diff": float(np.abs(1 / (1 + np.exp(-ours)) - ref["prob"]).max()),
        "logit_range_tf": [float(ref["logits"].min()), float(ref["logits"].max())],
    }
refs = {name: np.load(WORK / f"{name}_tf.npz") for name in inputs}
np.savez_compressed(
    FIXTURE,
    seq=np.concatenate([inputs[n][:N_FIXTURE] for n in inputs]).astype(np.uint8),
    cells=cells,
    depth=depth,
    logits=np.concatenate([refs[n]["logits"][:N_FIXTURE] for n in inputs]),
)
report["max_abs_logit_diff"] = max(v["max_abs_logit_diff"] for v in report["inputs"].values())
report["pass"] = report["max_abs_logit_diff"] < TOL
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
sys.exit(0 if report["pass"] else 1)
