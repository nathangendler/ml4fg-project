"""Data v2 runs: run variants, per-(size, fold) inputs and the selection grid every v2 run shares.

A v2 protocol (schema 2) declares each run with a variant {"data": "v2", "size": 30 | 10, "deviation": bool}. The
run key, checkpoint paths and identity include the variant. Checkpoints are chosen on validation metacells x a
fixed, seeded subset of training-chromosome regions (`SELECTION`), not on chr16.
"""
import math
import re

import h5py
import numpy as np

from ml4fg import final_eval as F
from ml4fg.folds import FOLDS, load_fold
from ml4fg.paths import fold_root

SCHEMA = 2
SIZES = (30, 10)
MODELS = ("main_reg", "adaln_reg", "xchrom_tf")
FILES = ("regions.tsv.gz", "sequences.h5", "fold.json", "cells.tsv.gz", "metacells.h5ad")
CELL_ATAC = "data/raw/pbmc.h5"
SELECTION = {"rule": "minimum BCE on validation metacells x a seeded subset of training-chromosome regions",
             "units": "val", "region_split": "train", "n_regions": 8000, "seed": 0,
             "deviation_offsets": "observed training-metacell offsets", "logged": ["val_bce", "val_pearson"]}


def check_variant(variant):
    if (not isinstance(variant, dict) or set(variant) != {"data", "size", "deviation"} or variant["data"] != "v2"
            or variant["size"] not in SIZES or not isinstance(variant["deviation"], bool)):
        raise ValueError(f"Invalid run variant: {variant!r}")
    return variant


def data_key(run):
    return f"size{run['variant']['size']}/fold{run['fold']}"


def files(size, number):
    return [fold_root("v2", size, number) / name for name in FILES]


def declared_runs(protocol):
    """The pilot matrix, then the chosen variant for every model on folds 1 to 3, seed 0, once the owner has chosen
    it; the chosen variant's fold-1 runs are pilot runs."""
    runs = {F.run_key(run): run for run in protocol["pilot_matrix"]}
    variant = protocol["final_matrix"]["variant"]
    for number in FOLDS if variant is not None else ():
        for model in MODELS:
            run = {"fold": number, "model": model, "seed": 0, "variant": variant}
            runs.setdefault(F.run_key(run), run)
    return list(runs.values())


def scientific_digest(protocol):
    """The protocol hash that manifests and checkpoint identities bind. It leaves out `final_matrix`, the one field
    filled in after the pilot, so filling it neither orphans the pilot checkpoints nor reopens anything else."""
    return F.digest({key: value for key, value in protocol.items() if key != "final_matrix"})


def cap_hours(protocol, run):
    return protocol["caps_hours"][run["model"]][str(run["variant"]["size"])]


def check_protocol(protocol):
    if protocol.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported protocol schema")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", protocol["experiment_id"]):
        raise ValueError("Invalid experiment ID")
    if protocol.get("selection") != SELECTION:
        raise ValueError("Unsupported checkpoint selection rule")
    training = protocol["training"]
    if training.get("patience") != 10 or training.get("data_seed") != 0:
        raise ValueError("The registered patience=10 and data_seed=0 must be preserved")
    if type(training.get("max_passes")) is not int or training["max_passes"] < 1:
        raise ValueError("A positive max_passes backstop is required")
    if training.get("completion_rule") not in ("budget_allowed", "patience"):
        raise ValueError("Specify completion_rule as budget_allowed or patience")
    pilot, variant = protocol["pilot_matrix"], protocol["final_matrix"]["variant"]
    if not pilot or len({F.run_key(r) for r in pilot}) != len(pilot):
        raise ValueError("Empty or duplicate pilot matrix")
    for model in MODELS:
        for size in SIZES:
            cap = protocol["caps_hours"][model][str(size)]
            if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
                raise ValueError(f"Missing positive max_hours cap for {model} at size {size}")
    if variant is not None and check_variant(variant) not in [r["variant"] for r in pilot]:
        raise ValueError("The final variant must be one of the pilot variants")
    bundles = {}
    for run in declared_runs(protocol):
        if run["model"] not in MODELS or run["fold"] not in FOLDS or type(run["seed"]) is not int or run["seed"] < 0:
            raise ValueError(f"Invalid run: {run!r}")
        check_variant(run.get("variant"))
        if data_key(run) not in protocol["data"]:
            raise ValueError(f"Missing data entry for {F.run_key(run)}")
        bundles.setdefault((run["fold"], run["seed"], F.variant_key(run["variant"])), set()).add(run["model"])
    if any(models != set(MODELS) for models in bundles.values()):
        raise ValueError("Every declared fold/seed/variant must contain the complete matched trio")


def load(protocol, run, sequences=True):
    """The run's v2 fold, its files checked against the protocol's hashes and its identity against the recorded one."""
    entry = protocol["data"][data_key(run)]
    size, number = run["variant"]["size"], run["fold"]
    for path in files(size, number):
        if not path.is_file() or F.sha256(path) != entry["files"].get(F.relative(path)):
            raise ValueError(f"Data hash mismatch: {path}")
    root = fold_root("v2", size, number)
    fold = load_fold(number, sequences=False, root=root)
    if F.fold_identity(fold, number) != entry["identity"]:
        raise ValueError(f"{data_key(run)} identity/TF-order fingerprint mismatch")
    if sequences:
        with h5py.File(root / "sequences.h5") as handle:
            if handle["onehot"].shape != (len(fold["regions"]), 1344, 4):
                raise ValueError("Sequence dimensions disagree with region order")
            if not np.array_equal(handle["peak"][:].astype(str), fold["regions"].peak.astype(str)):
                raise ValueError("Sequence peak order differs from regions")
            fold["sequences"] = handle["onehot"][:]
    return fold, entry


def selection_columns(n_train_regions):
    """Positions, among the fold's training-chromosome regions in source order, of the seeded selection subset."""
    n = min(SELECTION["n_regions"], n_train_regions)
    return np.sort(np.random.default_rng(SELECTION["seed"]).choice(n_train_regions, n, replace=False))
