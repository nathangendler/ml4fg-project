"""Data v2 runs: run variants, per-(size, fold) inputs and the selection grid every v2 run shares.

A v2 protocol (schema 2) declares each run with a variant {"data": "v2", "size": 30 | 10, "deviation": bool}. The
run key, checkpoint paths and identity include the variant. Checkpoints are chosen on validation metacells x a
fixed, seeded subset of training-chromosome regions (`SELECTION`), not on chr16.
"""
import csv
import io
import json
import math
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ml4fg import final_eval as F, final_inference as FI
from ml4fg.folds import FOLDS, load_fold
from ml4fg.grid import checked_cell_atac
from ml4fg.paths import ROOT, fold_root

SCHEMA = 2
SIZES = (30, 10)
MODELS = ("main_reg", "adaln_reg", "xchrom_tf")
DEVICES = ("t4", "mps")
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


def cap_hours(protocol, run, device):
    """The run's max_hours cap on `device`: "t4" (Modal and GCP) or "mps" (the owner's Mac)."""
    if device not in DEVICES:
        raise ValueError(f"No max_hours caps for device {device!r}")
    return protocol["caps_hours"][device][run["model"]][str(run["variant"]["size"])]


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
    if set(protocol["caps_hours"]) != set(DEVICES):
        raise ValueError(f"caps_hours must hold one table per device: {', '.join(DEVICES)}")
    for device in DEVICES:
        for model in MODELS:
            for size in SIZES:
                cap = protocol["caps_hours"][device][model][str(size)]
                if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
                    raise ValueError(f"Missing positive max_hours cap for {model} at size {size} on {device}")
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


def raw_cell_atac(fold, path, chunk=1024):
    """Per-cell 0/1 ATAC from the raw 10x matrix, rows in fold["cells"] order and columns in region order. v2's
    `atac_index` is a column among the matrix's Peaks features (not of atac.h5ad). Checked to reproduce the
    metacell counts."""
    with h5py.File(path) as handle:
        matrix = handle["matrix"]
        n_features, n_barcodes = (int(n) for n in matrix["shape"][:])
        peaks = np.flatnonzero(matrix["features/feature_type"][:] == b"Peaks")
        column = np.full(n_features, -1, np.int64)
        column[peaks[fold["regions"]["atac_index"].to_numpy()]] = np.arange(len(fold["regions"]))
        rows = pd.Index(matrix["barcodes"][:].astype(str)).get_indexer(fold["cells"].index)
        if (rows < 0).any():
            raise ValueError("Fold cells are missing from the raw matrix")
        indptr = matrix["indptr"][:]
        blocks = []
        for start in range(0, n_barcodes, chunk):
            stop = min(start + chunk, n_barcodes)
            lo, hi = indptr[start], indptr[stop]
            cols = column[matrix["indices"][lo:hi]]
            keep = (cols >= 0) & (matrix["data"][lo:hi] > 0)
            owner = np.repeat(np.arange(stop - start), np.diff(indptr[start:stop + 1]))
            blocks.append(sp.csr_matrix((np.ones(keep.sum(), np.uint8), (owner[keep], cols[keep])),
                                        shape=(stop - start, len(fold["regions"]))))
    return checked_cell_atac(fold, sp.vstack(blocks, format="csr")[rows])


def scored_run(run, provenance):
    """A v2 run's `final_eval.score_fold` entry. Its file stem and label carry the variant, and its prediction
    metadata records the variant and, for a deviation model, which offset each grid's predictions add."""
    key = F.variant_key(run["variant"])
    return {"name": f"{run['model']}_s{run['seed']}_{key}", "label": f"{run['model']}/{key}", "seed": run["seed"],
            "run": run, "provenance": provenance | {"model": run["model"], "seed": run["seed"],
                                                    "variant": run["variant"], "offsets": FI.offset_sources(run),
                                                    "checkpoint_sha256": run["checkpoint_sha256"]}}


def preflight(protocol, manifest):
    """Inventory of the declared runs' checkpoints and reports; never predicts or scores."""
    check_protocol(protocol)
    if manifest.get("protocol_sha256") != scientific_digest(protocol):
        raise ValueError("Protocol/manifest mismatch")
    entries = {F.run_key(run): run for run in manifest["runs"]}
    ready, missing, errors, identities = [], [], [], {}
    for spec in declared_runs(protocol):
        key, entry = F.run_key(spec), entries.get(F.run_key(spec))
        absent = [f"manifest run {key}"] if entry is None else [
            str(F.resolve(entry[field])) for field in ("report_path", "checkpoint_path") if not F.resolve(entry[field]).is_file()]
        if absent:
            missing.append({"run": key, "paths": absent})
            continue
        try:
            if data_key(spec) not in identities:
                identities[data_key(spec)] = load(protocol, spec, sequences=False)[1]["identity"]
            verified = F.validate_run(entry, identities[data_key(spec)])
            if F.read_json(F.resolve(entry["report_path"])).get("variant") != spec["variant"]:
                raise ValueError(f"Report variant mismatch: {key}")
            ready.append(verified)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            errors.append({"run": key, "reason": str(exc)})
    return {"status": "ready" if not missing and not errors else "blocked", "ready": ready,
            "missing": missing, "errors": errors, "test_inference_performed": False}


def freeze_selection(protocol_path, manifest_path, snapshot, allow_incomplete=False):
    """Copy every ready run's validation-selected checkpoint into a new snapshot and bind it to the frozen protocol,
    its data and the current source, as `final_eval.freeze_selection` does for the replication."""
    protocol, manifest = F.read_json(protocol_path), F.read_json(manifest_path)
    if protocol.get("status") != "frozen":
        raise ValueError("Freeze the prospective protocol before selecting test models")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", snapshot):
        raise ValueError("Invalid snapshot ID")
    destination = ROOT / "results/final/experiments" / protocol["experiment_id"] / "snapshots" / snapshot
    selection_path = destination / "model_selection.json"
    if selection_path.exists():
        raise ValueError("A frozen selection already exists; use a new snapshot")
    checked = preflight(protocol, manifest)
    if checked["errors"] or (checked["missing"] and not allow_incomplete) or not checked["ready"]:
        raise ValueError(json.dumps(checked, indent=2))
    frozen = []
    for run in checked["ready"]:
        copy = destination / "checkpoints" / f"fold{run['fold']}_{run['model']}_s{run['seed']}_{F.variant_key(run['variant'])}.pt"
        copy.parent.mkdir(parents=True, exist_ok=True)
        temporary = copy.with_suffix(".pt.tmp")
        shutil.copyfile(F.resolve(run["checkpoint_path"]), temporary)
        if F.sha256(temporary) != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed while copying: {run['checkpoint_path']}")
        temporary.replace(copy)
        frozen.append(run | {"source_checkpoint_path": run["checkpoint_path"], "checkpoint_path": F.relative(copy)})
    keys = {data_key(run) for run in frozen}
    selection = {"schema_version": SCHEMA, "experiment_id": protocol["experiment_id"], "snapshot": snapshot,
                 "created_at": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
                 "protocol_sha256": F.sha256(protocol_path), "protocol_content_sha256": F.digest(protocol),
                 "manifest_sha256": F.sha256(manifest_path),
                 "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 "source_sha256": F.source_fingerprints(), "selected_complete": not checked["missing"],
                 "descriptive_only": True, "missing": checked["missing"],
                 "data": {key: protocol["data"][key] for key in sorted(keys)}, "cell_atac": protocol["cell_atac"],
                 "runs": frozen}
    F.write_once(selection_path, selection)
    return selection_path


def evaluate(selection_path, size, number, from_predictions=False, device="cpu"):
    """Score one (size, fold) of a frozen v2 selection on the replication's final grids and strata: replay each
    run's selection BCE before its test predictions, then write evaluation.json, scores.tsv and the held-out
    headline table under the snapshot's pbmc/size{size}/fold{number}."""
    selection_path = Path(selection_path).resolve()
    selection = F.read_json(selection_path)
    protocol = selection["protocol"]
    if selection["schema_version"] != SCHEMA or protocol["status"] != "frozen":
        raise ValueError("Invalid frozen selection")
    check_protocol(protocol)
    if F.digest(protocol) != selection["protocol_content_sha256"]:
        raise ValueError("Frozen protocol content hash mismatch")
    if F.source_fingerprints() != selection["source_sha256"]:
        raise ValueError("Scientific source changed since selection was frozen")
    runs = [run for run in selection["runs"] if run["fold"] == number and run["variant"]["size"] == size]
    if not runs:
        raise ValueError(f"No selected runs for size {size}, fold {number}")
    fold, entry = load(protocol, runs[0], sequences=not from_predictions)
    if F.sha256(ROOT / selection["cell_atac"]["path"]) != selection["cell_atac"]["sha256"]:
        raise ValueError("Raw cell ATAC hash mismatch")
    output = selection_path.parent / "pbmc" / f"size{size}" / f"fold{number}"
    scored = []
    for run in runs:
        run = run | {"checkpoint_path": str(F.resolve(run["checkpoint_path"]))}
        item = scored_run(run, {"fold": number, "data_identity": entry["identity"],
                                "selection_sha256": F.sha256(selection_path), "protocol_sha256": selection["protocol_sha256"]})
        replay = output / f"{item['name']}.validation-replay.json"
        if not from_predictions:
            if not replay.exists():
                train = np.flatnonzero(fold["regions"]["split"].eq("train"))
                F.write_once(replay, FI.validation_replay(fold, run, device=device,
                                                          columns=train[selection_columns(len(train))]))
            if F.read_json(replay)["status"] != "pass":
                raise ValueError(f"Validation replay failed before test inference: {item['name']}")
        scored.append(item)
    header = {"schema_version": SCHEMA, "fold": number, "metacell_size": size, "heldout_lineage": FOLDS[number],
              "selection_sha256": F.sha256(selection_path), "protocol_sha256": selection["protocol_sha256"],
              "selected_complete": selection["selected_complete"], "descriptive_only": True, "full_study_claim": None}
    path = F.score_fold(fold, number, scored, output, header, cells_atac=raw_cell_atac(fold, ROOT / selection["cell_atac"]["path"]),
                        from_predictions=from_predictions, device=device)
    write_rows(output / "heldout_headline.tsv", F.heldout_headline(F.read_json(path)))
    return path


def write_rows(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.exists() and path.read_text() != buffer.getvalue():
        raise ValueError(f"Refusing to overwrite {path}")
    path.write_text(buffer.getvalue())


def write_summary(selection_path):
    """SUMMARY.md for the snapshot: the held-out lineage headline table of every scored (size, fold)."""
    snapshot = Path(selection_path).resolve().parent
    names = ("pearson", "auroc", "auprc", "bce", "contrast")
    lines = ["# Held-out lineage headline", "",
             "Held-out-stratum test metacells. Pearson, AUROC and auPR are per-region means over regions that vary; "
             "BCE is pooled. The lineage contrast is the combined stratum's cross-fitted one. Each value is followed "
             "by its ceiling in brackets; a dash is unavailable.", "",
             "| size | fold | grid | model | role | " + " | ".join(names) + " |",
             "|---|---|---|---|---|" + "---|" * len(names)]
    number = lambda v: "-" if v is None else f"{v:.3f}"
    for path in sorted(snapshot.glob("pbmc/size*/fold*/evaluation.json")):
        evaluation = F.read_json(path)
        for row in F.heldout_headline(evaluation):
            cells = [f"{number(row[k])} ({number(row[f'{k}_ceiling'])})" for k in names]
            lines.append(f"| {evaluation['metacell_size']} | {row['fold']} | {row['grid']} | {row['model']} | "
                         f"{row['role']} | " + " | ".join(cells) + " |")
    (snapshot / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return snapshot / "SUMMARY.md"
