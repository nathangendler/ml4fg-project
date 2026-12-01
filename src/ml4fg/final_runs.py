"""Fold-general replication runs with explicit identities and bounded persistence.

The optimizers, schedules, sampling and validation rule remain in the original
trainers. This module owns inventory, identities and report/checkpoint boundaries.
"""
import json
import math
import os
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from ml4fg import final_eval as F, train as T, train_xchrom as tx
from ml4fg.checkpoint import Checkpoints, fsync
from ml4fg.folds import FOLDS, load_fold
from ml4fg.model import AdaLNModel, CrossAttnModel
from ml4fg.paths import ROOT
from ml4fg.xchrom import DROPOUT

PRIMARY = ("main_reg", "adaln_reg", "xchrom_tf")
TRANSFORMERS = {"main_reg": CrossAttnModel, "adaln_reg": AdaLNModel}
SOURCE_FILES = ("checkpoint", "folds", "grid", "model", "seqs", "train", "train_xchrom", "xchrom", "final_runs")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    fsync(temporary)
    os.replace(temporary, path)
    fsync(path.parent)


def architecture(model):
    if model not in PRIMARY:
        raise ValueError("Only the registered matched primary trio is supported")
    return {"model": model, "cell_input": "tf", "augment": True, "dropout": DROPOUT,
            "depth": False, "implementation": "ml4fg.xchrom.XChrom" if model == "xchrom_tf"
            else f"ml4fg.model.{TRANSFORMERS[model].__name__}"}


def check_protocol(protocol, *, pilot=False):
    F.check_protocol(protocol)
    if protocol["status"] != "frozen" and not pilot:
        raise ValueError("Production requires a frozen protocol")
    if protocol["experiment_id"] == "pbmc-final":
        raise ValueError("Replication must use a new experiment namespace")
    training = protocol["training"]
    if training.get("patience") != 10 or training.get("data_seed") != 0:
        raise ValueError("The registered patience=10 and preprocessing/data_seed=0 must be preserved")
    if not isinstance(training.get("max_passes"), int) or training["max_passes"] < 1:
        raise ValueError("A positive max_passes backstop is required")
    if training.get("completion_rule") not in ("budget_allowed", "patience"):
        raise ValueError("Specify completion_rule as budget_allowed or patience")
    bundles = {}
    for spec in protocol["selected_for_budget"]:
        architecture(spec["model"])
        bundles.setdefault((spec["fold"], spec["seed"]), set()).add(spec["model"])
    if any(models != set(PRIMARY) for models in bundles.values()):
        raise ValueError("Every selected fold/seed must contain the complete matched trio")
    if not {F.run_key(r) for r in protocol["selected_for_budget"]} <= {F.run_key(r) for r in F.REFERENCE}:
        raise ValueError("Selected runs must belong to the registered 27-run reference matrix")


def run_paths(protocol, run):
    name = Path(protocol["experiment_id"]) / "pbmc" / f"fold{run['fold']}" / run["model"]
    return {"checkpoint_dir": str(Path("data/processed/phase7") / name / f"seed{run['seed']}"),
            "report_path": str(Path("results/phase7") / name / f"seed{run['seed']}.json")}


def manifest_path(protocol):
    return ROOT / "results/phase7" / protocol["experiment_id"] / "run_manifest.json"


def plan_manifest(protocol):
    """Pure planning apart from verifying explicitly reused checkpoint/report files."""
    check_protocol(protocol, pilot=protocol.get("status") == "draft")
    selected = {F.run_key(r) for r in protocol["selected_for_budget"]}
    reused = {F.run_key(r): r for r in protocol.get("reused_runs", [])}
    if len(reused) != len(protocol.get("reused_runs", [])) or not set(reused) <= selected:
        raise ValueError("Reused runs must be unique selected entries")
    entries = []
    for spec in F.REFERENCE:
        key = F.run_key(spec)
        data = protocol.get("data", {}).get(str(spec["fold"]))
        entry = {"dataset": "pbmc", **spec, **run_paths(protocol, spec),
                 "required": key in selected, "status": "planned" if key in selected else "deferred_budget",
                 "architecture": architecture(spec["model"]), "data_identity": data["identity"] if data else None,
                 "resources": {}}
        # The final evaluator treats this absent placeholder as incomplete until
        # a finished run records the exact checkpoint paired with its report.
        entry["checkpoint_path"] = str(Path(entry["checkpoint_dir"]) / "pending-selection.pt")
        if key in reused:
            if data is None:
                raise ValueError(f"Missing data identity for reused run {key}")
            if not reused[key].get("training_code_revision") or not reused[key].get("historical_source_sha256"):
                raise ValueError("Reuse requires the original training revision and source fingerprints")
            verified = F.validate_run(reused[key], data["identity"])
            entry |= {"status": "reused", "reuse": verified, "report_path": verified["report_path"],
                      "checkpoint_path": verified["checkpoint_path"], "checkpoint_sha256": verified["checkpoint_sha256"],
                      "report_sha256": verified["report_sha256"], "stopped_by": verified["stopped_by"]}
        entries.append(entry)
    return {"schema_version": 1, "experiment_id": protocol["experiment_id"], "protocol_sha256": F.digest(protocol),
            "completion_rule": protocol["training"]["completion_rule"], "data": protocol.get("data", {}), "runs": entries}


def write_manifest(protocol, path=None):
    """Materialize the plan while retaining every measured status and resource record."""
    path = manifest_path(protocol) if path is None else Path(path)
    planned = plan_manifest(protocol)
    if path.exists():
        old = F.read_json(path)
        if old["protocol_sha256"] != planned["protocol_sha256"]:
            raise ValueError("Existing manifest belongs to a different scientific protocol")
        previous = {F.run_key(r): r for r in old["runs"]}
        if len(previous) != 27 or set(previous) != {F.run_key(r) for r in planned["runs"]}:
            raise ValueError("Existing manifest reference inventory is inconsistent")
        for row in planned["runs"]:
            entry = previous[F.run_key(row)]
            for key in ("architecture", "data_identity", "required", "checkpoint_dir"):
                if entry[key] != row[key]:
                    raise ValueError(f"Existing manifest scientific identity differs: {key}")
        return old
    atomic_json(path, planned)
    return planned


def check_manifest(protocol, manifest):
    """Read-only completeness audit; a report alone never counts as a finished run."""
    planned = plan_manifest(protocol)
    if manifest["protocol_sha256"] != planned["protocol_sha256"]:
        raise ValueError("Manifest protocol hash mismatch")
    entries = {F.run_key(r): r for r in manifest["runs"]}
    if len(entries) != 27 or set(entries) != {F.run_key(r) for r in planned["runs"]}:
        raise ValueError("The manifest must retain 27 unique reference entries")
    checked = []
    for expected in planned["runs"]:
        entry = entries[F.run_key(expected)]
        for key in ("architecture", "data_identity", "required", "checkpoint_dir"):
            if entry[key] != expected[key]:
                raise ValueError(f"Manifest scientific identity mismatch: {key}")
        if not entry["required"]:
            continue
        try:
            source = entry.get("reuse", entry)
            verified = F.validate_run(source, entry["data_identity"])
            enough = protocol["training"]["completion_rule"] == "budget_allowed" or verified["stopped_by"] == "patience"
            checked.append({"run": F.run_key(entry), "status": "verified" if enough else "incomplete",
                            "stopped_by": verified["stopped_by"]})
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            checked.append({"run": F.run_key(entry), "status": "incomplete", "reason": str(exc)})
    complete = all(r["status"] == "verified" for r in checked)
    return {"status": "complete" if complete else "incomplete", "selected_complete": complete,
            "reference_complete": complete and len(checked) == 27, "runs": checked}


class IdentityCheckpoints(Checkpoints):
    """Atomic checkpoints whose verified sidecar and payload bind the same run."""
    def __init__(self, directory, identity, *, resume=False, callback=None):
        super().__init__(directory)
        self.identity, self.identity_sha256 = identity, F.digest(identity)
        self.sidecar, self.callback = self.dir / "identity.json", callback
        self.resume, self.events, self.loaded_path = resume, [], None
        existing = self.files()
        if self.sidecar.exists():
            self._verify()
        elif existing or resume:
            raise ValueError("Cannot resume checkpoints without their identity sidecar")
        else:
            atomic_json(self.sidecar, identity)
        if existing and not resume:
            raise ValueError("Existing checkpoints require explicit resume")
        if resume and not existing:
            raise ValueError("Explicit resume requested but checkpoint files are missing")

    def _verify(self):
        if F.read_json(self.sidecar) != self.identity:
            raise ValueError("Checkpoint identity differs: fold/model/seed/protocol/data/TF/architecture/source")

    def latest(self):
        self._verify()
        for path in reversed(self.files()):
            try:
                state = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:
                self.events.append({"event": "corrupt_checkpoint", "path": str(path), "error": type(exc).__name__})
                continue
            if not isinstance(state, dict) or state.get("run_identity_sha256") != self.identity_sha256:
                raise ValueError("Checkpoint payload belongs to another or unidentified run")
            self.loaded_path = path
            return state
        if self.resume or self.files():
            raise ValueError("Explicit resume has no readable checkpoint")
        return None

    def save(self, state):
        self._verify()
        started = time.monotonic()
        path = super().save(state | {"run_identity_sha256": self.identity_sha256})
        event = {"event": "checkpoint", "path": str(path), "sha256": F.sha256(path), "persistence": "local_only"}
        try:
            if self.callback is not None:
                self.callback(path)
                event["persistence"] = "callback_completed"
        except Exception as exc:
            event |= {"persistence": "callback_failed", "error": type(exc).__name__}
            event["seconds"] = time.monotonic() - started
            self.events.append(event)
            atomic_json(self.dir / "persistence.json", {"events": self.events})
            raise
        event["seconds"] = time.monotonic() - started
        self.events.append(event)
        atomic_json(self.dir / "persistence.json", {"events": self.events})
        return path


def _sources(protocol):
    expected = protocol["training"]["source_sha256"]
    needed = {f"src/ml4fg/{name}.py" for name in SOURCE_FILES}
    if not needed <= set(expected):
        raise ValueError("Scientific source fingerprints are incomplete")
    for name, digest in expected.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or F.sha256(path) != digest:
            raise ValueError(f"Scientific source fingerprint mismatch: {name}")
    return expected


def _load_training_fold(protocol, number):
    data = protocol["data"][str(number)]
    for path in F.required_files(number):
        if path.name == "atac.h5ad":
            continue
        if F.sha256(path) != data["files"].get(F.relative(path)):
            raise ValueError(f"Training input hash mismatch: {path}")
    fold = load_fold(number, sequences=False)
    if F.fold_identity(fold, number) != data["identity"]:
        raise ValueError("Training fold/TF order differs from the registered data identity")
    with h5py.File(F.PROCESSED / "sequences.h5") as handle:
        if handle["onehot"].shape != (len(fold["regions"]), 1344, 4):
            raise ValueError("Sequence dimensions disagree with region order")
        if not np.array_equal(handle["peak"][:].astype(str), fold["regions"].peak.astype(str)):
            raise ValueError("Sequence peak order differs from regions")
        fold["sequences"] = handle["onehot"][:]
    return fold, data


def synthetic_fold(number):
    """Small deterministic CPU wiring fixture; independent of all biological inputs."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    split = ["train"] * 64 + ["val"] * 4
    obs = pd.DataFrame({"split": split, "cell_type": ["A", "B"] * 34,
                        "heldout": False, "n_cells": 8, "rna_total": 1000.}, index=[f"synthetic{i}" for i in range(68)])
    chroms = ["chr1"] * 16 + ["chr16"] * 4
    regions = pd.DataFrame({"peak": [f"synthetic_peak{i}" for i in range(20)], "chrom": chroms,
                            "split": ["train"] * 16 + ["val"] * 4})
    mc = ad.AnnData(X=sp.csr_matrix(rng.binomial(8, .2, (68, 20))), obs=obs,
                   obsm={"tf_counts": rng.integers(1, 30, (68, 4)).astype(np.float32)})
    info = {"fold": number, "heldout_lineage": FOLDS[number]}
    mc.uns.update(info | {"tfs": ["TF1", "TF2", "TF3", "TF4"]})
    mc.var_names = regions.peak.to_numpy()
    seqs = np.eye(4, dtype=np.uint8)[rng.integers(0, 4, (20, 1344))]
    return {"info": info, "regions": regions, "metacells": mc, "cells": pd.DataFrame(index=obs.index), "sequences": seqs}


def run_one(protocol, run, device="cpu", max_hours=None, checkpoint_callback=None,
            smoke=None, scratch_dir=None, pilot=False):
    """Train one entry, or a bounded scratch pilot/synthetic CPU smoke. Never score test grids."""
    scratch = smoke is not None
    check_protocol(protocol, pilot=scratch)
    name, number, seed = run["model"], run["fold"], run["seed"]
    architecture(name)
    if F.run_key(run) not in {F.run_key(r) for r in F.REFERENCE}:
        raise ValueError("Run is outside the registered reference matrix")
    if not scratch and F.run_key(run) not in {F.run_key(r) for r in protocol["selected_for_budget"]}:
        raise ValueError("Run was not selected for this budget tier")
    if not scratch and run.get("status") == "reused":
        raise ValueError("A reused run is immutable; declare a separate continuation before training")
    if pilot and not scratch:
        raise ValueError("A pilot needs an explicit bounded smoke step count")
    if scratch and (not isinstance(smoke, int) or not 1 <= smoke <= 10 or scratch_dir is None):
        raise ValueError("Scratch runs require 1–10 steps and an explicit scratch_dir")
    if scratch and not pilot and torch.device(device).type != "cpu":
        raise ValueError("Synthetic smoke runs use CPU only")
    resources = run.get("resources", {})
    if not scratch or pilot:
        from ml4fg.final_budget import validate_reservation
        reservation = resources.get("reservation", {})
        validate_reservation(reservation, run_key=None if pilot else F.run_key(run))
        if reservation.get("purpose") != ("pilot" if pilot else "training"):
            raise ValueError("Reservation purpose does not match this training mode")
        cap = resources.get("max_hours")
        if not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
            raise ValueError("A finite positive cumulative max_hours cap is required")
        max_hours = cap if max_hours is None else max_hours
        if not math.isfinite(max_hours) or not 0 < max_hours <= cap:
            raise ValueError("Requested max_hours exceeds its approved cap")
    elif max_hours is not None:
        raise ValueError("Synthetic smoke uses its explicit step bound")
    sources = _sources(protocol)
    started = time.monotonic()
    if scratch and not pilot:
        fold = synthetic_fold(number)
        data = {"identity": F.fold_identity(fold, number), "files": {}, "synthetic_seed": 0}
    else:
        fold, data = _load_training_fold(protocol, number)
    paths = run_paths(protocol, run)
    if scratch:
        directory = Path(scratch_dir).resolve()
        production = (ROOT / "data/processed/phase7" / protocol["experiment_id"] / "pbmc").resolve()
        if directory.is_relative_to(production) or directory.is_relative_to((ROOT / "results").resolve()):
            raise ValueError("Scratch runs must not use production artifact paths")
        checkpoint_dir, report_path = directory / "checkpoints", directory / "report.json"
    else:
        checkpoint_dir, report_path = ROOT / paths["checkpoint_dir"], ROOT / paths["report_path"]
    identity = {"schema_version": 1, "experiment_id": protocol["experiment_id"], "dataset": "pbmc",
                "fold": number, "model": name, "seed": seed, "protocol_sha256": F.digest(protocol),
                "data_identity": data["identity"], "data_files": data["files"], "source_sha256": sources,
                "architecture": architecture(name), "mode": "pilot" if pilot else "smoke" if scratch else "production"}
    ck = IdentityCheckpoints(checkpoint_dir, identity, resume=run.get("resume", False), callback=checkpoint_callback)
    previous = ck.latest()
    dev, training = torch.device(device), protocol["training"]
    config = {"model": name, "seed": seed, "patience": 10, "data_seed": 0,
              "max_passes": training["max_passes"], "max_hours": max_hours, "smoke_steps": smoke,
              "eval_every": "one pass over the training (metacell, region) pairs"}
    step_seconds = []
    torch.manual_seed(seed)
    if name in TRANSFORMERS:
        d = T.fold_data(fold, dev, 64 if scratch and not pilot else None, 0)
        model = TRANSFORMERS[name](len(fold["metacells"].uns["tfs"]), dropout=DROPOUT)
        pass_pairs = d["train"].y.numel()
        max_pairs = smoke * T.PER_BATCH if scratch else training["max_passes"] * pass_pairs
        trainer = T.Trainer(model, d["train"], d["chr16"], max_pairs, pass_pairs,
                            patience=10, seed=seed, max_hours=max_hours, augment=True)
        if previous is not None:
            trainer.load_state_dict(previous)
        if pilot:
            original_step = trainer.train_step

            def timed_step():
                before = time.monotonic()
                result = original_step()
                step_seconds.append(time.monotonic() - before)
                return result

            trainer.train_step = timed_step
        prepared = time.monotonic()
        trainer.run(log=lambda row: print(json.dumps(row), flush=True), checkpoints=ck)
        history, stopped, hours = trainer.history, trainer.stopped_by, trainer.hours
        training_seconds = sum(row["train_seconds"] for row in history)
        validation_seconds = sum(row["eval_seconds"] for row in history)
        best = {"step": min(history, key=lambda h: h["val_bce"])["step"]} if history else None
        config |= {"pairs_per_pass": pass_pairs, "max_pairs": max_pairs, "batch": {"regions": T.REGIONS, "units": T.UNITS},
                   "amp": trainer.amp, "augment": True, "dropout": DROPOUT, "tripwire": None,
                   "lr": T.LR, "warmup_steps": T.WARMUP_STEPS, "plateau_evals": T.PLATEAU_EVALS, "min_lr": T.MIN_LR,
                   "n_train_chroms_regions": len(d["regions"]), "n_chr16_regions": len(d["chr16_regions"])}
        y, train_y = d["chr16"].y.cpu().numpy(), d["stop"].obs_train[:, d["chr16_regions"]]
        full_pass_steps = max(1, pass_pairs // T.PER_BATCH)
        step_method = "complete Trainer.train_step wall time, including synchronized loss transfer"
    else:
        d = tx.gate_data(fold, "tf", smoke * 128 if scratch else np.iinfo(np.int64).max, 0)
        model = tx.build(d["train"][2].shape[1])
        del previous  # tx.train performs its own verified checkpoint load.
        prepared = time.monotonic()
        validation_seconds = 0.0
        original_predict = tx.predict_logits
        forward_starts = []

        def training_forward_started(module, _inputs):
            if module.training:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                forward_starts.append(time.monotonic())

        hook = model.register_forward_pre_hook(training_forward_started) if pilot else None

        def timed_predict(*args, **kwargs):
            nonlocal validation_seconds
            if pilot and dev.type == "cuda":
                torch.cuda.synchronize(dev)
            before = time.monotonic()
            if pilot and forward_starts:
                step_seconds.extend(np.diff(forward_starts + [before]).tolist())
                forward_starts.clear()
            try:
                return original_predict(*args, **kwargs)
            finally:
                validation_seconds += time.monotonic() - before

        # One worker owns this run. Instrument the existing delegate, then restore
        # it even on failure; the original training implementation stays unchanged.
        tx.predict_logits = timed_predict
        try:
            _, history, stopped = tx.train(model, *d["train"], d["val"], dev,
                                          1 if scratch else training["max_passes"], patience=10, seed=seed,
                                          checkpoints=ck, max_hours=max_hours)
        finally:
            tx.predict_logits = original_predict
            if hook is not None:
                hook.remove()
        training_seconds = sum(row["seconds"] for row in history)
        state = ck.latest()
        hours = state["loop"]["hours"]
        best = {"epoch": min(history, key=lambda h: h["val_bce"])["epoch"]} if history else None
        config |= {"cell_input": "tf", "max_epochs": 1 if scratch else training["max_passes"],
                   "lr": tx.LR, "batch_regions": 128, "amp": False,
                   "n_train_chroms_regions": len(d["fit"]), "n_chr16_regions": d["val"][1].shape[1]}
        y = d["val"][1]
        from ml4fg.grid import grid_cell
        train_y = grid_cell(fold, "val_metacells_x_chr16").obs_train
        full_pass_steps = math.ceil(int((fold["regions"].split == "train").sum()) / 128)
        step_method = "between synchronized training forward entries; final batch ends at validation entry, including optimizer/batch overhead; pilot serializes CUDA batches"
    # A fold-specific validation baseline, without ranking metrics or test access.
    q = np.clip(train_y.mean(0), 1e-7, 1 - 1e-7)
    baseline_bce = float(-(y * np.log(q) + (1 - y) * np.log1p(-q)).mean())
    ck.latest()  # Record the exact readable file, including a permitted corrupt-newest fallback.
    checkpoint = ck.loaded_path
    report = {"fold": number, "experiment_id": protocol["experiment_id"], "config": config,
              "scope": "validation metacells x chr16 only; no test scoring", "model_of_record": "minimum validation-metacells x chr16 BCE",
              "stopped_by": stopped, "training_loop_hours": hours, "history": history, "best": best,
              "runtime": {"device": str(dev), "torch": torch.__version__, "machine": platform.machine(),
                          "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None},
              "timing": {"prepare_seconds": prepared - started, "total_seconds": time.monotonic() - started,
                         "training_seconds": training_seconds, "validation_seconds": validation_seconds,
                         "checkpoint_seconds": sum(e.get("seconds", 0) for e in ck.events),
                         "training_scope": "completed evaluations in cumulative history",
                         "validation_scope": "cumulative history including BN recomputation" if name in TRANSFORMERS
                         else "current invocation prediction delegate only; excludes BCE reduction"},
              "validation_baseline_bce": baseline_bce, "identity": identity, "identity_sha256": F.digest(identity),
              "checkpoint_path": str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
              "checkpoint_sha256": F.sha256(checkpoint), "persistence": ck.events,
              "status": "budget_stopped" if stopped == "budget" else "complete"}
    if pilot:
        median = float(np.median(step_seconds[1:] or step_seconds)) if step_seconds else None
        report["timing"] |= {"step_seconds": step_seconds, "first_step_seconds": step_seconds[0] if step_seconds else None,
                             "median_step_seconds_excluding_first": median, "step_timing_method": step_method,
                             "full_pass_steps": full_pass_steps, "validation_units": int(y.shape[0]),
                             "validation_regions": int(y.shape[1]), "validation_is_full_chr16": True,
                             "projected_full_pass_training_seconds": median * full_pass_steps if median is not None else None,
                             "projection_excludes_validation_checkpoint_and_startup": True}
    atomic_json(report_path, report)
    return report | {"report_path": str(report_path.relative_to(ROOT)) if report_path.is_relative_to(ROOT) else str(report_path),
                     "report_sha256": F.sha256(report_path)}
