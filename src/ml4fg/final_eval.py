"""Frozen final-evaluation artifacts. No training, automatic recovery, or test-based selection."""
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import torch

from ml4fg.folds import FOLDS, load_fold, region_split
from ml4fg.paths import PROCESSED, ROOT

SCHEMA = 1
MODELS = {"main", "adaln", "main_reg", "adaln_reg", "xchrom", "xchrom_tf"}
REFERENCE = [{"fold": fold, "model": model, "seed": seed} for fold in FOLDS
             for model in ("main_reg", "adaln_reg", "xchrom_tf") for seed in range(3)]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_fingerprints():
    # Include the original scientific definitions and the final evaluator, even
    # when this snapshot is frozen before its single implementation commit.
    return {relative(path): sha256(path) for path in sorted((ROOT / "src/ml4fg").glob("*.py"))}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    """Accept identical reruns, but never replace an earlier scientific artifact."""
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Refusing to overwrite frozen artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def variant_key(variant):
    return f"{variant['data']}-size{variant['size']}-{'deviation' if variant['deviation'] else 'plain'}"


def run_key(run):
    key = f"fold{run['fold']}/{run['model']}/seed{run['seed']}"
    return f"{key}/{variant_key(run['variant'])}" if run.get("variant") else key


def required_files(fold):
    return [PROCESSED / name for name in ("regions.tsv.gz", "sequences.h5", "atac.h5ad",
            f"folds/fold{fold}/fold.json", f"folds/fold{fold}/cells.tsv.gz", f"folds/fold{fold}/metacells.h5ad")]


def fold_identity(fold, number):
    """Validate split/ID metadata without making predictions or computing scores."""
    mc, regions = fold["metacells"], fold["regions"]
    if fold["info"]["fold"] != number or int(mc.uns["fold"]) != number:
        raise ValueError("Fold identity mismatch")
    if fold["info"]["heldout_lineage"] != FOLDS[number] or mc.uns["heldout_lineage"] != FOLDS[number]:
        raise ValueError("Held-out lineage mismatch")
    if not mc.obs_names.is_unique or not regions.peak.is_unique or not fold["cells"].index.is_unique:
        raise ValueError("Duplicate unit, region, or cell IDs")
    if not np.array_equal(mc.var_names.astype(str), regions.peak.astype(str)):
        raise ValueError("Metacell region IDs/order mismatch")
    if not np.array_equal(regions.split, region_split(regions.chrom)):
        raise ValueError("Chromosome split mismatch")
    held = mc.obs.heldout.to_numpy(bool)
    if np.any(held & (mc.obs.split.to_numpy() != "test")):
        raise ValueError("Held-out units occur outside test split")
    tfs = list(map(str, mc.uns["tfs"]))
    if len(set(tfs)) != len(tfs) or mc.obsm["tf_counts"].shape[1] != len(tfs):
        raise ValueError("Invalid TF order")
    return {"fold": number, "heldout_lineage": FOLDS[number],
            "unit_ids_sha256": digest(mc.obs_names.astype(str).tolist()),
            "region_ids_sha256": digest(regions.peak.astype(str).tolist()),
            "tf_order_sha256": digest(tfs), "n_tfs": len(tfs),
            "n_train_units": int((mc.obs.split == "train").sum()),
            "n_train_regions": int((regions.split == "train").sum())}


def validate_data(number, entry):
    files = entry.get("files", {})
    for path in required_files(number):
        expected = files.get(relative(path))
        if not path.is_file():
            raise ValueError(f"Missing input: {path}")
        if not expected:
            raise ValueError(f"Missing expected SHA-256: {path}")
        if sha256(path) != expected:
            raise ValueError(f"Data hash mismatch: {path}")
    provenance = entry.get("provenance", {})
    if not provenance.get("source") or not provenance.get("training_code_revision"):
        raise ValueError("Missing original-data source or training code provenance")
    fold = load_fold(number, sequences=False)
    identity = fold_identity(fold, number)
    if identity != entry.get("identity"):
        raise ValueError(f"Fold {number} identity/TF-order fingerprint mismatch")
    with h5py.File(PROCESSED / "sequences.h5") as seq:
        if seq["onehot"].shape != (len(fold["regions"]), 1344, 4):
            raise ValueError("Sequence shape mismatch")
        if not np.array_equal(seq["peak"][:].astype(str), fold["regions"].peak.astype(str)):
            raise ValueError("Sequence region IDs/order mismatch")
    return identity


def validate_run(run, identity):
    from ml4fg.final_inference import load_checkpoint, selected_checkpoint_info, selected_weights

    report_path = resolve(run["report_path"])
    if sha256(report_path) != run.get("report_sha256"):
        raise ValueError(f"Report hash mismatch: {report_path}")
    report = read_json(report_path)
    config = report["config"]
    if (report["fold"], config["model"], config.get("seed", 0)) != (run["fold"], run["model"], run["seed"]):
        raise ValueError(f"Report identity mismatch: {run_key(run)}")
    if config.get("smoke_steps") is not None:
        raise ValueError("Smoke checkpoints cannot be final results")
    best = min(report["history"], key=lambda row: row["val_bce"])
    checkpoint = load_checkpoint(run | {"checkpoint_path": str(resolve(run["checkpoint_path"]))})
    selected_weights(checkpoint, run["model"])
    info = selected_checkpoint_info(checkpoint, run["model"])
    key = info["progress_key"]
    if report["best"] != {key: best[key]} or info["history"] != report["history"]:
        raise ValueError("Checkpoint/report validation history or selected pass mismatch")
    if not np.isclose(info["best"], best["val_bce"], rtol=0, atol=1e-9):
        raise ValueError("Checkpoint best BCE differs from recorded validation minimum")
    shape = info["config"].get("pairs_shape", info["config"].get("y_shape"))
    if tuple(shape or ()) != (identity["n_train_units"], identity["n_train_regions"]):
        raise ValueError("Checkpoint training dimensions differ from original fold")
    if info["config"].get("seed") != run["seed"]:
        raise ValueError("Checkpoint seed mismatch")
    return run | {"config": config, "selected": {key: best[key], "val_bce": best["val_bce"]},
                  "stopped_by": report["stopped_by"], "training_loop_hours": report["training_loop_hours"],
                  "training_runtime": report["runtime"], "data_identity": identity}


def check_protocol(protocol):
    if protocol.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported protocol schema")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", protocol["experiment_id"]):
        raise ValueError("Invalid experiment ID")
    for matrix in ("selected_for_budget", "reference_matrix"):
        keys = []
        for run in protocol[matrix]:
            if run["model"] not in MODELS or run["fold"] not in FOLDS or run["seed"] < 0:
                raise ValueError(f"Invalid run in {matrix}")
            keys.append(run_key(run))
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(f"Empty or duplicate {matrix}")
    if protocol.get("checkpoint_selection") != "minimum validation-metacells x chr16 BCE":
        raise ValueError("Unsupported checkpoint selection rule")
    if {run_key(r) for r in protocol["reference_matrix"]} != {run_key(r) for r in REFERENCE}:
        raise ValueError("Reference matrix must retain the registered three-model/three-fold/three-seed study")


def preflight(protocol, manifest):
    """Inventory only; never calls inference, baseline fitting, or test scoring."""
    check_protocol(protocol)
    if manifest.get("experiment_id") != protocol["experiment_id"]:
        raise ValueError("Protocol/manifest experiment mismatch")
    runs = {run_key(run): run for run in manifest["runs"]}
    if len(runs) != len(manifest["runs"]):
        raise ValueError("Duplicate run in manifest")
    ready, missing, errors, identities = [], [], [], {}
    for spec in protocol["selected_for_budget"]:
        key, number = run_key(spec), spec["fold"]
        absent = [str(path) for path in required_files(number) if not path.is_file()]
        run = runs.get(key)
        if run is None:
            absent.append(f"manifest run {key}")
        else:
            absent += [str(resolve(run[field])) for field in ("report_path", "checkpoint_path")
                       if not resolve(run[field]).is_file()]
        if absent:
            missing.append({"run": key, "paths": absent})
            continue
        try:
            if number not in identities:
                identities[number] = validate_data(number, manifest["data"][str(number)])
            ready.append(validate_run(run, identities[number]))
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            errors.append({"run": key, "reason": str(exc)})
    return {"status": "ready" if not missing and not errors else "blocked", "ready": ready,
            "missing": missing, "errors": errors, "test_inference_performed": False}


def freeze_selection(protocol_path, manifest_path, snapshot, allow_incomplete=False):
    protocol, manifest = read_json(protocol_path), read_json(manifest_path)
    if protocol.get("status") != "frozen":
        raise ValueError("Freeze the prospective protocol before selecting test models")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", snapshot):
        raise ValueError("Invalid snapshot ID")
    destination = ROOT / "results/final/experiments" / protocol["experiment_id"] / "snapshots" / snapshot
    selection_path = destination / "model_selection.json"
    if selection_path.exists():
        old = read_json(selection_path)
        if old["protocol_sha256"] != sha256(protocol_path) or old["manifest_sha256"] != sha256(manifest_path):
            raise ValueError("Conflicting frozen selection; use a new snapshot")
        for run in old["runs"]:
            if sha256(resolve(run["checkpoint_path"])) != run["checkpoint_sha256"]:
                raise ValueError("Frozen checkpoint hash drift")
        return selection_path
    checked = preflight(protocol, manifest)
    if checked["errors"] or (checked["missing"] and not allow_incomplete) or not checked["ready"]:
        raise ValueError(json.dumps(checked, indent=2))
    frozen = []
    for run in checked["ready"]:
        source = resolve(run["checkpoint_path"])
        copy = destination / "checkpoints" / f"fold{run['fold']}_{run['model']}_s{run['seed']}.pt"
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            temporary = copy.with_suffix(".pt.tmp")
            shutil.copyfile(source, temporary)
            if sha256(temporary) != run["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed while copying: {source}")
            temporary.replace(copy)
        if sha256(copy) != run["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint hash mismatch: {copy}")
        frozen.append(run | {"source_checkpoint_path": run["checkpoint_path"], "checkpoint_path": relative(copy)})
    present = {run_key(run) for run in frozen}
    reference_complete = {run_key(run) for run in protocol["reference_matrix"]} <= present
    selection = {"schema_version": SCHEMA, "experiment_id": protocol["experiment_id"], "snapshot": snapshot,
                 "created_at": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
                 "protocol_sha256": sha256(protocol_path), "protocol_content_sha256": digest(protocol),
                 "manifest_sha256": sha256(manifest_path),
                 "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 "source_sha256": source_fingerprints(),
                 "selected_complete": not checked["missing"], "reference_complete": reference_complete,
                 "descriptive_only": not reference_complete or bool(checked["missing"]), "full_study_claim": None,
                 "missing": checked["missing"], "data": {str(f): manifest["data"][str(f)] for f in {r['fold'] for r in frozen}},
                 "runs": frozen}
    write_once(selection_path, selection)
    return selection_path


def prediction_ids(fold):
    mc, regions = fold["metacells"], fold["regions"]
    rows = mc.obs.split.to_numpy() == "test"
    cols = regions.split.isin(["train", "test"]).to_numpy()
    return mc.obs_names[rows].to_numpy(str), regions.loc[cols, "peak"].to_numpy(str), regions.loc[cols, "split"].to_numpy(str)


def save_predictions(path, logits, fold, provenance):
    path = Path(path)
    units, regions, splits = prediction_ids(fold)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != (len(units), len(regions)) or not np.isfinite(logits).all():
        raise ValueError("Invalid prediction shape or nonfinite logits")
    if path.exists():
        raise ValueError(f"Prediction file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, logits=logits, unit_ids=units, region_ids=regions, region_splits=splits)
    temporary.replace(path)
    return provenance | {"schema_version": SCHEMA, "npz_sha256": sha256(path), "shape": list(logits.shape),
                         "unit_ids_sha256": digest(units.tolist()), "region_ids_sha256": digest(regions.tolist()),
                         "region_splits": splits.tolist(), "dtype": "float32", "inference_precision": "float32, no autocast"}


def load_predictions(path, metadata, fold, provenance):
    if any(metadata.get(k) != v for k, v in provenance.items()):
        raise ValueError("Prediction provenance mismatch")
    if sha256(path) != metadata["npz_sha256"]:
        raise ValueError("Prediction hash mismatch")
    units, regions, splits = prediction_ids(fold)
    with np.load(path, allow_pickle=False) as saved:
        for key, expected in (("unit_ids", units), ("region_ids", regions), ("region_splits", splits)):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"Prediction {key} identity/order mismatch")
        logits = saved["logits"]
    if logits.dtype != np.float32 or logits.shape != (len(units), len(regions)) or not np.isfinite(logits).all():
        raise ValueError("Invalid saved logits")
    return logits


def score_rows(fold, model, seed, scored):
    for grid_name, grid in scored["grids"].items():
        for stratum, result in grid["strata"].items():
            base = {"fold": fold, "model": model, "seed": seed, "grid": grid_name, "stratum": stratum,
                    "role": grid.get("role", "model"), "status": result["status"], "reason": result.get("reason", ""),
                    "n_units": result["n_units"], "n_regions": result["n_regions"]}
            for family in ("metrics", "ceilings"):
                groups = result.get(family) or {}
                if groups.get("status") == "unavailable":
                    yield base | {"status": "unavailable", "reason": groups["reason"],
                                  "family": family, "region_subset": "all", "metric": "unavailable", "value": None}
                    continue
                for subset, values in groups.items():
                    if isinstance(values, dict):
                        if values.get("status") == "unavailable":
                            yield base | {"status": "unavailable", "reason": values["reason"],
                                          "family": family, "region_subset": subset, "metric": "unavailable", "value": None}
                            continue
                        for metric, value in values.items():
                            yield base | {"family": family, "region_subset": subset, "metric": metric,
                                          "value": json.dumps(value) if isinstance(value, (dict, list)) else value}
            if not result.get("metrics"):
                yield base | {"family": "metrics", "region_subset": "all", "metric": "unavailable", "value": None}


def evaluate_selection(selection_path, number, out=None, from_predictions=False, device="cpu"):
    from ml4fg.grid import cell_atac

    selection_path = Path(selection_path).resolve()
    selection = read_json(selection_path)
    if selection["schema_version"] != SCHEMA or selection["protocol"]["status"] != "frozen":
        raise ValueError("Invalid frozen selection")
    check_protocol(selection["protocol"])
    if digest(selection["protocol"]) != selection["protocol_content_sha256"]:
        raise ValueError("Frozen protocol content hash mismatch")
    if source_fingerprints() != selection["source_sha256"]:
        raise ValueError("Scientific source changed since selection was frozen")
    present = {run_key(run) for run in selection["runs"]}
    full = {run_key(run) for run in REFERENCE} <= present
    selected = {run_key(run) for run in selection["protocol"]["selected_for_budget"]} <= present
    if (selection["reference_complete"], selection["selected_complete"], selection["descriptive_only"]) != (full, selected, not full or not selected):
        raise ValueError("Frozen selection coverage flags disagree with its actual runs")
    data = selection["data"][str(number)]
    identity = validate_data(number, data)
    runs = [run for run in selection["runs"] if run["fold"] == number]
    if not runs:
        raise ValueError(f"No selected runs for fold {number}")
    output = selection_path.parent / "pbmc" / f"fold{number}"
    if out is not None and Path(out).resolve() != output:
        raise ValueError(f"Output must belong to frozen snapshot: {output}")
    fold = load_fold(number, sequences=not from_predictions)
    # Member alignment is independently checked against metacell counts before scoring.
    cells_atac = cell_atac(fold, ad.read_h5ad(PROCESSED / "atac.h5ad"))
    header = {"schema_version": SCHEMA, "fold": number, "heldout_lineage": FOLDS[number],
              "selection_sha256": sha256(selection_path), "protocol_sha256": selection["protocol_sha256"],
              "selected_complete": selection["selected_complete"], "reference_complete": selection["reference_complete"],
              "descriptive_only": selection["descriptive_only"], "full_study_claim": None}
    scored = [{"name": f"{run['model']}_s{run['seed']}", "label": run["model"], "seed": run["seed"],
               "run": run | {"checkpoint_path": str(resolve(run["checkpoint_path"]))},
               "provenance": {"model": run["model"], "seed": run["seed"], "fold": number, "data_identity": identity,
                              "checkpoint_sha256": run["checkpoint_sha256"], "selection_sha256": sha256(selection_path),
                              "protocol_sha256": selection["protocol_sha256"]}} for run in runs]
    return score_fold(fold, number, scored, output, header, cells_atac=cells_atac,
                      from_predictions=from_predictions, device=device)


def score_fold(fold, number, runs, output, header, *, cells_atac, from_predictions=False, device="cpu"):
    """Predict (or reload the saved predictions of) each of `runs` on the final grids, score them and the baselines
    refitted on `fold`, and write evaluation.json and scores.tsv under `output`. Each run is a dict of `name` (file
    stem), `label` (scores.tsv model), `seed`, `run` (the `final_inference.infer_run` input) and `provenance` (bound
    into the prediction metadata)."""
    from ml4fg.final_inference import infer_run
    from ml4fg.final_scoring import fit_baselines, score_predictions, score_final_baselines, json_compatible
    from ml4fg.metrics import sigmoid

    output = Path(output)
    ceiling_cache = {}
    result = header | {"fitted_baselines": fit_baselines(fold), "models": {}}
    rows = []
    for entry in runs:
        name, provenance = entry["name"], entry["provenance"]
        path, metadata_path = output / "preds" / f"{name}.npz", output / f"{name}.metadata.json"
        if path.exists() and metadata_path.exists():
            logits = load_predictions(path, read_json(metadata_path), fold, provenance)
        elif path.exists() or metadata_path.exists():
            raise ValueError(f"Incomplete prediction/metadata pair after interruption: {path}; preserve it for inspection before retrying")
        elif from_predictions:
            raise ValueError(f"Missing saved predictions or metadata: {path}")
        else:
            logits = infer_run(fold, entry["run"], device=device)
            metadata = save_predictions(path, logits, fold, provenance)
            metadata["runtime"] = {"python": platform.python_version(), "torch": torch.__version__, "device": device}
            write_once(metadata_path, metadata)
        scored = score_predictions(fold, sigmoid(logits), cells_atac=cells_atac, ceiling_cache=ceiling_cache)
        result["models"][name] = scored
        rows.extend(score_rows(number, entry["label"], entry["seed"], scored))
        print(f"Scored fold {number}: {name}", flush=True)
    baseline_scores = score_final_baselines(fold, result["fitted_baselines"], cells_atac=cells_atac,
                                            ceiling_cache=ceiling_cache)
    result.update(baseline_scores)
    for name, scored in baseline_scores["baselines"].items():
        rows.extend(score_rows(number, name, None, scored))
    result = json_compatible(result)
    write_once(output / "evaluation.json", result)
    tsv = output / "scores.tsv"
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if tsv.exists() and tsv.read_text() != buffer.getvalue():
        raise ValueError("Refusing to overwrite scores.tsv")
    tsv.write_text(buffer.getvalue())
    return output / "evaluation.json"


HEADLINE = {"pearson": ("pearson_mean", "pearson_ceiling_mean"), "auroc": ("auroc_mean", "oracle_auroc_mean"),
            "auprc": ("auprc_mean", "oracle_auprc_mean"), "bce": ("bce", "oracle_bce")}


def heldout_headline(evaluation):
    """One row per model or baseline and final grid: held-out-stratum per-region Pearson, AUROC, auPR and BCE over
    all regions, the combined stratum's cross-fitted lineage contrast, and the matching ceilings (None where
    unavailable)."""
    rows = []
    for name, scored in list(evaluation["models"].items()) + list(evaluation["baselines"].items()):
        for grid_name, grid in scored["grids"].items():
            held, combined = grid["strata"]["heldout"], grid["strata"]["combined"]
            metrics = (held.get("metrics") or {}).get("all") or {}
            ceilings = (held.get("ceilings") or {}).get("all") or {}
            contrast = (combined.get("metrics") or {}).get("differential") or {}
            contrast_ceiling = (combined.get("ceilings") or {}).get("differential") or {}
            row = {"fold": evaluation["fold"], "model": name, "role": grid.get("role", "model"), "grid": grid_name,
                   "status": held["status"], "n_heldout_units": held["n_units"]}
            row |= {key: metrics.get(metric) for key, (metric, _) in HEADLINE.items()}
            row["contrast"] = contrast.get("contrast")
            row |= {f"{key}_ceiling": ceilings.get(ceiling) for key, (_, ceiling) in HEADLINE.items()}
            row["contrast_ceiling"] = contrast_ceiling.get("contrast_ceiling")
            rows.append(row)
    return rows
