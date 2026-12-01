"""Copy verified frozen predictions to a new selection without scoring or inference."""
import argparse
import copy
import json
import os
import shutil
import tempfile
from pathlib import Path

from ml4fg import final_eval as F

SOURCE_FILES = ("folds", "seqs", "grid", "model", "xchrom", "train", "train_xchrom",
                "final_inference", "final_eval", "metrics", "final_scoring")
PROTOCOL_FIELDS = ("checkpoint_selection", "inference", "region_splits", "test_units",
                   "secondary_metrics", "variable_regions", "noise_ceilings", "baselines")
ENDPOINT_FIELDS = ("metric", "n_select", "assignment_seeds", "seed_averaging", "comparisons")


def read_selection(path):
    selection = F.read_json(path)
    if selection.get("schema_version") != F.SCHEMA or selection["protocol"].get("status") != "frozen":
        raise ValueError("Both selections must be frozen")
    F.check_protocol(selection["protocol"])
    if F.digest(selection["protocol"]) != selection.get("protocol_content_sha256"):
        raise ValueError("Frozen protocol content hash mismatch")
    runs = {F.run_key(run): run for run in selection["runs"]}
    if len(runs) != len(selection["runs"]):
        raise ValueError("Duplicate run in frozen selection")
    full = {F.run_key(run) for run in F.REFERENCE} <= set(runs)
    complete = {F.run_key(run) for run in selection["protocol"]["selected_for_budget"]} <= set(runs)
    if (selection["reference_complete"], selection["selected_complete"], selection["descriptive_only"]) != (
            full, complete, not full or not complete):
        raise ValueError("Frozen coverage flags disagree with the selected runs")
    return selection, runs


def check_contract(source, destination):
    for key in PROTOCOL_FIELDS:
        if key not in source["protocol"] or source["protocol"][key] != destination["protocol"].get(key):
            raise ValueError(f"Registered evaluation setting differs: {key}")
    for key in ENDPOINT_FIELDS:
        a, b = source["protocol"].get("primary_endpoint", {}), destination["protocol"].get("primary_endpoint", {})
        if key not in a or a[key] != b.get(key):
            raise ValueError(f"Registered primary endpoint differs: {key}")
    for name in SOURCE_FILES:
        relative = f"src/ml4fg/{name}.py"
        expected = source["source_sha256"].get(relative)
        if (not expected or destination["source_sha256"].get(relative) != expected
                or F.sha256(F.ROOT / relative) != expected):
            raise ValueError(f"Inference/evaluation source differs: {relative}")


def provenance(selection, selection_path, run):
    return {"model": run["model"], "seed": run["seed"], "fold": run["fold"],
            "data_identity": run["data_identity"], "checkpoint_sha256": run["checkpoint_sha256"],
            "selection_sha256": F.sha256(selection_path), "protocol_sha256": selection["protocol_sha256"]}


def artifact_paths(selection_path, run):
    output = selection_path.parent / "pbmc" / f"fold{run['fold']}"
    name = f"{run['model']}_s{run['seed']}"
    return output / "preds" / f"{name}.npz", output / f"{name}.metadata.json"


def copy_bytes_once(source, destination, expected):
    if destination.exists():
        if F.sha256(destination) != expected:
            raise ValueError(f"Conflicting destination predictions: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".reuse-", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        if F.sha256(temporary) != expected:
            raise ValueError("Source predictions changed while copying")
        os.link(temporary, destination)  # Fail atomically if another writer created the destination.
    finally:
        temporary.unlink(missing_ok=True)


def reuse_predictions(source_selection, selection):
    source_path, destination_path = Path(source_selection).resolve(), Path(selection).resolve()
    if source_path == destination_path:
        raise ValueError("Source and destination selections must differ")
    source, old_runs = read_selection(source_path)
    destination, new_runs = read_selection(destination_path)
    check_contract(source, destination)
    shared = sorted(set(old_runs) & set(new_runs))
    if not shared:
        raise ValueError("No matching model/fold/seed runs to reuse")
    folds, pending = {}, []
    for key in shared:
        old, new = old_runs[key], new_runs[key]
        for field in ("checkpoint_sha256", "data_identity", "config", "selected", "report_sha256"):
            if field not in old or old[field] != new.get(field):
                raise ValueError(f"Reuse identity differs for {key}: {field}")
        for run in (old, new):
            if F.sha256(F.resolve(run["checkpoint_path"])) != run["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint hash mismatch for {key}")
            if F.sha256(F.resolve(run["report_path"])) != run["report_sha256"]:
                raise ValueError(f"Frozen training report hash mismatch for {key}")
        number = str(old["fold"])
        a, b = source["data"][number], destination["data"][number]
        if a["identity"] != b["identity"] or a["files"] != b["files"] or a["identity"] != old["data_identity"]:
            raise ValueError(f"Processed data identity/files differ for {key}")
        if number not in folds:
            F.validate_data(old["fold"], b)
            folds[number] = F.load_fold(old["fold"], sequences=False)
        fold = folds[number]
        source_npz, source_metadata = artifact_paths(source_path, old)
        destination_npz, destination_metadata = artifact_paths(destination_path, new)
        metadata = F.read_json(source_metadata)
        if metadata.get("schema_version") != F.SCHEMA or metadata.get("inference_precision") != "float32, no autocast":
            raise ValueError("Source inference precision/schema does not match the registered contract")
        audit = metadata.get("validation_replay", {})
        if audit.get("status") != "pass" or audit.get("provenance") != provenance(source, source_path, old):
            raise ValueError("Source predictions lack a passed validation replay")
        F.load_predictions(source_npz, metadata, fold, provenance(source, source_path, old))
        units, regions, splits = F.prediction_ids(fold)
        expected_metadata = {"shape": [len(units), len(regions)], "dtype": "float32",
                             "unit_ids_sha256": F.digest(units.tolist()), "region_ids_sha256": F.digest(regions.tolist()),
                             "region_splits": splits.tolist()}
        if any(metadata.get(k) != v for k, v in expected_metadata.items()):
            raise ValueError("Source prediction metadata disagrees with its verified IDs/shape")
        updated = copy.deepcopy(metadata)
        updated.update(selection_sha256=F.sha256(destination_path), protocol_sha256=destination["protocol_sha256"])
        updated["reuse"] = {
            "method": "byte-identical copy; no inference or scoring",
            "source_selection_path": F.relative(source_path), "source_selection_sha256": F.sha256(source_path),
            "source_protocol_sha256": source["protocol_sha256"],
            "source_prediction_path": F.relative(source_npz), "source_npz_sha256": metadata["npz_sha256"],
            "source_metadata_path": F.relative(source_metadata), "source_metadata_sha256": F.sha256(source_metadata)}
        if destination_npz.exists() and F.sha256(destination_npz) != updated["npz_sha256"]:
            raise ValueError(f"Conflicting destination predictions: {destination_npz}")
        if destination_metadata.exists() and F.read_json(destination_metadata) != updated:
            raise ValueError(f"Conflicting destination metadata: {destination_metadata}")
        pending.append((source_npz, destination_npz, destination_metadata, updated, fold, new))
    # Validate every requested reuse before publishing any destination artifact.
    for source_npz, target_npz, target_metadata, metadata, fold, run in pending:
        copy_bytes_once(source_npz, target_npz, metadata["npz_sha256"])
        F.write_once(target_metadata, metadata)
        F.load_predictions(target_npz, F.read_json(target_metadata), fold, provenance(destination, destination_path, run))
    return {"status": "complete", "reused_runs": shared, "inference_performed": False, "scoring_performed": False,
            "source_selection_sha256": F.sha256(source_path), "selection_sha256": F.sha256(destination_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-selection", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(reuse_predictions(args.source_selection, args.selection), indent=2))


if __name__ == "__main__":
    main()
