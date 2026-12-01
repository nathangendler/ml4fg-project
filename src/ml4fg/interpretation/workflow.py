"""Sequence-only scanning, controlled inference and auditable per-fold artifacts."""

import os
import time

import h5py
import numpy as np

from ml4fg import final_eval as F, train_xchrom as TX
from ml4fg.folds import load_fold
from . import core, motifs, spec as S


def directory(spec):
    return F.ROOT / "data/processed/interpretability" / spec["analysis_id"]


def array_digest(array):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_array_artifact(path, receipt):
    if F.sha256(path) != receipt["sha256"]:
        raise ValueError(f"Changed interpretation arrays: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"Refusing to replace existing predictions: {path}")
    temporary = path.with_suffix(".tmp.npz")
    if temporary.exists():
        raise ValueError("Interrupted array write requires explicit reconciliation")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return {
        "path": F.relative(path),
        "sha256": F.sha256(path),
        "arrays": {
            k: {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "sha256": array_digest(v),
            }
            for k, v in arrays.items()
        },
    }


def scan(spec_path):
    spec = S.validate(spec_path)
    output = directory(spec)
    receipt_path = output / "scan.json"
    spec_hash = F.sha256(F.resolve(spec_path))
    if receipt_path.exists():
        receipt = F.read_json(receipt_path)
        if receipt["spec_sha256"] != spec_hash:
            raise ValueError("Scan belongs to another specification")
        read_array_artifact(F.ROOT / receipt["artifact"]["path"], receipt["artifact"])
        return receipt_path
    indices = spec["runs"][0]["region_indices"]
    if any(e["region_indices"] != indices for e in spec["runs"]):
        raise ValueError("PBMC folds must share the exact sequence grid")
    started = time.monotonic()
    with h5py.File(F.ROOT / "data/processed/pbmc/sequences.h5", "r") as handle:
        dataset = handle["onehot"]
        background = motifs.sequence_background(dataset)
        sequences = dataset[np.array(indices)]
    matrix_map = motifs.load_matrix_map(F.ROOT / spec["inputs_path"])
    result = motifs.scan_sequences(
        sequences,
        matrix_map,
        background,
        pvalue=spec["parameters"]["motif_pvalue"],
        pseudocount=spec["parameters"]["pseudocount"],
    )
    arrays = {
        key: np.asarray(result[key])
        for key in (
            "region_gc",
            "token_gc",
            "token_lengths",
            "edge_class",
            "token_intervals",
        )
    }
    for tf, labels in result["region_labels"].items():
        arrays["region_" + tf] = np.asarray(labels, bool)
    for tf, labels in result["token_labels"].items():
        arrays["token_" + tf] = np.asarray(labels, bool)
    receipt = {
        "schema_version": 1,
        "spec_sha256": spec_hash,
        "background": np.asarray(background).tolist(),
        "scanner": result["scanner"],
        "artifact": save_arrays(output / "scan.npz", arrays),
        "seconds": time.monotonic() - started,
    }
    F.write_once(receipt_path, receipt)
    return receipt_path


def interventions(spec, entry, expression):
    records = []
    controls = []
    active = []
    for focal in spec["focal_tfs"]:
        eligibility = core.intervention_eligibility(
            entry["tfs"],
            focal,
            spec["groups"][focal],
            untrained_tfs=entry["untrained_tfs"],
        )
        for kind in (
            ("singleton",)
            if focal == spec["negative_control"]
            else ("singleton", "group")
        ):
            item = {
                "id": f"{focal}_{kind}",
                "focal": focal,
                "kind": kind,
                "eligibility": eligibility,
            }
            if eligibility["status"] != "ok":
                records.append(item)
                continue
            columns = eligibility[kind]["indices"]
            item["indices"] = columns
            control = core.random_controls(
                expression,
                columns,
                eligibility["trained_mask"],
                unit_ids=entry["unit_ids"],
                exclude_columns=eligibility["group"].get(
                    "exclude_indices", eligibility["group"]["indices"]
                ),
                n_controls=spec["parameters"]["random_controls"],
                seed=spec["parameters"]["random_seed"],
            )
            records.append(item)
            active.append(item)
            controls.append(control)
    return records, active, controls


def run(spec_path, *, number=None, device="cpu", progress=print):
    from .inference import infer_interventions

    spec = S.validate(spec_path)
    spec_hash = F.sha256(F.resolve(spec_path))
    out = directory(spec)
    scan_path = out / "scan.json"
    if not scan_path.exists():
        raise ValueError("Run the sequence-only scan before model inference")
    scan_receipt = F.read_json(scan_path)
    if scan_receipt["spec_sha256"] != spec_hash:
        raise ValueError("Motif scan specification differs")
    read_array_artifact(
        F.ROOT / scan_receipt["artifact"]["path"], scan_receipt["artifact"]
    )
    results = []
    for entry in spec["runs"]:
        fold_number = entry["run"]["fold"]
        if number is not None and fold_number != number:
            continue
        receipt_path = out / f"fold{fold_number}.json"
        if receipt_path.exists():
            receipt = F.read_json(receipt_path)
            if receipt["spec_sha256"] != spec_hash:
                raise ValueError("Inference belongs to another specification")
            read_array_artifact(
                F.ROOT / receipt["artifact"]["path"], receipt["artifact"]
            )
            results.append(receipt_path)
            continue
        fold = load_fold(fold_number)
        expression = TX.cell_inputs(
            fold["metacells"], "tf", fold["metacells"].obs.split.to_numpy() == "train"
        )[entry["unit_indices"]]
        records, active, controls = interventions(spec, entry, expression)
        progress(
            f"Interpret fold {fold_number}: {len(entry['unit_ids'])} metacells, {len(entry['region_ids'])} regions, {len(active)} eligible interventions",
            flush=True,
        )
        result = infer_interventions(
            fold,
            entry["run"],
            entry["unit_indices"],
            entry["region_indices"],
            active,
            controls,
            device=device,
            region_batch=16 if device == "cuda" else 8,
            condition_batch=32 if device == "cuda" else 8,
        )
        arrays = {
            key: result[key]
            for key in (
                "baseline_logits",
                "intervention_logits",
                "control_logits",
                "baseline_attention",
            )
        }
        receipt = {
            "schema_version": 1,
            "spec_sha256": spec_hash,
            "run": entry["run"],
            "unit_ids": entry["unit_ids"],
            "region_ids": entry["region_ids"],
            "interventions": records,
            "active_intervention_ids": [i["id"] for i in active],
            "controls": controls,
            "runtime": result["runtime"],
            "artifact": save_arrays(out / f"fold{fold_number}.npz", arrays),
        }
        F.write_once(receipt_path, receipt)
        results.append(receipt_path)
    if not results:
        raise ValueError(
            "Requested fold is not part of the frozen interpretation scope"
        )
    return results


def collect_rows(spec_path):
    spec = S.validate(spec_path)
    out = directory(spec)
    spec_hash = F.sha256(F.resolve(spec_path))
    scan_receipt = F.read_json(out / "scan.json")
    if scan_receipt["spec_sha256"] != spec_hash:
        raise ValueError("Scan differs from frozen specification")
    scan_arrays = read_array_artifact(
        F.ROOT / scan_receipt["artifact"]["path"], scan_receipt["artifact"]
    )
    rows = {"eligibility": [], "knockout": [], "attention": []}
    receipts = []
    for entry in spec["runs"]:
        number = entry["run"]["fold"]
        receipt_path = out / f"fold{number}.json"
        receipt = F.read_json(receipt_path)
        if (
            receipt["spec_sha256"] != spec_hash
            or receipt["run"] != entry["run"]
            or receipt["unit_ids"] != entry["unit_ids"]
            or receipt["region_ids"] != entry["region_ids"]
        ):
            raise ValueError("Inference receipt identity differs from analysis")
        arrays = read_array_artifact(
            F.ROOT / receipt["artifact"]["path"], receipt["artifact"]
        )
        receipts.append(
            {"path": F.relative(receipt_path), "sha256": F.sha256(receipt_path)}
        )
        for item in receipt["interventions"]:
            identity = {
                "analysis_id": spec["analysis_id"],
                "experiment_id": spec["experiment_id"],
                "snapshot": spec["selection_snapshot"],
                "fold": number,
                "seed": 0,
                "grid": spec["grid"],
                "tf": item["focal"],
                "intervention": item["kind"],
            }
            eligible = item["eligibility"]
            members = eligible[item["kind"]]
            rows["eligibility"].append(
                identity
                | {
                    "status": eligible["status"],
                    "reason": eligible.get("reason"),
                    "included": members.get("included", []),
                    "untrained": members.get("untrained", []),
                    "missing": members.get("missing", []),
                }
            )
            if item["id"] not in receipt["active_intervention_ids"]:
                for cell_type in sorted(set(entry["cell_types"])):
                    skipped = identity | {
                        "cell_type": cell_type,
                        "status": "unavailable",
                        "reason": eligible.get("reason"),
                        "estimate": None,
                        "ci_low": None,
                        "ci_high": None,
                    }
                    rows["knockout"].append(skipped)
                    rows["attention"].append(skipped.copy())
                continue
            index = receipt["active_intervention_ids"].index(item["id"])
            control = receipt["controls"][index]
            member_tfs = [entry["tfs"][i] for i in item["indices"]]
            if any("region_" + tf not in scan_arrays for tf in member_tfs):
                raise ValueError("Included trained member lacks its own verified motif")
            region_labels = np.any(
                [scan_arrays["region_" + tf] for tf in member_tfs], axis=0
            )
            token_labels = np.any(
                [scan_arrays["token_" + tf] for tf in member_tfs], axis=0
            )
            kwargs = {
                "n_bootstrap": spec["parameters"]["bootstrap_replicates"],
                "seed": spec["parameters"]["bootstrap_seed"],
            }
            effect = core.controlled_effects(
                arrays["baseline_logits"],
                arrays["intervention_logits"][index],
                arrays["control_logits"][index],
                region_labels,
                scan_arrays["region_gc"],
                entry["cell_types"],
                control_status=control["status"],
                **kwargs,
            )
            attention = core.attention_association(
                arrays["baseline_attention"][index],
                token_labels,
                scan_arrays["token_gc"],
                scan_arrays["token_lengths"],
                scan_arrays["edge_class"],
                entry["cell_types"],
                **kwargs,
            )
            for kind, values in [("knockout", effect), ("attention", attention)]:
                for value in values:
                    cell_type = value["cell_type"]
                    mask = np.asarray(entry["cell_types"]) == cell_type
                    rows[kind].append(
                        identity
                        | value
                        | {
                            "expected_lineage": cell_type
                            in spec["expected_lineages"][item["focal"]],
                            "heldout_lineage": bool(
                                np.all(np.array(entry["heldout"])[mask])
                            ),
                        }
                    )
    return spec, rows, receipts
