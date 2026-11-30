"""Paired uncertainty from immutable, identity-checked final prediction artifacts."""
import csv
import io
import time
from pathlib import Path

import numpy as np

from ml4fg import final_eval as F
from ml4fg import metrics as M
from ml4fg.final_scoring import final_cells, json_compatible


PRIMARY = ("main_reg", "adaln_reg", "xchrom_tf")
PAIRS = (("main_reg", "xchrom_tf"), ("main_reg", "adaln_reg"))
GRID = "test_metacells_x_chr8_chr9"


def _selection(protocol_path, selection_path):
    selection = F.read_json(selection_path)
    protocol = F.read_json(protocol_path)
    F.check_protocol(protocol)
    if selection["schema_version"] != F.SCHEMA or protocol.get("status") != "frozen":
        raise ValueError("A frozen protocol and selection are required")
    if (selection["protocol"] != protocol or F.sha256(protocol_path) != selection["protocol_sha256"]
            or F.digest(protocol) != selection["protocol_content_sha256"]
            or selection["experiment_id"] != protocol["experiment_id"]):
        raise ValueError("Protocol/selection identity or hash mismatch")
    endpoint = protocol.get("primary_endpoint", {})
    for field, expected_value in {"assignment_seeds": list(M.ASSIGNMENT_SEEDS), "n_select": M.N_SELECT,
                                  "comparisons": [list(pair) for pair in PAIRS]}.items():
        if field in endpoint and endpoint[field] != expected_value:
            raise ValueError(f"Unsupported primary endpoint setting: {field}")
    # Analysis-only files can be added after inference. Every recorded scientific
    # source must still be byte-for-byte identical; never rewrite the selection.
    recorded = selection["source_sha256"]
    if not recorded:
        raise ValueError("Missing frozen source fingerprints")
    for name, expected in recorded.items():
        if not F.resolve(name).is_file() or F.sha256(F.resolve(name)) != expected:
            raise ValueError(f"Frozen scientific source changed: {name}")
    runs = {F.run_key(run): run for run in selection["runs"]}
    if len(runs) != len(selection["runs"]):
        raise ValueError("Duplicate selected run")
    required = {F.run_key(run) for run in protocol["selected_for_budget"]}
    reference = {F.run_key(run) for run in F.REFERENCE}
    if set(runs) - required:
        raise ValueError("Selected runs were not declared in selected_for_budget")
    if (selection["selected_complete"] != (required <= runs.keys())
            or selection["reference_complete"] != (reference <= runs.keys())):
        raise ValueError("Selection coverage flags disagree with selected runs")
    if (not selection["selected_complete"] or not selection["reference_complete"]) and not selection["descriptive_only"]:
        raise ValueError("Incomplete selection must be descriptive only")
    expected = {}
    for spec in protocol["selected_for_budget"]:
        if spec["model"] in PRIMARY:
            if type(spec["seed"]) is not int or type(spec["fold"]) is not int:
                raise ValueError("Fold and seed must be integers")
            expected.setdefault(spec["fold"], {model: set() for model in PRIMARY})[spec["model"]].add(spec["seed"])
    if not expected:
        raise ValueError("No primary models selected")
    for number, models in expected.items():
        if not models[PRIMARY[0]] or any(seeds != models[PRIMARY[0]] for seeds in models.values()):
            raise ValueError(f"Budget-selected primary seeds must match in fold {number}")
    return selection, runs, {number: sorted(models[PRIMARY[0]]) for number, models in expected.items()}


def _prediction(snapshot, selection_path, selection, run, fold, identity):
    number, model, seed = run["fold"], run["model"], run["seed"]
    directory = snapshot / "pbmc" / f"fold{number}"
    path = directory / "preds" / f"{model}_s{seed}.npz"
    sidecar = directory / f"{model}_s{seed}.metadata.json"
    missing = [str(p) for p in (path, sidecar) if not p.is_file()]
    if missing:
        return None, {"run": F.run_key(run), "reason": "missing prediction artifact", "paths": missing}
    if run.get("data_identity") != identity:
        raise ValueError("Selected run data identity mismatch")
    metadata = F.read_json(sidecar)
    provenance = {"fold": number, "model": model, "seed": seed, "data_identity": identity,
                  "checkpoint_sha256": run["checkpoint_sha256"],
                  "selection_sha256": F.sha256(selection_path), "protocol_sha256": selection["protocol_sha256"]}
    logits = F.load_predictions(path, metadata, fold, provenance)
    units, regions, splits = F.prediction_ids(fold)
    expected = {"schema_version": F.SCHEMA, "shape": list(logits.shape), "dtype": "float32",
                "unit_ids_sha256": F.digest(units.tolist()), "region_ids_sha256": F.digest(regions.tolist()),
                "region_splits": splits.tolist()}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Prediction sidecar identity/shape mismatch")
    return (logits[:, splits == "test"], {"run": F.run_key(run), "npz_sha256": metadata["npz_sha256"],
             "metadata_sha256": F.sha256(sidecar), "checkpoint_sha256": run["checkpoint_sha256"]}), None


def _finite_result(result):
    return all(np.isfinite(result[group][field]) for group in ("diff", "a", "b")
               for field in ("estimate", "lo", "hi"))


def compare(protocol_path, selection_path, *, allow_incomplete=False, diagnostic=False, progress=None):
    """Return deterministic scientific results and separate wall-time measurements.

    A diagnostic always uses 100 replicates; final comparisons always use the
    registered 10,000. No training, inference, target fitting or checkpoint load.
    """
    selection_path = Path(selection_path).resolve()
    selection, runs, expected = _selection(protocol_path, selection_path)
    snapshot = selection_path.parent
    n_boot = 100 if diagnostic else M.N_BOOT
    missing, rows, timings, evidence, excluded = [], [], [], {}, {}
    for number, seeds in sorted(expected.items()):
        required = [{"fold": number, "model": model, "seed": seed} for model in PRIMARY for seed in seeds]
        absent = [{"run": F.run_key(spec), "reason": "missing selected run"}
                  for spec in required if F.run_key(spec) not in runs]
        missing.extend(absent)
        if absent and not allow_incomplete:
            raise ValueError(f"Missing budget-selected runs: {absent}")
        available_runs = [runs[F.run_key(spec)] for spec in required if F.run_key(spec) in runs]
        if not available_runs:
            excluded[str(number)] = {"included_seeds": [], "excluded_seeds": seeds,
                                     "reason": "no selected primary runs available"}
            continue
        data = selection["data"][str(number)]
        identity = F.validate_data(number, data)
        fold = F.load_fold(number, sequences=False)
        cell = final_cells(fold)[GRID]
        units, regions, splits = F.prediction_ids(fold)
        target_regions = regions[splits == "test"]
        if (not np.array_equal(cell.unit_table.index.to_numpy(str), units)
                or not np.array_equal(fold["regions"].loc[cell.regions, "peak"].to_numpy(str), target_regions)):
            raise ValueError("Comparison target identity/order mismatch")
        if (not len(units) or not len(target_regions) or not np.isfinite(cell.obs).all()
                or np.any((cell.obs < 0) | (cell.obs > 1))
                or not np.isfinite(cell.unit_table.n_cells).all() or (cell.unit_table.n_cells <= 0).any()):
            raise ValueError("Invalid comparison observations or metacell weights")
        logits = {model: {} for model in PRIMARY}
        prediction_evidence = []
        for run in available_runs:
            loaded, absent = _prediction(snapshot, selection_path, selection, run, fold, identity)
            if absent:
                missing.append(absent)
                if not allow_incomplete:
                    raise ValueError(f"Missing budget-selected predictions: {absent}")
                continue
            values, proof = loaded
            logits[run["model"]][run["seed"]] = values
            prediction_evidence.append(proof)
        shared = sorted(set.intersection(*(set(values) for values in logits.values())))
        dropped = sorted(set(seeds) - set(shared))
        excluded[str(number)] = {"included_seeds": shared, "excluded_seeds": dropped,
                                 "reason": "missing seed dropped from every primary model" if dropped else None}
        if dropped and not allow_incomplete:
            raise ValueError(f"Incomplete matched seed coverage in fold {number}")
        if not shared:
            continue
        # Restrict to the explicitly audited common set before the historical
        # helper (which otherwise silently intersects every supplied model).
        probabilities = M.seed_average({model: {seed: values[seed] for seed in shared}
                                        for model, values in logits.items()})
        evidence[str(number)] = {"data_identity": identity, "files": data["files"],
            "unit_ids_sha256": F.digest(units.tolist()), "region_ids_sha256": F.digest(target_regions.tolist()),
            "unit_metadata_sha256": F.digest(cell.unit_table[["cell_type", "heldout", "n_cells"]].to_dict("split")),
            "predictions": prediction_evidence}
        for model_a, model_b in PAIRS:
            if progress:
                progress(f"fold {number}: {model_a} minus {model_b}, {n_boot} paired replicates")
            start = time.perf_counter()
            result = M.paired_bootstrap(probabilities[model_a], probabilities[model_b], cell.obs,
                                        cell.unit_table, n_boot=n_boot, seed=M.BOOT_SEED, n_select=M.N_SELECT)
            timings.append({"fold": number, "model_a": model_a, "model_b": model_b,
                            "seconds": time.perf_counter() - start})
            finite = _finite_result(result)
            rows.append({"fold": number, "heldout_lineage": F.FOLDS[number], "model_a": model_a,
                         "model_b": model_b, "included_seeds": shared, "excluded_seeds": dropped,
                         "n_units": len(units), "n_seen_units": int((~cell.unit_table.heldout).sum()),
                         "n_heldout_units": int(cell.unit_table.heldout.sum()), "n_regions": len(target_regions),
                         "status": "available" if finite else "undefined", "bootstrap": result,
                         "difference_ci_above_zero": M.fold_win(result) if finite else None,
                         "fold_win": None, "descriptive_only": True})
    if not rows:
        raise ValueError("No fold has a matched primary seed trio with predictions")
    selected_complete = selection["selected_complete"] and not missing
    reference_complete = (selection["reference_complete"] and selected_complete
                          and set(expected) == {1, 2, 3}
                          and all(item["included_seeds"] == [0, 1, 2] for item in excluded.values()))
    descriptive = (diagnostic or selection["descriptive_only"] or not reference_complete
                   or any(row["status"] != "available" for row in rows))
    claims = {}
    for model_a, model_b in PAIRS:
        pair_rows = [row for row in rows if (row["model_a"], row["model_b"]) == (model_a, model_b)]
        eligible = not descriptive and {row["fold"] for row in pair_rows} == {1, 2, 3}
        for row in pair_rows:
            row["descriptive_only"] = not eligible
            row["fold_win"] = row["difference_ci_above_zero"] if eligible else None
        claims[f"{model_a}_minus_{model_b}"] = M.overall_claim(row["fold_win"] for row in pair_rows) if eligible else None
    analysis_paths = [Path(__file__), F.ROOT / "scripts/final_compare.py"]
    report = {"schema_version": 1, "experiment_id": selection["experiment_id"], "snapshot": selection["snapshot"],
        "selection_sha256": F.sha256(selection_path), "protocol_sha256": selection["protocol_sha256"],
        "frozen_source_sha256": selection["source_sha256"],
        "analysis_source_sha256": {str(path.relative_to(F.ROOT)) if path.is_relative_to(F.ROOT) else str(path): F.sha256(path)
                                   for path in analysis_paths if path.is_file()},
        "grid": GRID, "diagnostic": diagnostic, "descriptive_only": descriptive,
        "selected_complete": selected_complete, "reference_complete": reference_complete,
        "parameters": {"n_boot": n_boot, "bootstrap_seed": M.BOOT_SEED, "n_select": M.N_SELECT,
                       "assignment_seeds": list(M.ASSIGNMENT_SEEDS), "seed_averaging": "mean sigmoid probabilities",
                       "interval": "paired 95% percentile", "comparisons_adjusted_for_multiplicity": False},
        "missing": missing, "seed_coverage": excluded, "input_evidence": evidence,
        "ignored_nonprimary_runs": [F.run_key(run) for run in selection["runs"] if run["model"] not in PRIMARY],
        "rows": rows, "overall_claim": claims,
        "limitations": ["Single-model intervals are descriptive; selection is repeated within each bootstrap.",
                        "The paired bootstrap conditions on the included training seeds; it does not estimate training-seed variation.",
                        "The two pairwise comparisons are reported separately without a family-wise claim."]
                       + (["Partial reference coverage or descriptive selection: no model-superiority claim."] if descriptive else [])
                       + (["Timing diagnostic only; 100 replicates are not final scientific intervals."] if diagnostic else [])}
    return json_compatible(report), timings


def comparison_tsv(report):
    output = io.StringIO()
    fields = ["experiment_id", "snapshot", "selection_sha256", "protocol_sha256", "diagnostic",
              "fold", "heldout_lineage", "model_a", "model_b", "included_seeds", "excluded_seeds", "n_units", "n_regions",
              "a_estimate", "a_lo", "a_hi", "b_estimate", "b_lo", "b_hi", "diff_estimate", "diff_lo", "diff_hi",
              "n_boot", "bootstrap_seed", "n_select", "n_assignments", "n_undefined", "status", "descriptive_only",
              "fold_win", "difference_ci_above_zero", "overall_claim"]
    writer = csv.DictWriter(output, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in report["rows"]:
        values = {key: row[key] for key in fields if key in row}
        values |= {key: report[key] for key in ("experiment_id", "snapshot", "selection_sha256", "protocol_sha256", "diagnostic")}
        values |= {key: report["parameters"][key] for key in ("bootstrap_seed", "n_select")}
        values["n_assignments"] = len(report["parameters"]["assignment_seeds"])
        values |= {f"{group}_{field}": row["bootstrap"][group][field]
                   for group in ("a", "b", "diff") for field in ("estimate", "lo", "hi")}
        values |= {key: row["bootstrap"][key] for key in ("n_boot", "n_undefined")}
        values["overall_claim"] = report["overall_claim"][f"{row['model_a']}_minus_{row['model_b']}"]
        for key in ("included_seeds", "excluded_seeds"):
            values[key] = ",".join(map(str, values[key]))
        writer.writerow(values)
    return output.getvalue()


def write_comparisons(report, selection_path, *, diagnostic_output=None):
    """Write new analysis files, refusing both conflicting and diagnostic final outputs."""
    if report["diagnostic"]:
        if diagnostic_output is None:
            raise ValueError("A diagnostic requires a separate scratch output")
        path = Path(diagnostic_output).resolve()
        if path.is_relative_to((F.ROOT / "results").resolve()):
            raise ValueError("Diagnostic output must be outside results/")
    else:
        if diagnostic_output is not None:
            raise ValueError("Final comparisons must use the frozen snapshot output directory")
        path = Path(selection_path).resolve().parent / "uncertainty" / "primary_comparisons.json"
    if path.suffix != ".json":
        raise ValueError("Comparison output must end in .json")
    table = path.with_suffix(".tsv")
    tsv = comparison_tsv(report)
    # Check both before writing either, so a stale table cannot leave a new JSON.
    if path.exists() and F.read_json(path) != report:
        raise ValueError(f"Refusing to overwrite frozen artifact: {path}")
    if table.exists() and table.read_text() != tsv:
        raise ValueError(f"Refusing to overwrite frozen artifact: {table}")
    F.write_once(path, report)
    if not table.exists():
        with table.open("x") as stream:
            stream.write(tsv)
    return path
