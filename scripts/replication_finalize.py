"""Finish the fixed replication queue: six bounded inference jobs, then CPU reports.

This continuation does not train, choose new runs, retry, or schedule further work.
Its exclusive journal deliberately requires manual reconciliation after failure.
"""
import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from ml4fg import final_budget as B, final_compare as C, final_eval as F, final_runs as R

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "replication-2026-11-30"
OLD_SELECTION = "results/final/experiments/pbmc-final/snapshots/evaluation-2026-11-29/model_selection.json"
NEW_RUNS = [{"fold": fold, "model": model, "seed": 0} for fold in (2, 3) for model in R.PRIMARY]
ALL_KEYS = {F.run_key(run) for run in NEW_RUNS} | {f"fold1/{model}/seed0" for model in R.PRIMARY}


def script(name):
    spec = importlib.util.spec_from_file_location("finalize_" + name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Q, I, U = script("replication_queue"), script("final_modal_infer"), script("reuse_final_predictions")
DRIVERS = ("replication_finalize", "replication_queue", "replication_dispatch", "final_modal_infer",
           "reuse_final_predictions", "replication_summary")


def relative(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Finalization artifacts must remain inside this project")
    return str(path.relative_to(ROOT))


def checked(relative_path, digest):
    path = (ROOT / I.relative_path(relative_path)).resolve()
    relative(path)
    if F.sha256(path) != digest:
        raise ValueError(f"Frozen file changed: {relative_path}")
    return path


def check_drivers(journal):
    for path, digest in journal["driver_sha256"].items():
        checked(path, digest)


def queue_state(plan_path, plan, plan_hash):
    checked(relative(plan_path), plan_hash)
    checked(plan["protocol_path"], plan["protocol_sha256"])
    if Q.M.source_hash(ROOT) != plan["source_sha256"]:
        raise ValueError("Scientific source changed since the fixed queue started")
    path = ROOT / "data/recovery_reports" / f"replication-{plan_hash[:20]}.queue.json"
    journal = F.read_json(path)
    if journal["plan_sha256"] != plan_hash or journal["plan_path"] != relative(plan_path):
        raise ValueError("Queue journal does not belong to the exact fixed plan")
    if journal["status"] not in {"ready", "started", "complete"}:
        raise ValueError("Training queue failed or needs manual reconciliation")
    return path, journal


def wait_queue(plan_path, plan, plan_hash, *, wait=False, max_wait_hours=48):
    if type(max_wait_hours) not in (int, float) or not math.isfinite(max_wait_hours) or not 0 < max_wait_hours <= 48:
        raise ValueError("Queue wait must be positive and bounded to at most 48 hours")
    deadline = time.monotonic() + max_wait_hours * 3600
    while True:
        path, journal = queue_state(plan_path, plan, plan_hash)
        if journal["status"] == "complete":
            return path, journal
        if not wait or time.monotonic() >= deadline:
            raise ValueError("Exact finite training queue has not completed")
        time.sleep(min(60, max(0, deadline - time.monotonic())))


def audit_completed_queue(plan, queue_path, queue):
    if queue["status"] != "complete" or queue["next_index"] != len(plan["jobs"]) or len(queue["events"]) != len(plan["jobs"]):
        raise ValueError("Every predeclared training job must have a terminal queue event")
    protocol, manifest, entries = Q.validate_plan(plan, queue["manifest_sha256"])
    Q.verify_reservations(plan, F.read_json(ROOT / "results/phase7/modal_usage.json"), queue)
    if {F.run_key(run) for run in protocol["selected_for_budget"]} != ALL_KEYS:
        raise ValueError("Finalization is limited to the frozen nine-run seed-zero tier")
    if set(plan["run_caps_hours"]) != {F.run_key(run) for run in NEW_RUNS}:
        raise ValueError("Finalization requires the exact six newly trained runs")
    for spec, event in zip(plan["jobs"], queue["events"]):
        if event["job_id"] != spec["job_id"] or event["status"] not in {"complete", "cancelled"}:
            raise ValueError("Terminal event differs from the fixed job order")
        if event["status"] == "complete":
            checked(event["job_path"], event["job_sha256"])
            record = F.read_json(checked(f"data/recovery_reports/{spec['job_id']}.dispatch.json", event["dispatch_record_sha256"]))
            if record["status"] != "complete" or record["job_sha256"] != event["job_sha256"]:
                raise ValueError("Completed queue event lacks its exact dispatch receipt")
            checked(record["outcome_path"], record["outcome_sha256"])
    final_runs = []
    for spec in NEW_RUNS:
        key = F.run_key(spec)
        _, report = Q.prior_state(protocol, entries[key])
        cap = plan["run_caps_hours"][key]
        if report is None or (report["stopped_by"] not in {"patience", "backstop"} and report["training_loop_hours"] < cap):
            raise ValueError(f"Intermediate budget checkpoint cannot be finalized: {key}")
        final_runs.append({"run": key, "cap_hours": cap, "hours": report["training_loop_hours"],
                           "stopped_by": report["stopped_by"], "checkpoint_sha256": report["checkpoint_sha256"]})
    audit = R.check_manifest(protocol, manifest)
    if audit["status"] != "complete" or not audit["selected_complete"] or len(audit["runs"]) != 9:
        raise ValueError("All nine selected runs must pass the manifest audit")
    return protocol, {"queue_path": relative(queue_path), "queue_sha256": F.sha256(queue_path),
                      "manifest_sha256": queue["manifest_sha256"], "manifest_audit": audit, "final_runs": final_runs}


def reference_old_evaluation(source, destination):
    old = F.read_json(source)
    path = source.parent / "pbmc/fold1/evaluation.json"
    report = F.read_json(path)
    if (report["fold"] != 1 or report["selection_sha256"] != F.sha256(source)
            or report["protocol_sha256"] != old["protocol_sha256"]
            or set(report["models"]) != {f"{model}_s0" for model in R.PRIMARY}):
        raise ValueError("Original fold-one evaluation does not match its frozen selection")
    scores = path.with_name("scores.tsv")
    reference = {"schema_version": 1, "method": "Original evaluation retained by reference; no model rescoring",
                 "source_selection_path": relative(source), "source_selection_sha256": F.sha256(source),
                 "evaluation_path": relative(path), "evaluation_sha256": F.sha256(path),
                 "scores_path": relative(scores), "scores_sha256": F.sha256(scores)}
    target = destination.parent / "pbmc/fold1/evaluation-reference.json"
    F.write_once(target, reference)
    return target


def budget_ready(ledger):
    totals = B.accounting(ledger)
    caps = ledger["replication_budget"]["purpose_caps_usd"]
    if (totals["running_workers"] or totals["accounted_usd"] + totals["future_inference_reserve_usd"] > 27 + 1e-9
            or any(totals["by_purpose_usd"][purpose] > cap + 1e-9 for purpose, cap in caps.items())):
        raise ValueError("Inference requires an idle ledger within all protected budget reserves")


def reserve_bundle(ledger):
    budget_ready(ledger)
    reservations = []
    for spec in NEW_RUNS:
        job_id = f"replication-infer-f{spec['fold']}-{spec['model']}-s0-20261130"
        ledger, reservation = B.reserve(ledger, job_id, purpose="inference", run_key=F.run_key(spec), gpu="T4", timeout_seconds=900)
        reservations.append(reservation)
    return ledger, reservations


def stage_inputs(selection_path, *, modal_command, log, volume_created):
    selection = F.read_json(selection_path)
    inputs = {relative(selection_path): F.sha256(selection_path)}
    for number in (2, 3):
        for path in F.required_files(number):
            if path.name != "atac.h5ad":
                name = relative(path)
                inputs[name] = selection["data"][str(number)]["files"][name]
    for spec in NEW_RUNS:
        run = I.selected_run(selection, spec["fold"], spec["model"], 0)
        inputs[run["checkpoint_path"]] = run["checkpoint_sha256"]
    for name, digest in inputs.items():
        checked(name, digest)
    listing = subprocess.run([modal_command, "volume", "list", "--json"], cwd=ROOT, check=True,
                             timeout=120, stdout=subprocess.PIPE, stderr=log, text=True)
    names = {row["name"] for row in json.loads(listing.stdout)}
    if I.VOLUME_NAME in names:
        raise ValueError("Inference Volume unexpectedly exists; do not adopt or overwrite it")
    subprocess.run([modal_command, "volume", "create", I.VOLUME_NAME], cwd=ROOT, check=True,
                   timeout=120, stdout=log, stderr=subprocess.STDOUT)
    volume_created(I.VOLUME_NAME)
    for name, digest in inputs.items():
        source = checked(name, digest)
        subprocess.run([modal_command, "volume", "put", I.VOLUME_NAME, str(source), "/" + name, "--force"],
                       cwd=ROOT, check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT)
    return inputs


def verify_local_completion(selection_path, old_path, journal):
    checked(relative(selection_path), journal["selection_sha256"])
    selection = F.read_json(selection_path)
    if len(journal["inference_jobs"]) != 6 or any(job["status"] != "complete" for job in journal["inference_jobs"]):
        raise ValueError("Six verified inference receipts are required before cleanup")
    for run in selection["runs"]:
        checked(run["checkpoint_path"], run["checkpoint_sha256"])
        checked(run["report_path"], run["report_sha256"])
        if run["fold"] != 1:
            validate_outputs(inference_paths(selection_path, run), selection_path, run, I.source_hash(ROOT))
    # This helper only verifies and retains byte-identical saved fold-one artifacts.
    U.reuse_predictions(old_path, selection_path)
    for job in journal["inference_jobs"]:
        for artifact in job["artifacts"].values():
            checked(artifact["path"], artifact["sha256"])


def cleanup_volumes(journal, journal_path, *, modal_command, log):
    expected = {I.VOLUME_NAME, Q.M.VOLUME_NAME}
    if {volume["name"] for volume in journal["volumes"]} != expected or len(journal["volumes"]) != 2:
        raise ValueError("Cleanup is restricted to the two task-owned Volumes")
    for volume in journal["volumes"]:
        if volume["cleanup_status"] != "retained" or not volume.get("ownership_evidence"):
            raise ValueError("Volume ownership or cleanup state is ambiguous")
        subprocess.run([modal_command, "volume", "delete", volume["name"], "--yes"], cwd=ROOT, check=True,
                       timeout=120, stdout=log, stderr=subprocess.STDOUT)
        listing = subprocess.run([modal_command, "volume", "list", "--json"], cwd=ROOT, check=True,
                                 timeout=120, stdout=subprocess.PIPE, stderr=log, text=True)
        if volume["name"] in {row["name"] for row in json.loads(listing.stdout)}:
            raise ValueError("Volume remains present after cleanup request")
        volume.update(cleanup_status="deleted", deleted_at_utc=datetime.now(timezone.utc).isoformat())
        R.atomic_json(journal_path, journal)


def inference_paths(selection_path, run):
    npz, metadata = U.artifact_paths(selection_path, run)
    return {"predictions": npz, "metadata": metadata,
            "validation_replay": metadata.with_name(f"{run['model']}_s{run['seed']}.validation-replay.json")}


def validate_outputs(paths, selection_path, run, source_hash):
    selection = F.read_json(selection_path)
    fold = F.load_fold(run["fold"], sequences=False)
    provenance = U.provenance(selection, selection_path, run)
    metadata, audit = F.read_json(paths["metadata"]), F.read_json(paths["validation_replay"])
    F.load_predictions(paths["predictions"], metadata, fold, provenance)
    units, regions, splits = F.prediction_ids(fold)
    expected = {"schema_version": F.SCHEMA, "inference_precision": "float32, no autocast", "dtype": "float32",
                "shape": [len(units), len(regions)], "unit_ids_sha256": F.digest(units.tolist()),
                "region_ids_sha256": F.digest(regions.tolist()), "region_splits": splits.tolist()}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Prediction metadata schema, precision, shape or ordered IDs differ")
    val_units = int((fold["metacells"].obs.split == "val").sum())
    val_regions = int((fold["regions"].chrom == "chr16").sum())
    expected_audit = {"status": "pass", "provenance": provenance, "source_sha256": source_hash,
                      "grid": "val_metacells_x_chr16", "n_units": val_units, "n_regions": val_regions,
                      "historical_amp": bool(run["config"]["amp"]), "device": "cuda", "tolerance": .001}
    if metadata.get("validation_replay") != audit or any(audit.get(key) != value for key, value in expected_audit.items()):
        raise ValueError("Separate/inline validation replay or provenance disagrees")
    values = ("reported_bce", "historical_precision_bce", "float32_bce", "historical_absolute_difference", "float32_absolute_difference")
    if any(type(audit.get(key)) not in (int, float) or not math.isfinite(audit[key]) for key in values):
        raise ValueError("Validation replay contains nonfinite metrics")
    difference = abs(audit["historical_precision_bce"] - audit["reported_bce"])
    if (not math.isclose(audit["reported_bce"], run["selected"]["val_bce"], rel_tol=0, abs_tol=1e-9)
            or difference > .001 or not math.isclose(difference, audit["historical_absolute_difference"], rel_tol=0, abs_tol=1e-9)
            or not math.isclose(abs(audit["float32_bce"] - audit["reported_bce"]), audit["float32_absolute_difference"], rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Validation replay does not reproduce the selected validation score")
    runtime = metadata.get("runtime", {})
    if (any(runtime.get(key) != value for key, value in {"device": "cuda", "source_sha256": source_hash,
            "timeout_seconds": 900, "cpu_limit": 2, "memory_limit_mib": 8192}.items()) or "T4" not in runtime.get("gpu", "")
            or type(runtime.get("elapsed_seconds")) not in (int, float) or not math.isfinite(runtime["elapsed_seconds"])
            or not 0 < runtime["elapsed_seconds"] <= 900):
        raise ValueError("Inference runtime differs from the bounded T4 resources")
    return {"hashes": {key: F.sha256(path) for key, path in paths.items()}, "runtime": runtime, "validation_replay": audit}


def infer_one(selection_path, run, reservation, journal, journal_path, *, modal_command):
    if F.run_key(run) not in {F.run_key(spec) for spec in NEW_RUNS}:
        raise ValueError("Only the six new fold-two/fold-three runs may use GPU inference")
    paths = inference_paths(selection_path, run)
    if any(path.exists() for path in paths.values()):
        raise ValueError("New-run inference artifacts already exist; inspect before any dispatch")
    ledger_path = ROOT / "results/phase7/modal_usage.json"
    ledger = F.read_json(ledger_path)
    budget_ready(ledger)
    current = next(r for r in ledger["replication_budget"]["reservations"] if r["job_id"] == reservation["job_id"])
    if current != reservation:
        raise ValueError("Reserved inference bundle changed")
    ledger, running = B.dispatch(ledger, reservation["job_id"])
    B.validate_reservation(running, gpu="T4", timeout_seconds=900, run_key=F.run_key(run))
    source_hash = I.source_hash(ROOT)
    record = {"job_id": running["job_id"], "run": F.run_key(run), "reservation": running,
              "selection_sha256": F.sha256(selection_path), "source_sha256": source_hash,
              "checkpoint_sha256": run["checkpoint_sha256"], "data_identity": run["data_identity"],
              "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(), "returncode": None}
    journal["inference_jobs"].append(record)
    R.atomic_json(journal_path, journal)
    R.atomic_json(ledger_path, ledger)
    started = time.monotonic()
    log_path = ROOT / "data/recovery_reports" / f"{running['job_id']}.finalize.log"
    try:
        with log_path.open("x") as log:
            process = subprocess.run([modal_command, "run", "scripts/final_modal_infer.py", "--selection", relative(selection_path),
                                      "--fold", str(run["fold"]), "--model", run["model"], "--seed", "0"],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1620)
        record["returncode"] = process.returncode
    finally:
        record.update(dispatch_wall_seconds=time.monotonic() - started, log_path=relative(log_path))
        app_ids = set(re.findall(r"\bap-[A-Za-z0-9]+\b", log_path.read_text(errors="replace"))) if log_path.exists() else set()
        record["app_id"] = next(iter(app_ids)) if len(app_ids) == 1 else None
        R.atomic_json(journal_path, journal)
    if record["returncode"] != 0 or record["app_id"] is None:
        raise ValueError("Inference CLI failed or has no unique app receipt; liability retained")
    with tempfile.TemporaryDirectory(prefix=running["job_id"] + "-", dir=ROOT / "data/recovery_reports") as temporary:
        downloaded = {}
        for key, target in paths.items():
            path = Path(temporary) / target.name
            subprocess.run([modal_command, "volume", "get", I.VOLUME_NAME, "/" + relative(target), str(path), "--force"],
                           cwd=ROOT, check=True, timeout=300, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            downloaded[key] = path
        verified = validate_outputs(downloaded, selection_path, run, source_hash)
        for key, target in paths.items():
            I.copy_verified(downloaded[key], target, verified["hashes"][key])
    ledger = F.read_json(ledger_path)
    if next(r for r in ledger["replication_budget"]["reservations"] if r["job_id"] == running["job_id"]) != running:
        raise ValueError("Running reservation changed during inference collection")
    wall = max(time.monotonic() - started, verified["runtime"]["elapsed_seconds"])
    finished = B.finish(ledger, running["job_id"], status="complete", dispatch_wall_seconds=wall, app_id=record["app_id"])
    record.update(status="complete", accounted_wall_seconds=wall, artifacts={key: {"path": relative(paths[key]), "sha256": digest}
                                                                          for key, digest in verified["hashes"].items()},
                  runtime=verified["runtime"], validation_replay=verified["validation_replay"])
    F.write_once(selection_path.parent / "inference_receipts" / f"{running['job_id']}.json", record)
    R.atomic_json(ledger_path, finished)
    R.atomic_json(journal_path, journal)


def execute(plan_path, *, modal_command="modal", wait=False, max_wait_hours=48):
    plan_path = Path(plan_path).resolve()
    relative(plan_path)
    plan, plan_hash = F.read_json(plan_path), F.sha256(plan_path)
    queue_state(plan_path, plan, plan_hash)  # The exact finite queue must already exist.
    journal_path = plan_path.parent / "finalization.json"
    journal = {"schema_version": 1, "plan_path": relative(plan_path), "plan_sha256": plan_hash,
               "queue_source_sha256": plan["source_sha256"], "snapshot": SNAPSHOT, "status": "waiting_for_queue",
               "started_at_utc": datetime.now(timezone.utc).isoformat(), "inference_jobs": [],
               "driver_sha256": {f"scripts/{name}.py": F.sha256(ROOT / f"scripts/{name}.py") for name in DRIVERS}}
    with journal_path.open("x") as stream:
        json.dump(journal, stream, indent=2, allow_nan=False)
    try:
        queue_path, queue = wait_queue(plan_path, plan, plan_hash, wait=wait, max_wait_hours=max_wait_hours)
        check_drivers(journal)
        journal["status"] = "auditing"
        R.atomic_json(journal_path, journal)
        protocol, audit = audit_completed_queue(plan, queue_path, queue)
        old_path = checked(OLD_SELECTION, protocol["previous_snapshot_sha256"])
        selection_path = F.freeze_selection(ROOT / plan["protocol_path"], ROOT / plan["manifest_path"], SNAPSHOT)
        selection = F.read_json(selection_path)
        if {F.run_key(run) for run in selection["runs"]} != ALL_KEYS or len(selection["runs"]) != 9:
            raise ValueError("Frozen selection must contain exactly the registered nine runs")
        F.write_once(selection_path.parent / "training-completion-audit.json", audit)
        reused = U.reuse_predictions(old_path, selection_path)
        if set(reused["reused_runs"]) != {f"fold1/{model}/seed0" for model in R.PRIMARY}:
            raise ValueError("Exactly the original three fold-one predictions must be reused")
        reference = reference_old_evaluation(old_path, selection_path)
        for spec in NEW_RUNS:
            if any(path.exists() for path in inference_paths(selection_path, spec).values()):
                raise ValueError("New inference output already exists; no duplicate GPU work is allowed")
        ledger_path = ROOT / "results/phase7/modal_usage.json"
        ledger, reservations = reserve_bundle(F.read_json(ledger_path))
        R.atomic_json(ledger_path, ledger)
        journal.update(status="staging", selection_path=relative(selection_path), selection_sha256=F.sha256(selection_path),
                       reused_predictions=reused, evaluation_reference=relative(reference), reservations=reservations,
                       volumes=[{"name": Q.M.VOLUME_NAME, "cleanup_status": "retained",
                                 "ownership_evidence": {"queue_path": relative(queue_path), "queue_sha256": F.sha256(queue_path)}}])
        R.atomic_json(journal_path, journal)

        def created(name):
            journal["volumes"].append({"name": name, "cleanup_status": "retained",
                                       "ownership_evidence": "Fresh creation after verifying absence by Modal Volume listing",
                                       "created_at_utc": datetime.now(timezone.utc).isoformat()})
            R.atomic_json(journal_path, journal)

        with (ROOT / "data/recovery_reports/replication-finalize-staging.log").open("x") as log:
            journal["staged_inputs"] = stage_inputs(selection_path, modal_command=modal_command, log=log, volume_created=created)
        journal["status"] = "inference"
        R.atomic_json(journal_path, journal)
        for spec, reservation in zip(NEW_RUNS, reservations):
            check_drivers(journal)
            queue_state(plan_path, plan, plan_hash)
            checked(relative(selection_path), journal["selection_sha256"])
            run = I.selected_run(selection, spec["fold"], spec["model"], spec["seed"])
            infer_one(selection_path, run, reservation, journal, journal_path, modal_command=modal_command)
        journal["status"] = "cpu_scoring"
        R.atomic_json(journal_path, journal)
        check_drivers(journal)
        evaluations = {str(number): relative(F.evaluate_selection(selection_path, number, from_predictions=True, device="cpu"))
                       for number in (2, 3)}
        report, timings = C.compare(ROOT / plan["protocol_path"], selection_path, progress=lambda message: print(message, flush=True))
        comparisons = C.write_comparisons(report, selection_path)
        before = {relative(path): F.sha256(path) for path in (comparisons, comparisons.with_suffix(".tsv"))}
        journal["status"] = "cpu_verification"
        R.atomic_json(journal_path, journal)
        replay, replay_timings = C.compare(ROOT / plan["protocol_path"], selection_path,
                                           progress=lambda message: print("Reproduce: " + message, flush=True))
        C.write_comparisons(replay, selection_path)  # Conflicting regenerated values are rejected.
        after = {name: F.sha256(ROOT / name) for name in before}
        if before != after:
            raise ValueError("Saved-prediction comparison regeneration changed JSON/TSV bytes")
        reproduction = {"status": "pass", "method": "Second complete 10000-replicate CPU comparison from saved predictions",
                        "hashes_before": before, "hashes_after": after, "inference_performed": False,
                        "timings": replay_timings}
        with (ROOT / "data/recovery_reports/replication-finalize-summary.log").open("x") as log:
            subprocess.run([sys.executable, "-I", str(ROOT / "scripts/replication_summary.py"), "--selection", str(selection_path)],
                           cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
        artifacts = {"fold1_evaluation_reference": reference, "comparisons": comparisons,
                     "summary": selection_path.parent / "SUMMARY.md", "budget": selection_path.parent / "cost_at_completion.json",
                     "summary_provenance": selection_path.parent / "summary_provenance.json"}
        artifacts.update({f"fold{fold}_evaluation": ROOT / path for fold, path in evaluations.items()})
        artifact_hashes = {key: {"path": relative(path), "sha256": F.sha256(path)} for key, path in artifacts.items()}
        check_drivers(journal)
        verify_local_completion(selection_path, old_path, journal)
        journal["status"] = "cleanup"
        R.atomic_json(journal_path, journal)
        with (ROOT / "data/recovery_reports/replication-finalize-cleanup.log").open("x") as log:
            cleanup_volumes(journal, journal_path, modal_command=modal_command, log=log)
        index = {"schema_version": 1, "selection_sha256": F.sha256(selection_path), "plan_sha256": plan_hash,
                 "inference_jobs": journal["inference_jobs"], "comparison_timings": timings,
                 "saved_predictions_reproduction": reproduction, "artifacts": artifact_hashes, "volumes": journal["volumes"]}
        F.write_once(selection_path.parent / "finalization-index.json", index)
        journal.update(status="complete", finalization_index=relative(selection_path.parent / "finalization-index.json"),
                       finished_at_utc=datetime.now(timezone.utc).isoformat())
        R.atomic_json(journal_path, journal)
        return journal
    except BaseException as error:
        journal.update(status="failed", error_type=type(error).__name__, error=str(error), failed_at_utc=datetime.now(timezone.utc).isoformat())
        R.atomic_json(journal_path, journal)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--modal", default="modal")
    parser.add_argument("--wait-for-queue", action="store_true")
    parser.add_argument("--max-wait-hours", type=float, default=48)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(execute(args.plan, modal_command=args.modal, wait=args.wait_for_queue, max_wait_hours=args.max_wait_hours), indent=2))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Replication finalization stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
