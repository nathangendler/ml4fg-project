"""Collect one completed remote inference after a client deserialization failure.

An admitted, hash-bound plan is required. --check is read-only. Execution preserves
the failed CLI receipt, collects its existing outputs without inference, then uses
the frozen continuation for exactly five unstarted jobs and terminal CPU reports.
"""
import argparse
import copy
import fcntl
import importlib.util
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("collect_frozen_resume", ROOT / "scripts/replication_resume_finalization.py")
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
Z, F, B, R = A.Z, A.F, A.B, A.R
ARTIFACT_KEYS = {"predictions", "metadata", "validation_replay"}


def path(value):
    return ROOT / Z.I.relative_path(value)


def validate_history(journal, ledger, collected_job_id):
    expected = [F.run_key(run) for run in Z.NEW_RUNS]
    records, reservations = journal.get("inference_jobs", []), journal.get("reservations", [])
    if journal.get("status") != "failed" or len(records) != 1:
        raise ValueError("Collection requires exactly the first unsuccessful CLI receipt")
    record = records[0]
    if (record.get("job_id") != collected_job_id or record.get("run") != expected[0]
            or record.get("returncode") != 1 or record.get("status") != "running" or not record.get("app_id")):
        raise ValueError("Unexpected collection identity or CLI outcome")
    if (len(reservations) != 6 or [r.get("run_key") for r in reservations] != expected
            or len({r.get("job_id") for r in reservations}) != 6
            or reservations[0].get("job_id") != collected_job_id
            or any(r.get("status") != "reserved" or r.get("purpose") != "inference" for r in reservations)):
        raise ValueError("The active bundle must contain the retry and five untouched reservations")
    expected_running = reservations[0] | {"status": "running", "started_at_utc": record["reservation"].get("started_at_utc")}
    if "started_at_utc" in reservations[0] or record["reservation"] != expected_running:
        raise ValueError("The collected reservation differs from its original dispatch")
    entries = ledger["replication_budget"]["reservations"]
    current = {entry["job_id"]: entry for entry in entries}
    if len(current) != len(entries):
        raise ValueError("Ledger contains duplicate job identities")
    if B.accounting(ledger)["running_workers"] != 1 or current.get(collected_job_id) != record["reservation"]:
        raise ValueError("The sole outstanding worker must be the exact collected reservation")
    B.validate_reservation(record["reservation"], gpu="T4", timeout_seconds=900, run_key=expected[0])
    for reservation in reservations[1:]:
        if current.get(reservation["job_id"]) != reservation:
            raise ValueError("An unused inference reservation changed")
        B.validate_reservation(reservation, gpu="T4", timeout_seconds=900, run_key=reservation["run_key"])
    failures = journal.get("failed_inference_attempts", [])
    if len(failures) != 1:
        raise ValueError("The original failed attempt must remain in history")
    original = failures[0]["record"]
    terminal = current.get(original["job_id"], {})
    if (failures[0].get("terminal_ledger_status") != "failed" or original["job_id"] == collected_job_id
            or terminal.get("status") != "failed" or terminal.get("accounted_usd") != original["reservation"]["reserved_usd"]
            or any(terminal.get(key) != value for key, value in original["reservation"].items() if key != "status")
            or any(original.get(key) != record.get(key) for key in
                   ("run", "selection_sha256", "source_sha256", "checkpoint_sha256", "data_identity"))):
        raise ValueError("The earlier failed inference must retain its identity and full reservation liability")
    return record, reservations[1:]


def validate_stopped_proof(proof, record, now=None):
    now = datetime.now(timezone.utc) if now is None else now
    observed = datetime.fromisoformat(proof["checked_at_utc"])
    if observed.tzinfo is None:
        raise ValueError("Remote observation timestamp must include its timezone")
    if (proof.get("app_id") != record["app_id"] or proof.get("state") != "stopped"
            or proof.get("active_project_apps") != [] or not 0 <= (now - observed).total_seconds() < 900):
        raise ValueError("A fresh stopped-app observation with no active project apps is required")
    if proof.get("remote_files") != dict.fromkeys(ARTIFACT_KEYS, True):
        raise ValueError("All three completed remote artifacts must be present")


def reconcile_collected_ledger(ledger, record):
    current = next(r for r in ledger["replication_budget"]["reservations"] if r["job_id"] == record["job_id"])
    if current != record["reservation"] or current["status"] != "running":
        raise ValueError("Collected reservation changed or has already been reconciled")
    return B.finish(ledger, record["job_id"], status="complete", app_id=record["app_id"])


def collect_record(record, verified, recovery):
    if (set(verified["hashes"]) != ARTIFACT_KEYS or set(verified["artifacts"]) != ARTIFACT_KEYS
            or any(verified["artifacts"][key]["sha256"] != digest for key, digest in verified["hashes"].items())):
        raise ValueError("Collected artifact receipt is partial or has inconsistent hashes")
    result = copy.deepcopy(record)
    result.update(status="complete", cli_status="failed_deserialization", collection_status="verified_existing_outputs",
                  inference_repeated=False, collection_recovery=copy.deepcopy(recovery),
                  accounting_method="Full reserved liability retained; client wall time is not a billing estimate",
                  artifacts=copy.deepcopy(verified["artifacts"]), runtime=copy.deepcopy(verified["runtime"]),
                  validation_replay=copy.deepcopy(verified["validation_replay"]))
    return result


def check_plan(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = F.read_json(plan_path)
    recovery_id = plan.get("recovery_id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", recovery_id):
        raise ValueError("Invalid collection recovery ID")
    area = ROOT / "results/phase7/pbmc-replication/recoveries" / recovery_id
    if plan_path != area / "plan.json" or plan.get("schema_version") != 1 or plan.get("status") != "admitted":
        raise ValueError("Pass the exact admitted version-1 collection plan")
    if any((area / name).exists() for name in ("status.json", "execution-admission.json", "execution-archive")):
        raise ValueError("This collection continuation already started; reconcile it manually")
    files = plan["files"]
    for name, digest in files.items():
        Z.checked(name, digest)
    required = ("finalization_path", "job_plan_path", "ledger_path", "selection_path", "modal_wrapper_path",
                "stopped_proof_path", "pricing_path", "client_manifest_path")
    if (any(plan[key] not in files for key in required) or Z.relative(Path(__file__)) not in files
            or "scripts/replication_resume_finalization.py" not in files):
        raise ValueError("Every state, execution, pricing and client path needs an admitted hash")
    if (plan["finalization_path"] != "results/phase7/pbmc-replication/finalization.json"
            or plan["job_plan_path"] != "results/phase7/pbmc-replication/job_plan.json"
            or plan["ledger_path"] != "results/phase7/modal_usage.json"
            or plan["modal_wrapper_path"] != "scripts/modal_detached.sh"):
        raise ValueError("Collection is restricted to the existing replication finalizer")
    client = Path(plan["client_executable"])
    if (not client.is_absolute() or not client.is_file() or not os.access(client, os.X_OK)
            or F.sha256(client) != plan["client_executable_sha256"]
            or Path(os.environ.get("ML4FG_MODAL_CLI", "")).resolve() != client.resolve()):
        raise ValueError("The wrapper must use the exact admitted isolated Modal executable")
    prices = F.read_json(path(plan["pricing_path"]))
    if (prices.get("verified_date") != datetime.now(timezone.utc).date().isoformat()
            or prices.get("t4_rate") != B.GPU_RATES["T4"]
            or prices.get("cpu_rate") != B.CPU_RATE or prices.get("memory_rate") != B.RAM_RATE):
        raise ValueError("Today's verified T4/CPU/RAM rates must match the bounded reservations")
    journal, ledger = F.read_json(path(plan["finalization_path"])), F.read_json(path(plan["ledger_path"]))
    record, remaining = validate_history(journal, ledger, plan["collected_job_id"])
    previous = journal["recovery"]
    previous_status = str(Path(previous["path"]).parent / "status.json")
    if (record["log_path"] not in files or files.get(previous["path"]) != previous["sha256"]
            or previous_status not in files):
        raise ValueError("Preserve the failed CLI log and prior recovery admission/status")
    cli_log = path(record["log_path"]).read_text(errors="replace")
    if "ModuleNotFoundError: No module named 'torch'" not in cli_log or "DeserializationError" not in cli_log:
        raise ValueError("The preserved CLI log must identify the admitted torch deserialization failure")
    validate_stopped_proof(F.read_json(path(plan["stopped_proof_path"])), record)
    Z.check_drivers(journal)
    job_plan = F.read_json(path(plan["job_plan_path"]))
    _, queue = Z.queue_state(path(plan["job_plan_path"]), job_plan, journal["plan_sha256"])
    if (queue["status"] != "complete" or queue["next_index"] != len(job_plan["jobs"])
            or len(queue["events"]) != len(job_plan["jobs"])):
        raise ValueError("The frozen finite training queue must be complete")
    if journal["selection_path"] != plan["selection_path"] or journal["selection_sha256"] != files[plan["selection_path"]]:
        raise ValueError("The original frozen selection must be reused unchanged")
    selection_path = path(plan["selection_path"])
    selection = F.read_json(selection_path)
    if len(selection["runs"]) != 9 or {F.run_key(r) for r in selection["runs"]} != Z.ALL_KEYS:
        raise ValueError("Exactly the original nine-run selection is required")
    first = Z.I.selected_run(selection, 2, "main_reg", 0)
    if (record["selection_sha256"] != F.sha256(selection_path) or record["checkpoint_sha256"] != first["checkpoint_sha256"]
            or record["data_identity"] != first["data_identity"] or record["source_sha256"] != Z.I.source_hash(ROOT)):
        raise ValueError("Collected attempt differs from the frozen scientific identity")
    for run in Z.NEW_RUNS:
        if any(target.exists() for target in Z.inference_paths(selection_path, run).values()):
            raise ValueError("A canonical output already exists; reconcile it before collection")
    if (selection_path.parent / "inference_receipts").exists():
        raise ValueError("Unexpected existing inference receipts")
    staged = plan["staged_artifacts"]
    if set(staged) != ARTIFACT_KEYS or len({item["path"] for item in staged.values()}) != 3:
        raise ValueError("Exactly three distinct staged artifacts are required")
    if any(files.get(item["path"]) != item["sha256"] for item in staged.values()):
        raise ValueError("Every staged output must have the same admitted file hash")
    verified = Z.validate_outputs({key: path(item["path"]) for key, item in staged.items()},
                                  selection_path, first, record["source_sha256"])
    if verified["hashes"] != {key: item["sha256"] for key, item in staged.items()}:
        raise ValueError("Staged output hashes changed during scientific validation")
    targets = Z.inference_paths(selection_path, first)
    verified["artifacts"] = {key: {"path": Z.relative(targets[key]), "sha256": digest}
                             for key, digest in verified["hashes"].items()}
    reused = journal["reused_predictions"]
    if (reused.get("status") != "complete" or reused.get("inference_performed") is not False
            or reused.get("scoring_performed") is not False
            or set(reused.get("reused_runs", [])) != {f"fold1/{m}/seed0" for m in R.PRIMARY}):
        raise ValueError("Original fold-one predictions must remain reused without inference")
    if (len(journal["volumes"]) != 2 or {v["name"] for v in journal["volumes"]} != {Z.I.VOLUME_NAME, Z.Q.M.VOLUME_NAME}
            or any(v["cleanup_status"] != "retained" or not v.get("ownership_evidence") for v in journal["volumes"])):
        raise ValueError("Original two task-owned volumes must remain retained")
    updated = reconcile_collected_ledger(ledger, record)
    Z.budget_ready(updated)
    return {"plan": plan, "plan_path": plan_path, "plan_sha256": F.sha256(plan_path), "area": area,
            "journal": journal, "ledger": ledger, "updated_ledger": updated, "selection": selection,
            "selection_path": selection_path, "record": record, "remaining": remaining, "verified": verified,
            "targets": targets, "job_plan": job_plan}


def check_execution_identity(ctx, journal):
    plan = ctx["plan"]
    Z.check_drivers(journal)
    for name in (Z.relative(Path(__file__)), "scripts/replication_resume_finalization.py",
                 plan["modal_wrapper_path"], plan["client_manifest_path"]):
        Z.checked(name, plan["files"][name])
    if F.sha256(Path(plan["client_executable"])) != plan["client_executable_sha256"]:
        raise ValueError("The admitted client executable changed")
    Z.queue_state(path(plan["job_plan_path"]), ctx["job_plan"], journal["plan_sha256"])
    Z.checked(plan["selection_path"], journal["selection_sha256"])


def execute(plan_path):
    with (ROOT / "data/recovery_reports/replication-finalization-recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx = check_plan(plan_path)
        area, plan = ctx["area"], ctx["plan"]
        archives = A.archive_originals(ctx)
        admission = {"schema_version": 1, "plan_path": Z.relative(ctx["plan_path"]), "plan_sha256": ctx["plan_sha256"],
                     "continuation_source_sha256": F.sha256(Path(__file__)), "archives": archives,
                     "prior_recovery": ctx["journal"]["recovery"], "collection_only_job_id": ctx["record"]["job_id"],
                     "inference_repeated": False, "new_reservations": 0, "remaining_original_jobs": 5,
                     "collected_reservation_retained_usd": ctx["record"]["reservation"]["reserved_usd"],
                     "verified": ctx["verified"], "accounting": B.accounting(ctx["updated_ledger"])}
        F.write_once(area / "execution-admission.json", admission)
        recovery = {"path": Z.relative(area / "execution-admission.json"), "sha256": F.sha256(area / "execution-admission.json")}
        journal, journal_path = copy.deepcopy(ctx["journal"]), path(plan["finalization_path"])
        journal["recovery"] = recovery
        for key in ("error", "error_type", "failed_at_utc"):
            journal.pop(key, None)
        try:
            R.atomic_json(area / "status.json", {"status": "collecting", "started_at_utc": datetime.now(timezone.utc).isoformat()})
            check_execution_identity(ctx, journal)
            for key, target in ctx["targets"].items():
                item = plan["staged_artifacts"][key]
                Z.I.copy_verified(Z.checked(item["path"], item["sha256"]), target, item["sha256"])
            collected = collect_record(ctx["record"], ctx["verified"], recovery)
            F.write_once(ctx["selection_path"].parent / "inference_receipts" / f"{collected['job_id']}.json", collected)
            if F.read_json(path(plan["ledger_path"])) != ctx["ledger"]:
                raise ValueError("Ledger changed during collection")
            R.atomic_json(path(plan["ledger_path"]), ctx["updated_ledger"])
            journal["failed_inference_attempts"].append({"record": copy.deepcopy(ctx["record"]),
                "failure_scope": "client_result_deserialization", "terminal_ledger_status": "complete",
                "collection_recovery": recovery, "original_finalization": archives[plan["finalization_path"]]})
            journal.update(status="inference", inference_jobs=[collected])
            R.atomic_json(journal_path, journal)
            R.atomic_json(area / "status.json", {"status": "inference", "collected_job_id": collected["job_id"],
                                                "remaining_original_jobs": len(ctx["remaining"])})
            for run_spec, reservation in zip(Z.NEW_RUNS[1:], ctx["remaining"]):
                check_execution_identity(ctx, journal)
                run = Z.I.selected_run(ctx["selection"], run_spec["fold"], run_spec["model"], run_spec["seed"])
                Z.infer_one(ctx["selection_path"], run, reservation, journal, journal_path,
                            modal_command=str(path(plan["modal_wrapper_path"])))
            check_execution_identity(ctx, journal)
            result = A.finish_outputs(ctx, journal, journal_path, str(path(plan["modal_wrapper_path"])))
            R.atomic_json(area / "status.json", {"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                                                "finalization_index": result["finalization_index"]})
            return result
        except BaseException as error:
            journal.update(status="failed", error_type=type(error).__name__, error=str(error),
                           failed_at_utc=datetime.now(timezone.utc).isoformat())
            R.atomic_json(journal_path, journal)
            R.atomic_json(area / "status.json", {"status": "failed_requires_reconciliation", "error_type": type(error).__name__,
                                                 "error": str(error)})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-plan", required=True)
    parser.add_argument("--check", action="store_true", help="Read-only provenance, output validation and accounting checks")
    args = parser.parse_args(argv)
    try:
        if args.check:
            ctx = check_plan(args.recovery_plan)
            result = {"status": "ready", "plan_sha256": ctx["plan_sha256"], "collected_job_id": ctx["record"]["job_id"],
                      "inference_repeated": False, "new_reservations": 0, "remaining_original_jobs": len(ctx["remaining"]),
                      "artifact_hashes": ctx["verified"]["hashes"], "accounting": B.accounting(ctx["updated_ledger"])}
        else:
            result = execute(args.recovery_plan)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Collection continuation stopped: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
