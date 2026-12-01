"""One explicitly admitted continuation after the first inference client's failure.

The original finalizer and scientific sources remain unchanged. --check performs
read-only validation; execution requires a hash-bound recovery plan and no active
remote work. A failure stops the continuation and retains its budget liability.
"""
import argparse
import copy
import fcntl
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("resume_frozen_finalizer", ROOT / "scripts/replication_finalize.py")
Z = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Z)
F, B, R = Z.F, Z.B, Z.R


def path(value):
    return ROOT / Z.I.relative_path(value)


def validate_history(journal, ledger, failed_job_id, retry_job_id):
    expected = [F.run_key(run) for run in Z.NEW_RUNS]
    records, reservations = journal.get("inference_jobs", []), journal.get("reservations", [])
    if journal.get("status") != "failed" or len(records) != 1:
        raise ValueError("Recovery requires exactly the first failed inference attempt")
    failed = records[0]
    if (failed.get("job_id") != failed_job_id or failed.get("run") != expected[0]
            or failed.get("returncode") != 1 or failed.get("status") != "running"
            or not failed.get("app_id")):
        raise ValueError("Unexpected failed inference identity or CLI outcome")
    if (len(reservations) != 6 or [r.get("run_key") for r in reservations] != expected
            or len({r.get("job_id") for r in reservations}) != 6
            or reservations[0].get("job_id") != failed_job_id
            or any(r.get("status") != "reserved" or r.get("purpose") != "inference" for r in reservations)):
        raise ValueError("Recovery requires the exact six original reserved inference runs")
    B.validate_reservation(reservations[0], gpu="T4", timeout_seconds=900, run_key=expected[0])
    expected_running = reservations[0] | {"status": "running", "started_at_utc": failed["reservation"].get("started_at_utc")}
    if "started_at_utc" in reservations[0] or failed["reservation"] != expected_running:
        raise ValueError("Original first reservation differs from its dispatched state")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", retry_job_id) or retry_job_id == failed_job_id:
        raise ValueError("A distinct valid recovery job ID is required")
    current = {r["job_id"]: r for r in ledger["replication_budget"]["reservations"]}
    if retry_job_id in current:
        raise ValueError("Recovery job ID already exists; no automatic retry")
    if B.accounting(ledger)["running_workers"] != 1 or current.get(failed_job_id) != failed["reservation"]:
        raise ValueError("The sole outstanding worker must be the exact failed reservation")
    B.validate_reservation(failed["reservation"], gpu="T4", timeout_seconds=900, run_key=expected[0])
    for reservation in reservations[1:]:
        if current.get(reservation["job_id"]) != reservation or reservation.get("purpose") != "inference":
            raise ValueError("An unstarted original inference reservation changed")
        B.validate_reservation(reservation, gpu="T4", timeout_seconds=900, run_key=reservation["run_key"])
    return failed, reservations[1:]


def validate_stopped_proof(proof, failed_record, now=None):
    now = datetime.now(timezone.utc) if now is None else now
    observed = datetime.fromisoformat(proof["checked_at_utc"])
    if observed.tzinfo is None:
        raise ValueError("Remote observation timestamp must include its timezone")
    age = (now - observed).total_seconds()
    if (proof.get("app_id") != failed_record["app_id"] or proof.get("state") != "stopped"
            or proof.get("active_project_apps") != [] or not 0 <= age < 900):
        raise ValueError("A fresh stopped-app observation with no active project apps is required")
    if proof.get("remote_files") != dict.fromkeys(("predictions", "metadata", "validation_replay"), False):
        raise ValueError("Every remote output must be absent after preserving the partial artifact")


def admit_retry(ledger, failed_record, retry_job_id, *, price_verified_date=None):
    updated = B.finish(ledger, failed_record["job_id"], status="failed", app_id=failed_record["app_id"])
    if price_verified_date is not None:
        updated["replication_budget"]["price_verified_date"] = price_verified_date
    return B.reserve(updated, retry_job_id, purpose="inference", run_key=failed_record["run"],
                     gpu="T4", timeout_seconds=900)


def check_plan(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = F.read_json(plan_path)
    recovery_id = plan.get("recovery_id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", recovery_id):
        raise ValueError("Invalid recovery ID")
    area = ROOT / "results/phase7/pbmc-replication/recoveries" / recovery_id
    if plan_path != area / "plan.json" or plan.get("schema_version") != 1 or plan.get("status") != "admitted":
        raise ValueError("Pass the exact admitted version-1 recovery plan")
    if any((area / name).exists() for name in ("status.json", "execution-admission.json", "execution-archive")):
        raise ValueError("This continuation already started; manual reconciliation is required")
    files = plan["files"]
    for name, digest in files.items():
        Z.checked(name, digest)
    fields = ("finalization_path", "job_plan_path", "ledger_path", "selection_path",
              "modal_wrapper_path", "stopped_proof_path", "pricing_path", "client_manifest_path")
    if any(plan[field] not in files for field in fields) or Z.relative(Path(__file__)) not in files:
        raise ValueError("All state and execution paths must have admitted hashes")
    client = Path(plan["client_executable"])
    if (not client.is_absolute() or not client.is_file() or not os.access(client, os.X_OK)
            or F.sha256(client) != plan["client_executable_sha256"]
            or Path(os.environ.get("ML4FG_MODAL_CLI", "")).resolve() != client.resolve()):
        raise ValueError("The wrapper must use the exact admitted isolated Modal executable")
    prices = F.read_json(path(plan["pricing_path"]))
    if (prices.get("verified_date") != datetime.now(timezone.utc).date().isoformat()
            or prices.get("t4_rate") != B.GPU_RATES["T4"]
            or prices.get("cpu_rate") != B.CPU_RATE or prices.get("memory_rate") != B.RAM_RATE):
        raise ValueError("Today's verified T4/CPU/RAM prices must match the bounded reservation")
    if (plan["finalization_path"] != "results/phase7/pbmc-replication/finalization.json"
            or plan["job_plan_path"] != "results/phase7/pbmc-replication/job_plan.json"
            or plan["ledger_path"] != "results/phase7/modal_usage.json"
            or plan["modal_wrapper_path"] != "scripts/modal_detached.sh"):
        raise ValueError("Recovery is restricted to the existing replication finalizer and detached wrapper")
    journal, ledger = F.read_json(path(plan["finalization_path"])), F.read_json(path(plan["ledger_path"]))
    failed, remaining = validate_history(journal, ledger, plan["failed_job_id"], plan["retry_job_id"])
    if failed["log_path"] not in files:
        raise ValueError("The original failed CLI log must be preserved")
    validate_stopped_proof(F.read_json(path(plan["stopped_proof_path"])), failed)
    Z.check_drivers(journal)
    job_plan = F.read_json(path(plan["job_plan_path"]))
    queue_path, queue = Z.queue_state(path(plan["job_plan_path"]), job_plan, journal["plan_sha256"])
    if (queue["status"] != "complete" or queue["next_index"] != len(job_plan["jobs"])
            or len(queue["events"]) != len(job_plan["jobs"])):
        raise ValueError("The frozen finite training queue must already be complete")
    if journal["selection_path"] != plan["selection_path"] or journal["selection_sha256"] != files[plan["selection_path"]]:
        raise ValueError("The original frozen selection must be reused unchanged")
    selection_path = path(plan["selection_path"])
    selection = F.read_json(selection_path)
    if len(selection["runs"]) != 9 or {F.run_key(r) for r in selection["runs"]} != Z.ALL_KEYS:
        raise ValueError("Exactly the existing nine-run selection is required")
    first = Z.I.selected_run(selection, 2, "main_reg", 0)
    if (failed["selection_sha256"] != F.sha256(selection_path)
            or failed["checkpoint_sha256"] != first["checkpoint_sha256"]
            or failed["data_identity"] != first["data_identity"]
            or failed["source_sha256"] != Z.I.source_hash(ROOT)):
        raise ValueError("Failed attempt differs from the frozen scientific identity")
    for run in Z.NEW_RUNS:
        if any(p.exists() for p in Z.inference_paths(selection_path, run).values()):
            raise ValueError("A new-run local artifact exists; reconcile it before another inference")
    if (selection_path.parent / "inference_receipts").exists():
        raise ValueError("Unexpected existing inference receipts")
    reused = journal["reused_predictions"]
    if (reused.get("status") != "complete" or reused.get("inference_performed") is not False
            or reused.get("scoring_performed") is not False
            or set(reused.get("reused_runs", [])) != {f"fold1/{m}/seed0" for m in Z.R.PRIMARY}):
        raise ValueError("Original fold-one predictions must already be reused without inference")
    partial = plan["preserved_partial_artifact"]
    expected_remote = Z.relative(Z.inference_paths(selection_path, first)["validation_replay"])
    if (partial["remote_path"].lstrip("/") != expected_remote
            or partial["archive_path"] not in files or files[partial["archive_path"]] != partial["sha256"]):
        raise ValueError("Preserved partial artifact identity or hash differs")
    audit = F.read_json(path(partial["archive_path"]))
    expected_provenance = Z.U.provenance(selection, selection_path, first)
    if (audit.get("status") != "pass" or audit.get("provenance") != expected_provenance
            or audit.get("source_sha256") != failed["source_sha256"]):
        raise ValueError("Partial validation replay belongs to another run or failed validation")
    if {v["name"] for v in journal["volumes"]} != {Z.I.VOLUME_NAME, Z.Q.M.VOLUME_NAME}:
        raise ValueError("Only the original two task-owned volumes may be reused")
    if len(journal["volumes"]) != 2 or any(v["cleanup_status"] != "retained" for v in journal["volumes"]):
        raise ValueError("Original volume ownership/cleanup state changed")
    updated, retry = admit_retry(ledger, failed, plan["retry_job_id"], price_verified_date=prices["verified_date"])
    return {"plan": plan, "plan_path": plan_path, "plan_sha256": F.sha256(plan_path), "area": area,
            "journal": journal, "ledger": ledger, "updated_ledger": updated, "selection": selection,
            "selection_path": selection_path, "failed_record": failed, "remaining": remaining,
            "reserved_retry": retry, "job_plan": job_plan, "queue_path": queue_path}


def archive_originals(ctx):
    archive = ctx["area"] / "execution-archive"
    archive.mkdir()
    files = ctx["plan"]["files"] | {Z.relative(ctx["plan_path"]): ctx["plan_sha256"]}
    for name, digest in files.items():
        Z.I.copy_verified(Z.checked(name, digest), archive / name, digest)
    return {name: {"path": Z.relative(archive / name), "sha256": digest} for name, digest in files.items()}


def finish_outputs(ctx, journal, journal_path, modal_command):
    """The frozen finalizer's terminal scoring, replay, verification and cleanup steps."""
    plan, selection_path = ctx["job_plan"], ctx["selection_path"]
    old_path = Z.checked(Z.OLD_SELECTION, ctx["selection"]["protocol"]["previous_snapshot_sha256"])
    reference = path(journal["evaluation_reference"])
    journal["status"] = "cpu_scoring"
    R.atomic_json(journal_path, journal)
    Z.check_drivers(journal)
    evaluations = {str(number): Z.relative(F.evaluate_selection(selection_path, number, from_predictions=True, device="cpu"))
                   for number in (2, 3)}
    report, timings = Z.C.compare(path(plan["protocol_path"]), selection_path, progress=lambda message: print(message, flush=True))
    comparisons = Z.C.write_comparisons(report, selection_path)
    before = {Z.relative(p): F.sha256(p) for p in (comparisons, comparisons.with_suffix(".tsv"))}
    journal["status"] = "cpu_verification"
    R.atomic_json(journal_path, journal)
    replay, replay_timings = Z.C.compare(path(plan["protocol_path"]), selection_path,
                                        progress=lambda message: print("Reproduce: " + message, flush=True))
    Z.C.write_comparisons(replay, selection_path)
    after = {name: F.sha256(path(name)) for name in before}
    if before != after:
        raise ValueError("Saved-prediction comparison regeneration changed JSON/TSV bytes")
    reproduction = {"status": "pass", "method": "Second complete 10000-replicate CPU comparison from saved predictions",
                    "hashes_before": before, "hashes_after": after, "inference_performed": False, "timings": replay_timings}
    with (ROOT / "data/recovery_reports/replication-finalize-summary.log").open("x") as log:
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts/replication_summary.py"), "--selection", str(selection_path)],
                       cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    artifacts = {"fold1_evaluation_reference": reference, "comparisons": comparisons,
                 "summary": selection_path.parent / "SUMMARY.md", "budget": selection_path.parent / "cost_at_completion.json",
                 "summary_provenance": selection_path.parent / "summary_provenance.json"}
    artifacts.update({f"fold{fold}_evaluation": path(name) for fold, name in evaluations.items()})
    artifact_hashes = {key: {"path": Z.relative(p), "sha256": F.sha256(p)} for key, p in artifacts.items()}
    Z.check_drivers(journal)
    Z.verify_local_completion(selection_path, old_path, journal)
    journal["status"] = "cleanup"
    R.atomic_json(journal_path, journal)
    with (ROOT / "data/recovery_reports/replication-finalize-cleanup.log").open("x") as log:
        Z.cleanup_volumes(journal, journal_path, modal_command=modal_command, log=log)
    index = {"schema_version": 1, "selection_sha256": F.sha256(selection_path), "plan_sha256": journal["plan_sha256"],
             "inference_jobs": journal["inference_jobs"], "comparison_timings": timings,
             "saved_predictions_reproduction": reproduction, "artifacts": artifact_hashes, "volumes": journal["volumes"],
             "recovery": journal["recovery"], "failed_inference_attempts": journal["failed_inference_attempts"]}
    F.write_once(selection_path.parent / "finalization-index.json", index)
    journal.update(status="complete", finalization_index=Z.relative(selection_path.parent / "finalization-index.json"),
                   finished_at_utc=datetime.now(timezone.utc).isoformat())
    R.atomic_json(journal_path, journal)
    return journal


def execute(plan_path):
    with (ROOT / "data/recovery_reports/replication-finalization-recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx = check_plan(plan_path)
        area, plan = ctx["area"], ctx["plan"]
        archives = archive_originals(ctx)
        admission = {"schema_version": 1, "plan_path": Z.relative(ctx["plan_path"]), "plan_sha256": ctx["plan_sha256"],
                     "continuation_source_sha256": F.sha256(Path(__file__)), "archives": archives,
                     "failed_reservation_retained_usd": ctx["failed_record"]["reservation"]["reserved_usd"],
                     "retry_reservation": ctx["reserved_retry"], "accounting": B.accounting(ctx["updated_ledger"])}
        F.write_once(area / "execution-admission.json", admission)
        journal, journal_path = copy.deepcopy(ctx["journal"]), path(plan["finalization_path"])
        journal["failed_inference_attempts"] = [{"record": ctx["failed_record"], "terminal_ledger_status": "failed",
                                                 "original_finalization": archives[plan["finalization_path"]]}]
        journal["inference_jobs"] = []
        journal["reservations"] = [ctx["reserved_retry"], *ctx["remaining"]]
        journal["recovery"] = {"path": Z.relative(area / "execution-admission.json"),
                               "sha256": F.sha256(area / "execution-admission.json")}
        for key in ("error", "error_type", "failed_at_utc"):
            journal.pop(key, None)
        try:
            R.atomic_json(area / "status.json", {"status": "admitted", "started_at_utc": datetime.now(timezone.utc).isoformat()})
            R.atomic_json(path(plan["ledger_path"]), ctx["updated_ledger"])
            journal["status"] = "inference"
            R.atomic_json(journal_path, journal)
            reservations = journal["reservations"]
            for run_spec, reservation in zip(Z.NEW_RUNS, reservations):
                Z.check_drivers(journal)
                Z.checked(Z.relative(Path(__file__)), plan["files"][Z.relative(Path(__file__))])
                Z.checked(plan["modal_wrapper_path"], plan["files"][plan["modal_wrapper_path"]])
                if F.sha256(Path(plan["client_executable"])) != plan["client_executable_sha256"]:
                    raise ValueError("The admitted client executable changed")
                Z.queue_state(path(plan["job_plan_path"]), ctx["job_plan"], journal["plan_sha256"])
                Z.checked(plan["selection_path"], journal["selection_sha256"])
                run = Z.I.selected_run(ctx["selection"], run_spec["fold"], run_spec["model"], run_spec["seed"])
                Z.infer_one(ctx["selection_path"], run, reservation, journal, journal_path,
                            modal_command=str(path(plan["modal_wrapper_path"])))
            Z.checked(Z.relative(Path(__file__)), plan["files"][Z.relative(Path(__file__))])
            result = finish_outputs(ctx, journal, journal_path, str(path(plan["modal_wrapper_path"])))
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
    parser.add_argument("--check", action="store_true", help="Read-only identity checks and pure reservation admission")
    args = parser.parse_args(argv)
    try:
        if args.check:
            ctx = check_plan(args.recovery_plan)
            result = {"status": "ready", "plan_sha256": ctx["plan_sha256"], "retry_job_id": ctx["reserved_retry"]["job_id"],
                      "retry_reserved_usd": ctx["reserved_retry"]["reserved_usd"], "remaining_original_jobs": len(ctx["remaining"]),
                      "accounting": B.accounting(ctx["updated_ledger"])}
        else:
            result = execute(args.recovery_plan)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Finalization continuation stopped: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
