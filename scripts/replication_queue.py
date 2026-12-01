"""Execute one finite, frozen list of already reserved replication jobs.

No job selection, reservation creation, retries, or background scheduling occurs.
An interrupted/failed job requires explicit reconciliation outside this queue.
"""
import argparse
import fcntl
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from ml4fg import final_budget as B, final_eval as F, final_runs as R

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("queue_dispatch", ROOT / "scripts/replication_dispatch.py")
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)
M = D.M


def local_path(relative):
    path = (ROOT / M.relative_path(relative)).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Queue path resolves outside the project")
    return path


def checked_file(relative, digest):
    path = local_path(relative)
    if M.file_hash(path) != digest:
        raise ValueError(f"Frozen file changed: {relative}")
    return path


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_plan(plan, manifest_hash):
    if plan.get("schema_version") != 1 or not plan.get("jobs"):
        raise ValueError("A nonempty version-1 fixed job plan is required")
    protocol = F.read_json(checked_file(plan["protocol_path"], plan["protocol_sha256"]))
    R.check_protocol(protocol)
    if protocol["experiment_id"] != plan["experiment_id"]:
        raise ValueError("Queue experiment differs from frozen protocol")
    if M.source_hash(ROOT) != plan["source_sha256"]:
        raise ValueError("Source differs from frozen queue plan")
    expected_manifest = f"results/phase7/{protocol['experiment_id']}/run_manifest.json"
    if plan["manifest_path"] != expected_manifest:
        raise ValueError("Queue must use the experiment's canonical production manifest")
    manifest = F.read_json(checked_file(plan["manifest_path"], manifest_hash))
    if manifest["protocol_sha256"] != F.digest(protocol):
        raise ValueError("Manifest differs from frozen protocol")
    entries = {F.run_key(run): run for run in manifest["runs"]}
    if len(entries) != len(manifest["runs"]):
        raise ValueError("Duplicate manifest run")
    ids, previous = set(), {}
    caps = plan["run_caps_hours"]
    protocol_caps = protocol.get("run_caps_hours", protocol["training"].get("run_caps_hours"))
    for spec in plan["jobs"]:
        key, job_id, hours = F.run_key(spec), spec["job_id"], spec["max_hours"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or job_id in ids:
            raise ValueError("Invalid or duplicate fixed job ID")
        if (key not in entries or not entries[key]["required"] or entries[key]["status"] == "reused"
                or spec["model"] not in M.MODELS or spec["fold"] not in (1, 2, 3) or spec["seed"] not in (0, 1, 2)):
            raise ValueError("Queue job is not a selected trainable run")
        if (spec["gpu"] not in ("T4", "L4") or type(spec["timeout_seconds"]) is not int
                or not 1 <= spec["timeout_seconds"] <= M.TRAIN_TIMEOUT):
            raise ValueError("Invalid bounded GPU job")
        if (not number(hours) or not number(caps.get(key)) or hours > caps[key]
                or hours <= previous.get(key, 0)):
            raise ValueError("Cumulative caps must strictly increase within each declared run cap")
        if protocol_caps is not None and (key not in protocol_caps or caps[key] > protocol_caps[key]):
            raise ValueError("Queue exceeds frozen protocol run cap")
        previous[key] = hours
        ids.add(job_id)
    if set(caps) != set(previous) or any(previous[key] != caps[key] for key in previous):
        raise ValueError("Each run's last job must equal its declared cumulative cap")
    return protocol, manifest, entries


def verify_reservations(plan, ledger, journal):
    accounting = B.accounting(ledger)
    budget = ledger["replication_budget"]
    if (accounting["running_workers"] or accounting["accounted_usd"] + accounting["future_inference_reserve_usd"] > 27 + 1e-9
            or any(accounting["by_purpose_usd"][purpose] > cap + 1e-9 for purpose, cap in budget["purpose_caps_usd"].items())):
        raise ValueError("Queue requires no active worker and an admitted cumulative budget")
    reservations = {r["job_id"]: r for r in budget["reservations"]}
    for index, spec in enumerate(plan["jobs"]):
        reservation = reservations.get(spec["job_id"])
        if reservation is None:
            raise ValueError("Every fixed job must already have a budget reservation")
        if index < journal["next_index"]:
            if reservation["status"] != journal["events"][index]["status"]:
                raise ValueError("Prior queue event differs from the current budget ledger")
            continue
        B.validate_reservation(reservation, gpu=spec["gpu"], timeout_seconds=spec["timeout_seconds"], run_key=F.run_key(spec))
        if reservation["status"] != "reserved" or reservation["purpose"] != "training":
            raise ValueError("Every unstarted job must remain reserved for training")
        if "reservations" in journal and reservation != journal["reservations"][spec["job_id"]]:
            raise ValueError("A predeclared reservation changed")
    return reservations


def prior_state(protocol, entry):
    """Verify report provenance and latest two acknowledged checkpoints before resume."""
    paths = R.run_paths(protocol, entry)
    directory, report_relative = Path(paths["checkpoint_dir"]), paths["report_path"]
    if entry["status"] == "planned":
        if local_path(report_relative).exists() or (local_path(directory).exists() and any(local_path(directory).iterdir())):
            raise ValueError("Unrecorded production artifacts require explicit reconciliation")
        return {}, None
    report = F.read_json(checked_file(report_relative, entry["report_sha256"]))
    previous_id = entry["completed_jobs"][-1]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", previous_id):
        raise ValueError("Invalid previous job ID")
    record = F.read_json(local_path(f"data/recovery_reports/{previous_id}.dispatch.json"))
    if record["status"] != "complete":
        raise ValueError("Prior dispatch has not been reconciled")
    previous_job = F.read_json(checked_file(record["job_path"], record["job_sha256"]))
    outcome = F.read_json(checked_file(record["outcome_path"], record["outcome_sha256"]))
    if (outcome["status"] != "complete" or outcome["job_sha256"] != record["job_sha256"]
            or previous_job["protocol_sha256"] != M.file_hash(local_path(previous_job["protocol_path"]))
            or F.read_json(local_path(previous_job["protocol_path"])) != protocol
            or previous_job["source_sha256"] != M.source_hash(ROOT)):
        raise ValueError("Prior immutable outcome has different scientific provenance")
    expected_report = report | {"report_path": report_relative, "report_sha256": entry["report_sha256"]}
    if outcome["reports"] != [expected_report]:
        raise ValueError("Current report differs from its immutable job outcome")
    data = protocol["data"][str(entry["fold"])]
    identity = {"schema_version": 1, "experiment_id": protocol["experiment_id"], "dataset": "pbmc",
                **{key: entry[key] for key in ("fold", "model", "seed")}, "protocol_sha256": F.digest(protocol),
                "data_identity": data["identity"], "data_files": data["files"],
                "source_sha256": protocol["training"]["source_sha256"], "architecture": R.architecture(entry["model"]), "mode": "production"}
    if report["identity"] != identity or report["identity_sha256"] != F.digest(identity):
        raise ValueError("Prior report identity differs from this run")
    for field in ("status", "stopped_by", "training_loop_hours", "checkpoint_path", "checkpoint_sha256"):
        if report[field] != entry[field]:
            raise ValueError("Manifest and prior report disagree")
    receipts = D.checkpoint_receipts(previous_job, outcome, {directory})[directory]
    inputs = {}
    for receipt in receipts:
        cp = checked_file(receipt["checkpoint_path"], receipt["checkpoint_sha256"])
        sidecar = checked_file(receipt["identity_path"], receipt["identity_sha256"])
        M.verify_checkpoint(cp, receipt["checkpoint_sha256"], sidecar, receipt["identity_sha256"])
        if F.read_json(sidecar) != identity:
            raise ValueError("Resume checkpoint belongs to another run")
        inputs.update({receipt["checkpoint_path"]: receipt["checkpoint_sha256"], receipt["identity_path"]: receipt["identity_sha256"]})
    if receipts[-1]["checkpoint_path"] != report["checkpoint_path"]:
        raise ValueError("Report does not identify the latest resumable checkpoint")
    state = F.torch.load(local_path(report["checkpoint_path"]), weights_only=False, map_location="cpu")
    loop = state["loop"] if entry["model"] == "xchrom_tf" else state
    if not number(report["training_loop_hours"]) or loop["hours"] != report["training_loop_hours"]:
        raise ValueError("Report hours differ from resumable checkpoint")
    stop = report["stopped_by"]
    if stop == "patience" and loop["stale" if entry["model"] == "xchrom_tf" else "bad"] < protocol["training"]["patience"]:
        raise ValueError("Checkpoint has not met reported patience")
    if stop == "backstop":
        maximum = protocol["training"]["max_passes"]
        progress = loop["epoch"] if entry["model"] == "xchrom_tf" else loop["step"]
        if entry["model"] != "xchrom_tf":
            maximum = maximum * data["identity"]["n_train_units"] * data["identity"]["n_train_regions"] // R.T.PER_BATCH
        if progress < maximum:
            raise ValueError("Checkpoint has not reached reported backstop")
    if stop not in {"patience", "backstop", "budget"}:
        raise ValueError("Prior run stopped unexpectedly; manual review is required")
    return inputs, report


def execute(plan_path, *, modal_command="modal"):
    plan_path = Path(plan_path).resolve()
    if not plan_path.is_relative_to(ROOT):
        raise ValueError("The fixed plan must be inside the project")
    plan, plan_hash = F.read_json(plan_path), M.file_hash(plan_path)
    recovery = ROOT / "data/recovery_reports"
    recovery.mkdir(parents=True, exist_ok=True)
    with (recovery / "replication_queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute_locked(plan_path, plan, plan_hash, modal_command)


def execute_locked(plan_path, plan, plan_hash, modal_command):
    journal_path = ROOT / "data/recovery_reports" / f"replication-{plan_hash[:20]}.queue.json"
    journal = F.read_json(journal_path) if journal_path.exists() else {
        "schema_version": 1, "plan_sha256": plan_hash, "plan_path": str(plan_path.relative_to(ROOT)),
        "manifest_sha256": plan["manifest_sha256"], "next_index": 0, "events": [], "status": "ready"}
    if journal["plan_sha256"] != plan_hash or journal["status"] not in {"ready", "complete"}:
        raise ValueError("Queue was interrupted or failed; explicit reconciliation is required, no automatic retry")
    if journal["next_index"] != len(journal["events"]) or not 0 <= journal["next_index"] <= len(plan["jobs"]):
        raise ValueError("Invalid queue progress journal")
    ledger_path = ROOT / "results/phase7/modal_usage.json"
    protocol, manifest, entries = validate_plan(plan, journal["manifest_sha256"])
    reservations = verify_reservations(plan, F.read_json(ledger_path), journal)
    journal.setdefault("reservations", {spec["job_id"]: reservations[spec["job_id"]] for spec in plan["jobs"]})
    R.atomic_json(journal_path, journal)
    for index in range(journal["next_index"], len(plan["jobs"])):
        spec = plan["jobs"][index]
        started = time.monotonic()
        try:
            checked_file(str(plan_path.relative_to(ROOT)), plan_hash)
            protocol, manifest, entries = validate_plan(plan, journal["manifest_sha256"])
            ledger = F.read_json(ledger_path)
            verify_reservations(plan, ledger, journal)
            entry = entries[F.run_key(spec)]
            resume_inputs, prior = prior_state(protocol, entry)
            reason = None
            if prior is not None:
                if prior["stopped_by"] in {"patience", "backstop"}:
                    reason = prior["stopped_by"]
                elif prior["training_loop_hours"] >= spec["max_hours"]:
                    reason = "cumulative_cap_already_reached"
            journal.update(status="started", active_job_id=spec["job_id"])
            R.atomic_json(journal_path, journal)
            if reason:
                R.atomic_json(ledger_path, B.finish(ledger, spec["job_id"], status="cancelled"))
                event = {"job_id": spec["job_id"], "status": "cancelled", "reason": reason,
                         "report_path": entry["report_path"], "report_sha256": entry["report_sha256"]}
            else:
                files = protocol["data"][str(spec["fold"])]["files"]
                inputs = {path: digest for path, digest in files.items() if path != "data/processed/pbmc/atac.h5ad"}
                inputs.update(resume_inputs)
                inputs[plan["protocol_path"]] = plan["protocol_sha256"]
                for relative, digest in inputs.items():
                    checked_file(relative, digest)
                ledger, reservation = B.dispatch(ledger, spec["job_id"])
                job = {"schema_version": 1, "job_id": spec["job_id"], "mode": "train", "gpu": spec["gpu"],
                       "timeout_seconds": spec["timeout_seconds"], "source_sha256": plan["source_sha256"],
                       "protocol_path": plan["protocol_path"], "protocol_sha256": plan["protocol_sha256"],
                       "inputs": inputs, "reservation": reservation,
                       "runs": [{key: spec[key] for key in ("fold", "model", "seed")} |
                                {"resources": {"max_hours": spec["max_hours"]}, "resume": prior is not None}]}
                M.validate_dispatch(job, ledger)
                job_path = plan_path.parent / "jobs" / f"{spec['job_id']}.json"
                F.write_once(job_path, job)
                R.atomic_json(ledger_path, ledger)
                log = ROOT / "data/recovery_reports" / f"{spec['job_id']}.queue.log"
                with log.open("x") as stream:
                    for relative in [plan["protocol_path"], *resume_inputs, str(job_path.relative_to(ROOT))]:
                        subprocess.run([modal_command, "volume", "put", M.VOLUME_NAME, str(local_path(relative)),
                                        "/" + relative, "--force"], cwd=ROOT, check=True, timeout=300,
                                       stdout=stream, stderr=subprocess.STDOUT)
                    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/replication_dispatch.py"), "--job", str(job_path),
                                    "--modal", modal_command], cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=spec["timeout_seconds"] + M.STARTUP_TIMEOUT + 3600)
                record_path = ROOT / "data/recovery_reports" / f"{spec['job_id']}.dispatch.json"
                record = F.read_json(record_path)
                closed = next(r for r in F.read_json(ledger_path)["replication_budget"]["reservations"] if r["job_id"] == spec["job_id"])
                if record["status"] != "complete" or record["job_sha256"] != M.file_hash(job_path) or closed["status"] != "complete":
                    raise ValueError("Dispatcher did not reconcile this exact job")
                event = {"job_id": spec["job_id"], "status": "complete", "job_path": str(job_path.relative_to(ROOT)),
                         "job_sha256": M.file_hash(job_path), "dispatch_record_sha256": M.file_hash(record_path)}
            event["queue_wall_seconds"] = time.monotonic() - started
            journal["events"].append(event)
            journal.update(next_index=index + 1, status="ready", active_job_id=None,
                           manifest_sha256=M.file_hash(local_path(plan["manifest_path"])))
            R.atomic_json(journal_path, journal)
        except BaseException as error:
            journal.update(status="failed", active_job_id=spec["job_id"], error_type=type(error).__name__,
                           error=str(error), failed_wall_seconds=time.monotonic() - started)
            R.atomic_json(journal_path, journal)
            raise
    journal["status"] = "complete"
    R.atomic_json(journal_path, journal)
    return journal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--modal", default="modal")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(execute(args.plan, modal_command=args.modal), indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Replication queue stopped: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
