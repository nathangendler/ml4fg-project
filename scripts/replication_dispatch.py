"""Run one already prepared/reserved Modal job and verify its downloaded artifacts.

No preparation, job selection, reservation creation or retry occurs here. Failed
or ambiguous work retains its running reservation for explicit reconciliation.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from ml4fg import final_budget as B, final_eval as F, final_runs as R

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("replication_modal_adapter", ROOT / "scripts/modal_final.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def local_path(relative):
    path = (ROOT / M.relative_path(relative)).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Artifact path resolves outside the project")
    return path


def dispatch_record(job):
    return ROOT / "data/recovery_reports" / f"{job['job_id']}.dispatch.json"


def download(relative, staging, modal_command):
    path = staging / M.relative_path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([modal_command, "volume", "get", M.VOLUME_NAME, "/" + str(relative), str(path), "--force"],
                   cwd=ROOT, check=True, timeout=300, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if not path.is_file():
        raise ValueError(f"Modal download did not produce {relative}")
    return path


def expected_paths(protocol, job, run):
    if job["mode"] == "pilot":
        directory = Path("data/processed/phase7/pilots") / job["job_id"] / run["model"]
        return directory / "checkpoints", directory / "report.json"
    paths = R.run_paths(protocol, run)
    return Path(paths["checkpoint_dir"]), Path(paths["report_path"])


def checkpoint_receipts(job, outcome, directories):
    """Latest two committed checkpoints per run, including resumed input copies."""
    found = {directory: {} for directory in directories}

    def add(receipt):
        path, identity = M.relative_path(receipt["checkpoint_path"]), M.relative_path(receipt["identity_path"])
        if (path.parent not in found or identity != path.parent / "identity.json"
                or not re.fullmatch(r"ckpt-[0-9]+\.pt", path.name)):
            raise ValueError("Checkpoint receipt is outside the requested run")
        if any(not re.fullmatch(r"[0-9a-f]{64}", receipt.get(k, ""))
               for k in ("checkpoint_sha256", "identity_sha256")):
            raise ValueError("Invalid checkpoint receipt hash")
        previous = found[path.parent].get(path)
        if previous is not None and previous != receipt:
            raise ValueError("Conflicting checkpoint receipts")
        found[path.parent][path] = receipt

    for directory in directories:
        identity_path = str(directory / "identity.json")
        for name, digest in job["inputs"].items():
            path = Path(name)
            if path.parent == directory and re.fullmatch(r"ckpt-[0-9]+\.pt", path.name):
                add({"checkpoint_path": name, "checkpoint_sha256": digest, "identity_path": identity_path,
                     "identity_sha256": job["inputs"].get(identity_path, "")})
    for receipt in outcome["checkpoints"]:
        if receipt.get("status") != "volume_commit_acknowledged":
            raise ValueError("Checkpoint lacks an acknowledged volume commit")
        add({key: receipt[key] for key in ("checkpoint_path", "checkpoint_sha256", "identity_path", "identity_sha256")})
    selected = {}
    for directory, candidates in found.items():
        ordered = sorted(candidates, key=lambda p: int(p.stem.split("-")[-1]))
        if not ordered:
            raise ValueError(f"No published checkpoint for {directory}")
        selected[directory] = [candidates[path] for path in ordered[-2:]]
    return selected


def collect_result(job_path, ledger_path=None, *, modal_command="modal"):
    """Reconcile an earlier successful local dispatch; this never launches a job."""
    job_path = Path(job_path).resolve()
    job = F.read_json(job_path)
    ledger_path = ROOT / "results/phase7/modal_usage.json" if ledger_path is None else Path(ledger_path)
    record_path = dispatch_record(job)
    record = F.read_json(record_path)
    if record["job_sha256"] != M.file_hash(job_path) or record.get("returncode") != 0:
        raise ValueError("Collection requires this exact job's successful local dispatch")
    if record.get("status") == "complete":
        return record
    M.validate_dispatch(job, F.read_json(ledger_path))
    protocol_path = local_path(job["protocol_path"])
    if M.file_hash(protocol_path) != job["protocol_sha256"]:
        raise ValueError("Prepared protocol changed")
    protocol = F.read_json(protocol_path)
    before = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=job["job_id"] + "-", dir=ROOT / "data/recovery_reports") as temporary:
            staging = Path(temporary)
            outcome_relative = Path("results/phase7/modal_jobs") / f"{job['job_id']}.json"
            outcome_path = download(outcome_relative, staging, modal_command)
            outcome = F.read_json(outcome_path)
            for key, expected in {"schema_version": 1, "job_id": job["job_id"], "mode": job["mode"],
                                  "job_sha256": M.file_hash(job_path), "source_sha256": job["source_sha256"],
                                  "reservation": job["reservation"]}.items():
                if outcome.get(key) != expected:
                    raise ValueError(f"Remote outcome {key} does not match the dispatched job")
            # Preserve failed outcomes for inspection, but never release their liability.
            M.copy_verified(outcome_path, local_path(outcome_relative), M.file_hash(outcome_path))
            if outcome.get("status") != "complete":
                raise ValueError("Remote outcome failed; reservation remains running")
            runs = {F.run_key(run): run for run in job["runs"]}
            reports = {f"fold{r['fold']}/{r['config']['model']}/seed{r['config']['seed']}": r for r in outcome["reports"]}
            if len(reports) != len(outcome["reports"]) or set(reports) != set(runs):
                raise ValueError("Remote reports do not match the requested runs")
            paths = {key: expected_paths(protocol, job, run) for key, run in runs.items()}
            receipts = checkpoint_receipts(job, outcome, {p[0] for p in paths.values()})
            copies = []
            for key, report in reports.items():
                directory, report_relative = paths[key]
                if report["report_path"] != str(report_relative):
                    raise ValueError("Reported output path differs from the requested run")
                downloaded_report = download(report_relative, staging, modal_command)
                if M.file_hash(downloaded_report) != report["report_sha256"]:
                    raise ValueError("Downloaded report SHA-256 mismatch")
                body = F.read_json(downloaded_report)
                if body != {k: v for k, v in report.items() if k not in ("report_path", "report_sha256")}:
                    raise ValueError("Downloaded report differs from immutable job outcome")
                run = runs[key]
                identity = report["identity"]
                for label, expected in {"fold": run["fold"], "model": run["model"], "seed": run["seed"],
                                        "experiment_id": protocol["experiment_id"], "protocol_sha256": F.digest(protocol),
                                        "mode": "pilot" if job["mode"] == "pilot" else "production"}.items():
                    if identity.get(label) != expected:
                        raise ValueError(f"Report identity {label} mismatch")
                if F.digest(identity) != report["identity_sha256"]:
                    raise ValueError("Report identity digest mismatch")
                data = protocol["data"][str(run["fold"])]
                for label, expected in {"data_identity": data["identity"], "data_files": data["files"],
                                        "source_sha256": protocol["training"]["source_sha256"],
                                        "architecture": R.architecture(run["model"])}.items():
                    if identity.get(label) != expected:
                        raise ValueError(f"Report scientific identity {label} mismatch")
                selected = receipts[directory]
                if not any(r["checkpoint_path"] == report["checkpoint_path"] and
                           r["checkpoint_sha256"] == report["checkpoint_sha256"] for r in selected):
                    raise ValueError("Report does not identify a latest published checkpoint")
                for receipt in selected:
                    checkpoint_path = download(receipt["checkpoint_path"], staging, modal_command)
                    identity_path = download(receipt["identity_path"], staging, modal_command)
                    M.verify_checkpoint(checkpoint_path, receipt["checkpoint_sha256"], identity_path, receipt["identity_sha256"])
                    if F.read_json(identity_path) != identity:
                        raise ValueError("Downloaded checkpoint identity differs from report")
                    copies.extend([(checkpoint_path, local_path(receipt["checkpoint_path"]), receipt["checkpoint_sha256"], False),
                                   (identity_path, local_path(receipt["identity_path"]), receipt["identity_sha256"], False)])
                snapshot = outcome_relative.with_suffix("") / f"fold{run['fold']}_{run['model']}_s{run['seed']}.report.json"
                copies.extend([(downloaded_report, local_path(snapshot), report["report_sha256"], False),
                               (downloaded_report, local_path(report_relative), report["report_sha256"], job["mode"] == "train")])
            manifest_path, manifest = None, None
            if job["mode"] == "train":
                manifest_path = ROOT / "results/phase7" / protocol["experiment_id"] / "run_manifest.json"
                manifest = F.read_json(manifest_path)
                if manifest["protocol_sha256"] != F.digest(protocol):
                    raise ValueError("Production manifest protocol hash mismatch")
                for key, report in reports.items():
                    matches = [r for r in manifest["runs"] if F.run_key(r) == key]
                    if len(matches) != 1 or not matches[0]["required"] or matches[0]["status"] == "reused":
                        raise ValueError("Production manifest does not contain one selected trainable run")
                    matches[0].update({field: report[field] for field in ("status", "checkpoint_path", "checkpoint_sha256",
                                                                        "report_path", "report_sha256", "stopped_by", "training_loop_hours")})
                    matches[0]["completed_jobs"] = list(dict.fromkeys(matches[0].get("completed_jobs", []) + [job["job_id"]]))
            for source, target, digest, replace in copies:
                M.copy_verified(source, target, digest, replace=replace)
            # Validate fresh ledger state after downloading; no stale read may clear another reservation.
            ledger = F.read_json(ledger_path)
            M.validate_dispatch(job, ledger)
            wall = max(record["wall_seconds"], outcome["runtime"]["elapsed_seconds"]) + time.monotonic() - before
            finished = B.finish(ledger, job["job_id"], status="complete", dispatch_wall_seconds=wall)
            if manifest is not None:
                R.atomic_json(manifest_path, manifest)
            R.atomic_json(ledger_path, finished)
            record.update(status="complete", outcome_path=str(outcome_relative), outcome_sha256=M.file_hash(outcome_path),
                          reconciliation_seconds=time.monotonic() - before, accounted_wall_seconds=wall)
            R.atomic_json(record_path, record)
            return record
    except BaseException as error:
        record.update(status="collection_failed", error_type=type(error).__name__, error=str(error),
                      reconciliation_seconds=time.monotonic() - before)
        R.atomic_json(record_path, record)
        raise


def dispatch(job_path, ledger_path=None, *, modal_command="modal"):
    job_path = Path(job_path).resolve()
    if not job_path.is_relative_to(ROOT):
        raise ValueError("The prepared job must be inside the project")
    job = F.read_json(job_path)
    ledger_path = ROOT / "results/phase7/modal_usage.json" if ledger_path is None else Path(ledger_path)
    M.validate_dispatch(job, F.read_json(ledger_path))
    record_path = dispatch_record(job)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": 1, "job_id": job["job_id"], "job_path": str(job_path.relative_to(ROOT)),
              "job_sha256": M.file_hash(job_path), "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "status": "started", "returncode": None}
    with record_path.open("x") as stream:
        json.dump(record, stream, indent=2)
    started = time.monotonic()
    log = record_path.with_suffix(".log")
    try:
        with log.open("x") as stream:
            process = subprocess.run([modal_command, "run", "scripts/modal_final.py", "--job", str(job_path.relative_to(ROOT))],
                                     cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=job["timeout_seconds"] + M.STARTUP_TIMEOUT + 600)
        record.update(returncode=process.returncode, status="cli_complete" if process.returncode == 0 else "cli_failed")
    except BaseException as error:
        record.update(status="cli_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        record.update(wall_seconds=time.monotonic() - started, log_path=str(log.relative_to(ROOT)))
        R.atomic_json(record_path, record)
    if record["returncode"] != 0:
        raise RuntimeError("Modal command failed; running reservation retained, no automatic retry")
    return collect_result(job_path, ledger_path, modal_command=modal_command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--ledger")
    parser.add_argument("--modal", default="modal", help="Path to the installed Modal CLI")
    parser.add_argument("--collect-only", action="store_true", help="Explicitly reconcile a prior successful dispatch without launching")
    args = parser.parse_args(argv)
    try:
        result = (collect_result if args.collect_only else dispatch)(args.job, args.ledger, modal_command=args.modal)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Replication dispatch stopped: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
