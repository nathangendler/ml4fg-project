"""Bounded PBMC pilot/training adapter; the operator reserves and uploads first.

Use ``modal run scripts/modal_final.py --job results/phase7/.../job.json``.
The existing ml4fg-pbmc-replication Volume holds project-relative input paths.
This module never creates a Volume, uploads inputs, trains on import, or retries.
Each invocation runs one GPU job; the shared budget ledger permits up to nine active jobs.
Pilot jobs run the three primary models sequentially in isolated scratch paths.
Schema-2 jobs train one data-v2 run in a single call whose timeout follows its max_hours cap.
Download the job result and checkpoint/identity files, then call verify_checkpoint
on those downloaded files to verify persistence independently of the writer.

Modal references checked 2026-11-29: https://modal.com/docs/guide/resources,
https://modal.com/docs/guide/timeouts, https://modal.com/docs/guide/volumes,
https://modal.com/docs/guide/dynamic-function-config.
"""
import hashlib
import json
import math
import platform
import re
import shutil
import sys
import time
from pathlib import Path

LOCAL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path("/workspace/ml4fg-project")
VOLUME_ROOT = Path("/volume")
VOLUME_NAME = "ml4fg-pbmc-replication"
MODELS = ("main_reg", "adaln_reg", "xchrom_tf")
PILOT_TIMEOUT = 600
TRAIN_TIMEOUT = 3600
LONG_TRAIN_TIMEOUT = 86400
TIMEOUT_MARGIN = 540
STARTUP_TIMEOUT = 120
MAX_CONTAINERS = 9
INPUT_PREFIXES = ("data/processed/pbmc/", "data/processed/pbmc_v2/", "data/processed/phase7/", "results/phase7/",
                  "results/final/")


def train_timeout(max_hours):
    """A schema-2 call's timeout: the cumulative cap plus the margin for preparation, sampler replay, checkpoint and
    validation work and stop-boundary overshoot that the replication's chunks used."""
    return math.ceil(max_hours * 3600) + TIMEOUT_MARGIN


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Expected a nonempty project-relative path without '..'")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash(root):
    root = Path(root)
    paths = sorted((root / "src/ml4fg").glob("*.py")) + [
        root / "pyproject.toml", root / "scripts/modal_final.py", root / "env/modal-requirements.txt"]
    pairs = [(str(path.relative_to(root)), file_hash(path)) for path in paths]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def copy_verified(source, destination, expected, *, replace=False):
    source, destination = Path(source), Path(destination)
    if file_hash(source) != expected:
        raise ValueError(f"SHA-256 mismatch: {source}")
    if destination.exists():
        if file_hash(destination) == expected:
            return
        if not replace:
            raise ValueError(f"Conflicting existing file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".upload-tmp")
    shutil.copyfile(source, temporary)
    if file_hash(temporary) != expected:
        raise ValueError(f"Copied SHA-256 mismatch: {source}")
    temporary.replace(destination)


def validate_job(job):
    from ml4fg.final_budget import validate_reservation

    schema = job.get("schema_version")
    if schema not in (1, 2) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job.get("job_id", "")):
        raise ValueError("Invalid job schema or ID")
    mode, gpu, timeout = job.get("mode"), job.get("gpu"), job.get("timeout_seconds")
    if mode not in ("pilot", "train") or gpu not in ("T4", "L4") or (schema == 2 and mode != "train"):
        raise ValueError("Only pilot/train jobs on T4 or L4 are supported, and schema 2 only trains")
    maximum = PILOT_TIMEOUT if mode == "pilot" else TRAIN_TIMEOUT if schema == 1 else LONG_TRAIN_TIMEOUT
    if type(timeout) is not int or not 1 <= timeout <= maximum:
        raise ValueError("Job timeout exceeds its bounded mode")
    runs = job.get("runs", [])
    for run in runs:
        if run.get("model") not in MODELS or run.get("fold") not in (1, 2, 3) or run.get("seed") not in (0, 1, 2):
            raise ValueError("Invalid primary run")
        hours = run.get("resources", {}).get("max_hours")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
            raise ValueError("Every run requires an explicit positive cumulative max_hours")
    if mode == "pilot":
        if (len(runs) != 3 or {r["model"] for r in runs} != set(MODELS)
                or len({(r["fold"], r["seed"]) for r in runs}) != 1):
            raise ValueError("Pilot requires one matched three-model fold/seed bundle")
        if type(job.get("smoke_steps")) is not int or not 5 <= job["smoke_steps"] <= 10:
            raise ValueError("Pilot requires 5–10 training steps")
        run_key = f"pilot/{gpu}"
    else:
        if len(runs) != 1:
            raise ValueError("Training dispatch requires exactly one run")
        r = runs[0]
        run_key = f"fold{r['fold']}/{r['model']}/seed{r['seed']}"
        if schema == 2:
            from ml4fg.final_eval import variant_key
            from ml4fg.final_v2 import check_variant

            run_key += f"/{variant_key(check_variant(r.get('variant')))}"
            if timeout != train_timeout(r["resources"]["max_hours"]):
                raise ValueError("A schema-2 timeout must be its max_hours cap plus the fixed margin")
    reservation = job.get("reservation", {})
    validate_reservation(reservation, gpu=gpu, timeout_seconds=timeout, run_key=run_key)
    if (reservation.get("job_id") != job["job_id"]
            or reservation.get("purpose") != {"pilot": "pilot", "train": "training"}[mode]
            or reservation.get("cpu") != 2 or reservation.get("memory_gib") != 8
            or reservation.get("startup_timeout_seconds") != STARTUP_TIMEOUT):
        raise ValueError("Reservation does not match the dispatched job/resources")
    relative_path(job["protocol_path"])
    if not job.get("inputs"):
        raise ValueError("Explicit hashed inputs are required")
    for path, digest in job["inputs"].items():
        relative_path(path)
        if not path.startswith(INPUT_PREFIXES):
            raise ValueError("Job inputs must be data or result artifacts, never executable source")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid input SHA-256")
    if job["inputs"].get(job["protocol_path"]) != job.get("protocol_sha256"):
        raise ValueError("Protocol must be included in the hashed inputs")


def validate_dispatch(job, ledger):
    """A detached reservation is insufficient: require the current cumulative ledger."""
    from ml4fg.final_budget import MAX_WORKERS, accounting

    validate_job(job)
    totals = accounting(ledger)
    budget = ledger["replication_budget"]
    matches = [entry for entry in budget["reservations"] if entry["job_id"] == job["job_id"]]
    if len(matches) != 1 or matches[0] != job["reservation"]:
        raise ValueError("Job reservation does not exactly match the cumulative ledger")
    limit = 1 if job["schema_version"] == 1 else MAX_WORKERS
    if matches[0]["status"] != "running" or not 1 <= totals["running_workers"] <= limit:
        raise ValueError(f"Job must be one of at most {limit} dispatched running workers")
    if (totals["accounted_usd"] + totals["future_inference_reserve_usd"]
            > ledger["budget_usd"] - budget["contingency_usd"] + 1e-9
            or any(totals["by_purpose_usd"][purpose] > cap + 1e-9
                   for purpose, cap in budget["purpose_caps_usd"].items())):
        raise ValueError("Cumulative ledger exceeds its budget or protected reserves")


def verify_checkpoint(path, expected_hash, identity_path, expected_identity_hash):
    """Verify a newly committed or independently downloaded checkpoint without training."""
    import torch

    if file_hash(path) != expected_hash or file_hash(identity_path) != expected_identity_hash:
        raise ValueError("Checkpoint/identity file hash mismatch")
    identity = json.loads(Path(identity_path).read_text())
    identity_digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("run_identity_sha256") != identity_digest:
        raise ValueError("Checkpoint payload does not match its run identity")
    return {"checkpoint_sha256": expected_hash, "identity_sha256": expected_identity_hash}


def checkpoint_publisher(commit, receipts):
    """A failed hash/copy/commit stops training; no local-only save claims durability."""
    def publish(path):
        path = Path(path)
        identity = path.parent / "identity.json"
        expected, identity_hash = file_hash(path), file_hash(identity)
        verify_checkpoint(path, expected, identity, identity_hash)
        relative, identity_relative = path.relative_to(PROJECT_ROOT), identity.relative_to(PROJECT_ROOT)
        copy_verified(identity, VOLUME_ROOT / identity_relative, identity_hash)
        copy_verified(path, VOLUME_ROOT / relative, expected)
        commit()
        receipts.append({"checkpoint_path": str(relative), "checkpoint_sha256": expected,
                         "identity_path": str(identity_relative), "identity_sha256": identity_hash,
                         "status": "volume_commit_acknowledged"})
    return publish


def execute_job(job_relative, job_sha256, commit):
    started = time.monotonic()
    job_relative = relative_path(job_relative)
    job_path = VOLUME_ROOT / job_relative
    if file_hash(job_path) != job_sha256:
        raise ValueError("Dispatched job hash mismatch")
    job = json.loads(job_path.read_text())
    validate_job(job)
    output = VOLUME_ROOT / "results/phase7/modal_jobs" / f"{job['job_id']}.json"
    if output.exists():
        raise ValueError("Job ID already has an outcome; reserve a new job before resuming")
    if source_hash(PROJECT_ROOT) != job["source_sha256"]:
        raise ValueError("Remote code differs from the dispatched source hash")
    for relative, expected in job["inputs"].items():
        copy_verified(VOLUME_ROOT / relative, PROJECT_ROOT / relative, expected)
    protocol = json.loads((PROJECT_ROOT / job["protocol_path"]).read_text())
    import torch
    from ml4fg.final_runs import run_one

    if not torch.cuda.is_available():
        raise RuntimeError("A requested GPU is required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    receipts, reports = [], []
    publish = checkpoint_publisher(commit, receipts)
    result = {"schema_version": 1, "job_id": job["job_id"], "mode": job["mode"],
              "job_sha256": job_sha256, "source_sha256": job["source_sha256"],
              "reservation": job["reservation"], "reports": reports, "checkpoints": receipts}
    try:
        for run in job["runs"]:
            run = dict(run)
            run["resources"] = dict(run.get("resources", {}), reservation=job["reservation"])
            pilot = job["mode"] == "pilot"
            scratch = PROJECT_ROOT / "data/processed/phase7/pilots" / job["job_id"] / run["model"] if pilot else None
            report = run_one(protocol, run, device="cuda", max_hours=run["resources"].get("max_hours"),
                             checkpoint_callback=publish, smoke=job["smoke_steps"] if pilot else None,
                             scratch_dir=scratch, pilot=pilot)
            reports.append(report)
            report_path = scratch / "report.json" if pilot else PROJECT_ROOT / report["report_path"]
            copy_verified(report_path, VOLUME_ROOT / report_path.relative_to(PROJECT_ROOT),
                          file_hash(report_path), replace=not pilot)
            commit()
        result["status"] = "complete"
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
    result["runtime"] = {"elapsed_seconds": time.monotonic() - started,
                         "python": platform.python_version(), "torch": torch.__version__,
                         "gpu": torch.cuda.get_device_name(), "requested_gpu": job["gpu"],
                         "timeout_seconds": job["timeout_seconds"], "cpu_limit": 2, "memory_limit_mib": 8192}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    commit()
    return result


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    app = modal.App("ml4fg-pbmc-replication")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu126")
             .pip_install("numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.1", "anndata==0.13.4",
                          "h5py==3.16.0", "scikit-learn==1.9.1")
             .add_local_dir(LOCAL_ROOT / "src", str(PROJECT_ROOT / "src"), copy=True,
                            ignore=["**/__pycache__/**", "**/*.pyc", "**/*.egg-info/**"])
             .add_local_file(LOCAL_ROOT / "pyproject.toml", str(PROJECT_ROOT / "pyproject.toml"), copy=True)
             .add_local_file(LOCAL_ROOT / "scripts/modal_final.py", str(PROJECT_ROOT / "scripts/modal_final.py"), copy=True)
             .add_local_file(LOCAL_ROOT / "env/modal-requirements.txt", str(PROJECT_ROOT / "env/modal-requirements.txt"), copy=True)
             .run_commands(f"python -m pip install --no-deps -e {PROJECT_ROOT}"))

    @app.function(image=image, gpu="T4", cpu=(2, 2), memory=(8192, 8192),
                  volumes={str(VOLUME_ROOT): volume}, timeout=PILOT_TIMEOUT, startup_timeout=STARTUP_TIMEOUT,
                  retries=0, max_containers=MAX_CONTAINERS, min_containers=0, buffer_containers=0,
                  scaledown_window=2, single_use_containers=True)
    def run_job(job_relative: str, job_sha256: str):
        return execute_job(job_relative, job_sha256, volume.commit)

    @app.local_entrypoint()
    def main(job: str):
        sys.path.insert(0, str(LOCAL_ROOT / "src"))
        path = relative_path(job)
        spec = json.loads((LOCAL_ROOT / path).read_text())
        validate_job(spec)
        if source_hash(LOCAL_ROOT) != spec["source_sha256"]:
            raise ValueError("Local source changed after this job was prepared")
        for relative, expected in spec["inputs"].items():
            if file_hash(LOCAL_ROOT / relative) != expected:
                raise ValueError(f"Local input changed after this job was prepared: {relative}")
        ledger = json.loads((LOCAL_ROOT / "results/phase7/modal_usage.json").read_text())
        validate_dispatch(spec, ledger)
        result = run_job.with_options(gpu=spec["gpu"], timeout=spec["timeout_seconds"]).remote(
            str(path), file_hash(LOCAL_ROOT / path))
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["status"] != "complete":
            raise RuntimeError("Job failed; retain its reservation until usage is reconciled")


if __name__ == "__main__":
    raise SystemExit("Invoke with: modal run scripts/modal_final.py --job results/phase7/.../job.json")
