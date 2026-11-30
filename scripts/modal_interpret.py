"""One explicitly reserved, finite GPU interpretation job; no training or test scoring."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

LOCAL_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path("/workspace/ml4fg-project")
VOLUME_ROOT = Path("/volume")
VOLUME_NAME = "ml4fg-interpretation"
TIMEOUT = 3600


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def relative(path):
    p = Path(path)
    if p.is_absolute() or not p.parts or ".." in p.parts:
        raise ValueError("Inputs must be nonempty project-relative paths")
    return p


def copy_verified(source, target, sha):
    if digest(source) != sha:
        raise ValueError(f"Input hash mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and digest(target) == sha:
        return
    if target.exists():
        raise ValueError(f"Conflicting existing file: {target}")
    temporary = target.with_name(target.name + ".copy-tmp")
    if temporary.exists():
        raise ValueError("An interrupted copy requires explicit reconciliation")
    shutil.copy2(source, temporary)
    if digest(temporary) != sha:
        raise ValueError("Copy verification failed")
    temporary.replace(target)


def validate_job(job, ledger):
    from ml4fg import final_budget as B

    if (
        job.get("schema_version") != 1
        or job.get("purpose") != "interpretation"
        or not re.fullmatch(r"[A-Za-z0-9_-]+", job.get("job_id", ""))
    ):
        raise ValueError("Invalid interpretation job")
    matches = [
        r
        for r in ledger["replication_budget"]["reservations"]
        if r["job_id"] == job["job_id"]
    ]
    if len(matches) != 1:
        raise ValueError("Exactly one matching ledger reservation is required")
    reservation = matches[0]
    if reservation != job["reservation"] or reservation["status"] != "running":
        raise ValueError("Exact active reservation required")
    B.validate_reservation(
        reservation, gpu="T4", timeout_seconds=TIMEOUT, run_key=job["analysis_id"]
    )
    accounting = B.accounting(ledger)
    if reservation["purpose"] != "inference" or accounting["running_workers"] != 1:
        raise ValueError("Interpretation must be the only paid worker")
    if accounting["accounted_usd"] + accounting[
        "future_inference_reserve_usd"
    ] > 27 + 1e-9 or any(
        accounting["by_purpose_usd"][purpose] > cap + 1e-9
        for purpose, cap in B.CAPS.items()
    ):
        raise ValueError(
            "Interpretation exceeds the cumulative budget or protected allocations"
        )
    if (
        not job.get("inputs")
        or job["inputs"].get(job["spec_path"]) != job["spec_sha256"]
        or "results/phase7/modal_usage.json" not in job["inputs"]
    ):
        raise ValueError("Hashed specification and ledger inputs are required")
    for p, sha in job["inputs"].items():
        relative(p)
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("Invalid input hash")
    relative(job["spec_path"])


def validate_local_job(job):
    # The installed Modal CLI uses a different Python environment from the scientific venv.
    sys.path.insert(0, str(LOCAL_ROOT / "src"))
    path = LOCAL_ROOT / relative(job)
    validate_job(
        json.loads(path.read_text()),
        json.loads((LOCAL_ROOT / "results/phase7/modal_usage.json").read_text()),
    )
    return path


try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    app = modal.App("ml4fg-controlled-interpretation")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("g++")
        .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu126")
        .pip_install(
            "numpy==2.5.5",
            "scipy==1.18.1",
            "pandas==3.1.1",
            "anndata==0.13.4",
            "h5py==3.16.0",
            "scikit-learn==1.9.1",
            "MOODS-python==1.9.4.1",
        )
        .add_local_dir(
            LOCAL_ROOT / "src",
            str(PROJECT_ROOT / "src"),
            copy=True,
            ignore=["**/__pycache__/**", "**/*.pyc", "**/*.egg-info/**"],
        )
        .add_local_file(
            LOCAL_ROOT / "pyproject.toml",
            str(PROJECT_ROOT / "pyproject.toml"),
            copy=True,
        )
        .add_local_file(
            LOCAL_ROOT / "scripts/interpretability.py",
            str(PROJECT_ROOT / "scripts/interpretability.py"),
            copy=True,
        )
        .add_local_file(
            LOCAL_ROOT / "scripts/interpret_dispatch.py",
            str(PROJECT_ROOT / "scripts/interpret_dispatch.py"),
            copy=True,
        )
        .add_local_file(
            LOCAL_ROOT / "scripts/modal_interpret.py",
            str(PROJECT_ROOT / "scripts/modal_interpret.py"),
            copy=True,
        )
        .add_local_file(
            LOCAL_ROOT / "env/interpretability-requirements.txt",
            str(PROJECT_ROOT / "env/interpretability-requirements.txt"),
            copy=True,
        )
        .run_commands(f"python -m pip install --no-deps -e {PROJECT_ROOT}")
    )

    @app.function(
        image=image,
        gpu="T4",
        cpu=(2, 2),
        memory=(8192, 8192),
        timeout=TIMEOUT,
        startup_timeout=120,
        volumes={str(VOLUME_ROOT): volume},
        retries=0,
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        scaledown_window=2,
        single_use_containers=True,
    )
    def interpret(job_path, job_sha):
        import time
        import torch
        from ml4fg import final_eval as F
        from ml4fg.interpretation import spec as S, workflow as W

        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        started = time.monotonic()
        job_file = VOLUME_ROOT / relative(job_path)
        if digest(job_file) != job_sha:
            raise ValueError("Prepared job changed")
        job = json.loads(job_file.read_text())
        outcome_path = (
            VOLUME_ROOT
            / "results/interpretability/jobs"
            / f"{job['job_id']}.outcome.json"
        )
        if outcome_path.exists():
            raise ValueError(
                "This job already has an immutable outcome; collect it instead"
            )
        for name, sha in job["inputs"].items():
            copy_verified(
                VOLUME_ROOT / relative(name), PROJECT_ROOT / relative(name), sha
            )
        validate_job(job, F.read_json(PROJECT_ROOT / "results/phase7/modal_usage.json"))
        spec = S.validate(PROJECT_ROOT / job["spec_path"])
        if F.ROOT != PROJECT_ROOT or spec["analysis_id"] != job["analysis_id"]:
            raise ValueError("Project/specification identity mismatch")
        if F.sha256(PROJECT_ROOT / job["spec_path"]) != job["spec_sha256"]:
            raise ValueError("Specification changed")
        receipts = []
        status = "complete"
        error = None
        try:
            for entry in spec["runs"]:
                paths = W.run(
                    PROJECT_ROOT / job["spec_path"],
                    number=entry["run"]["fold"],
                    device="cuda",
                )
                for path in paths:
                    receipt = F.read_json(path)
                    array = PROJECT_ROOT / receipt["artifact"]["path"]
                    for p in (path, array):
                        copy_verified(
                            p, VOLUME_ROOT / p.relative_to(PROJECT_ROOT), digest(p)
                        )
                    volume.commit()
                    receipts.append(
                        {
                            "path": F.relative(path),
                            "sha256": F.sha256(path),
                            "artifact": receipt["artifact"],
                        }
                    )
        except Exception as exc:
            status = "failed"
            error = {"type": type(exc).__name__, "message": str(exc)}
        outcome = {
            "schema_version": 1,
            "job_id": job["job_id"],
            "job_sha256": job_sha,
            "status": status,
            "error": error,
            "spec_sha256": job["spec_sha256"],
            "reservation": job["reservation"],
            "receipts": receipts,
            "runtime": {
                "elapsed_seconds": time.monotonic() - started,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "timeout_seconds": TIMEOUT,
                "cpu": 2,
                "memory_gib": 8,
            },
        }
        F.write_once(outcome_path, outcome)
        volume.commit()
        return outcome

    @app.local_entrypoint()
    def main(job: str):
        # Fresh local ledger prevents launching a job while training is active.
        path = validate_local_job(job)
        result = interpret.remote(job, digest(path))
        print(json.dumps(result, indent=2))
        if result["status"] != "complete":
            raise RuntimeError(
                "Interpretation failed; retain reservation and partial receipts"
            )


if __name__ == "__main__":
    raise SystemExit("Invoke with modal run scripts/modal_interpret.py --job ...")
