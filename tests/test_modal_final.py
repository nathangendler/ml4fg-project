import copy
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch

from ml4fg import final_budget as B
from ml4fg.final_eval import digest

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "results/phase7/pbmc-v2/jobs"
SPEC = importlib.util.spec_from_file_location("modal_final", ROOT / "scripts/modal_final.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_hashing_supports_python310_without_file_digest(tmp_path, monkeypatch):
    monkeypatch.delattr(M.hashlib, "file_digest", raising=False)
    path = tmp_path / "input"
    payload = b"original input\n" * 100_000
    path.write_bytes(payload)
    assert M.file_hash(path) == M.hashlib.sha256(payload).hexdigest()


def job_spec():
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": .5}, "2026-11-29")
    _, reservation = B.reserve(ledger, "pilot-t4", purpose="pilot", run_key="pilot/T4", gpu="T4", timeout_seconds=600)
    protocol_path = "results/phase7/pilot-protocol.json"
    return {"schema_version": 1, "job_id": "pilot-t4", "mode": "pilot", "gpu": "T4",
            "timeout_seconds": 600, "smoke_steps": 5, "reservation": reservation,
            "protocol_path": protocol_path, "protocol_sha256": "0" * 64,
            "inputs": {protocol_path: "0" * 64},
            "runs": [{"model": model, "fold": 1, "seed": 0, "resources": {"max_hours": .15}} for model in M.MODELS]}


def test_dispatch_rejects_unfunded_or_unbounded_work():
    original = job_spec()
    M.validate_job(original)
    changes = [lambda j: j.update(timeout_seconds=601),
               lambda j: j.update(gpu="A100"),
               lambda j: j.update(smoke_steps=100),
               lambda j: j["runs"].pop(),
               lambda j: j["runs"][0]["resources"].update(max_hours=float("nan")),
               lambda j: j["reservation"].update(reserved_usd=.01),
               lambda j: j["reservation"].update(cpu=8),
               lambda j: j["reservation"].update(status="complete"),
               lambda j: j["inputs"].update({"src/ml4fg/train.py": "0" * 64}),
               lambda j: j["inputs"].update({"data/../escape": "0" * 64})]
    for change in changes:
        job = copy.deepcopy(original)
        change(job)
        with pytest.raises(ValueError):
            M.validate_job(job)


def test_dispatch_requires_exact_running_ledger_reservation_and_available_budget():
    job = job_spec()
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": .5}, "2026-11-29")
    ledger, reservation = B.reserve(ledger, job["job_id"], purpose="pilot", run_key="pilot/T4",
                                    gpu="T4", timeout_seconds=600)
    job["reservation"] = reservation
    with pytest.raises(ValueError, match="dispatched running worker"):
        M.validate_dispatch(job, ledger)
    ledger, job["reservation"] = B.dispatch(ledger, job["job_id"])
    M.validate_dispatch(job, ledger)

    fabricated = copy.deepcopy(job)
    fabricated["reservation"]["reserved_usd"] += .01
    with pytest.raises(ValueError, match="exactly match"):
        M.validate_dispatch(fabricated, ledger)
    absent = copy.deepcopy(ledger)
    absent["replication_budget"]["reservations"] = []
    with pytest.raises(ValueError, match="exactly match"):
        M.validate_dispatch(job, absent)
    overbudget = copy.deepcopy(ledger)
    overbudget["replication_budget"]["prior_accounted_usd"] = 29
    with pytest.raises(ValueError, match="budget or protected reserves"):
        M.validate_dispatch(job, overbudget)
    concurrent = copy.deepcopy(ledger)
    concurrent["replication_budget"]["reservations"].append(dict(job["reservation"], job_id="second-job"))
    with pytest.raises(ValueError, match="at most 1 dispatched running worker"):
        M.validate_dispatch(job, concurrent)
    concurrent["replication_budget"]["reservations"] += [dict(job["reservation"], job_id=f"job-{i}") for i in range(8)]
    with pytest.raises(ValueError, match="At most 9 paid workers"):
        M.validate_dispatch(job, concurrent)


def test_schema2_jobs_may_run_beside_each_other():
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": .5}, "2026-11-29")
    jobs = [json.loads((JOBS / f"v2-f1-main_reg-{key}-s0.json").read_text())
            for key in ("v2-size30-plain", "v2-size30-deviation")]
    for job in jobs:
        ledger, _ = B.reserve(ledger, job["job_id"], purpose="training", run_key=job["reservation"]["run_key"],
                              gpu="T4", timeout_seconds=job["timeout_seconds"])
        ledger, job["reservation"] = B.dispatch(ledger, job["job_id"], max_workers=9)
    for job in jobs:
        M.validate_dispatch(job, ledger)


def committed_jobs():
    return {path.stem: json.loads(path.read_text()) for path in sorted(JOBS.glob("*.json"))}


def test_the_committed_v2_jobs_are_valid_and_match_a_fresh_build():
    spec = importlib.util.spec_from_file_location("v2_jobs", ROOT / "scripts/v2_jobs.py")
    v2_jobs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2_jobs)
    jobs = committed_jobs()
    assert len(jobs) == 9
    for job in jobs.values():
        M.validate_job(job)
    ledger = json.loads((ROOT / "results/phase7/modal_usage.json").read_text())
    built = {job["job_id"]: job for job in v2_jobs.build_jobs(ROOT / "results/final/protocol-v2.json", ledger)}
    for job in [*jobs.values(), *built.values()]:
        del job["reservation"]["reserved_at_utc"]
    assert built == jobs


def test_modal_runs_as_many_containers_as_the_v2_protocol_declares():
    protocol = json.loads((ROOT / "results/final/protocol-v2.json").read_text())
    assert M.MAX_CONTAINERS == protocol["resources"]["max_containers"] == 9


def retimed(job, timeout):
    job["timeout_seconds"] = job["reservation"]["timeout_seconds"] = timeout
    r = job["reservation"]
    r["reserved_usd"] = round((timeout + 130) * r["rate_usd_per_second"] + r["overhead_usd"], 9)


def as_schema1(job):
    job["schema_version"] = 1
    run = job["runs"][0]
    del run["variant"]
    job["reservation"]["run_key"] = f"fold{run['fold']}/{run['model']}/seed{run['seed']}"
    retimed(job, 3601)


@pytest.mark.parametrize("change, message", [
    (lambda job: job.update(mode="pilot", smoke_steps=5), "schema 2 only trains"),
    (lambda job: retimed(job, job["timeout_seconds"] + 60), "cap plus the fixed margin"),
    (as_schema1, "bounded mode"),
])
def test_v2_and_replication_jobs_keep_their_timeouts_and_modes(change, message):
    job = committed_jobs()["v2-f1-main_reg-v2-size30-plain-s0"]
    change(job)
    with pytest.raises(ValueError, match=message):
        M.validate_job(job)


def save_checkpoint(directory):
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"fold": 1, "model": "main_reg", "seed": 0}
    (directory / "identity.json").write_text(json.dumps(identity))
    path = directory / "ckpt-000000.pt"
    torch.save({"run_identity_sha256": digest(identity), "model": {"weight": torch.ones(1)}}, path)
    return path


def test_commit_receipt_requires_valid_checkpoint_and_successful_commit(tmp_path, monkeypatch):
    root, volume = tmp_path / "project", tmp_path / "volume"
    monkeypatch.setattr(M, "PROJECT_ROOT", root)
    monkeypatch.setattr(M, "VOLUME_ROOT", volume)
    path = save_checkpoint(root / "data/processed/phase7/run")
    receipts, commits = [], []
    M.checkpoint_publisher(lambda: commits.append(True), receipts)(path)
    assert len(commits) == len(receipts) == 1
    receipt = receipts[0]
    downloaded = tmp_path / "download"
    shutil.copytree(volume, downloaded)
    M.verify_checkpoint(downloaded / receipt["checkpoint_path"], receipt["checkpoint_sha256"],
                        downloaded / receipt["identity_path"], receipt["identity_sha256"])
    (downloaded / receipt["checkpoint_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        M.verify_checkpoint(downloaded / receipt["checkpoint_path"], receipt["checkpoint_sha256"],
                            downloaded / receipt["identity_path"], receipt["identity_sha256"])

    def failed_commit():
        raise RuntimeError("commit failed")

    failed_receipts = []
    with pytest.raises(RuntimeError, match="commit failed"):
        M.checkpoint_publisher(failed_commit, failed_receipts)(path)
    assert failed_receipts == []
    torch.save({"run_identity_sha256": "wrong"}, path)
    with pytest.raises(ValueError, match="run identity"):
        M.checkpoint_publisher(lambda: None, [])(path)


@pytest.fixture
def staged_job(tmp_path, monkeypatch):
    root, volume = tmp_path / "project", tmp_path / "volume"
    monkeypatch.setattr(M, "PROJECT_ROOT", root)
    monkeypatch.setattr(M, "VOLUME_ROOT", volume)
    for name in ("src/ml4fg/fixture.py", "pyproject.toml", "scripts/modal_final.py", "env/modal-requirements.txt"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source fixture\n")
    job = job_spec()
    protocol = volume / job["protocol_path"]
    protocol.parent.mkdir(parents=True)
    protocol.write_text(json.dumps({"experiment_id": "pilot-fixture", "status": "draft"}))
    job["protocol_sha256"] = M.file_hash(protocol)
    job["inputs"][job["protocol_path"]] = M.file_hash(protocol)
    job["source_sha256"] = M.source_hash(root)
    job_path = volume / "results/phase7/pilot-job.json"
    job_path.write_text(json.dumps(job))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Fixture T4")
    return root, volume, job_path, job


def test_pilot_is_sequential_persists_each_checkpoint_and_records_failure(staged_job, monkeypatch):
    root, volume, job_path, job = staged_job
    calls, commits = [], []

    def run_one(protocol, run, **kwargs):
        calls.append(run["model"])
        assert kwargs["pilot"] is True and kwargs["smoke"] == 5 and kwargs["device"] == "cuda"
        assert run["resources"]["reservation"] == job["reservation"]
        checkpoint = save_checkpoint(kwargs["scratch_dir"] / "checkpoints")
        kwargs["checkpoint_callback"](checkpoint)
        if run["model"] == "adaln_reg":
            raise RuntimeError("measured pilot failure")
        report = {"model": run["model"], "config": {"smoke_steps": 5}}
        (kwargs["scratch_dir"] / "report.json").write_text(json.dumps(report))
        return report

    monkeypatch.setitem(sys.modules, "ml4fg.final_runs", types.SimpleNamespace(run_one=run_one))
    result = M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: commits.append(True))
    assert calls == ["main_reg", "adaln_reg"]
    assert result["status"] == "failed" and len(result["checkpoints"]) == 2
    assert result["reservation"] == job["reservation"]  # Failure does not release pending liability.
    saved = volume / "results/phase7/modal_jobs/pilot-t4.json"
    assert json.loads(saved.read_text())["error_type"] == "RuntimeError"
    with pytest.raises(ValueError, match="already has an outcome"):
        M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: None)


def test_source_drift_fails_before_loading_training_code(staged_job):
    root, volume, job_path, _ = staged_job
    (root / "src/ml4fg/fixture.py").write_text("# changed source\n")
    with pytest.raises(ValueError, match="source hash"):
        M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: None)


def test_complete_pilot_publishes_all_three_reports(staged_job, monkeypatch):
    _, volume, job_path, _ = staged_job
    calls = []

    def run_one(protocol, run, **kwargs):
        calls.append(run["model"])
        checkpoint = save_checkpoint(kwargs["scratch_dir"] / "checkpoints")
        kwargs["checkpoint_callback"](checkpoint)
        report = {"model": run["model"], "config": {"smoke_steps": 5}}
        (kwargs["scratch_dir"] / "report.json").write_text(json.dumps(report))
        return report

    monkeypatch.setitem(sys.modules, "ml4fg.final_runs", types.SimpleNamespace(run_one=run_one))
    result = M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: None)
    assert calls == list(M.MODELS)
    assert result["status"] == "complete"
    assert len(result["reports"]) == len(result["checkpoints"]) == 3
    for model in M.MODELS:
        assert (volume / f"data/processed/phase7/pilots/pilot-t4/{model}/report.json").is_file()


def test_production_passes_resume_and_cumulative_limit_to_the_same_runner(staged_job, monkeypatch):
    root, volume, job_path, job = staged_job
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": .5}, "2026-11-29")
    _, reservation = B.reserve(ledger, "production-t4", purpose="training", run_key="fold1/main_reg/seed0",
                               gpu="T4", timeout_seconds=3600)
    run = {"fold": 1, "model": "main_reg", "seed": 0, "resume": True, "resources": {"max_hours": 2.0}}
    job.update(job_id="production-t4", mode="train", timeout_seconds=3600, runs=[run], reservation=reservation)
    job_path.write_text(json.dumps(job))

    def run_one(protocol, entry, **kwargs):
        assert entry["resume"] is True and kwargs["max_hours"] == 2.0
        assert kwargs["pilot"] is False and kwargs["scratch_dir"] is None and kwargs["smoke"] is None
        assert entry["resources"]["reservation"] == reservation
        checkpoint = save_checkpoint(root / "data/processed/phase7/pilot-fixture/pbmc/fold1/main_reg/seed0")
        kwargs["checkpoint_callback"](checkpoint)
        report = {"status": "budget_stopped", "stopped_by": "budget",
                  "report_path": "results/phase7/pilot-fixture/pbmc/fold1/main_reg/seed0.json"}
        path = root / report["report_path"]
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))
        return report

    monkeypatch.setitem(sys.modules, "ml4fg.final_runs", types.SimpleNamespace(run_one=run_one))
    result = M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: None)
    assert result["status"] == "complete"
    assert result["reports"][0]["status"] == "budget_stopped"
    assert json.loads((volume / "results/phase7/pilot-fixture/pbmc/fold1/main_reg/seed0.json").read_text())["stopped_by"] == "budget"


def test_staged_data_hash_drift_fails_before_training(staged_job):
    _, volume, job_path, job = staged_job
    (volume / job["protocol_path"]).write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        M.execute_job(str(job_path.relative_to(volume)), M.file_hash(job_path), lambda: None)
