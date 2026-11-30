import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from ml4fg import final_budget as B, final_eval as F, final_runs as R

SPEC = importlib.util.spec_from_file_location("replication_dispatch", Path(__file__).resolve().parents[1] / "scripts/replication_dispatch.py")
D = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(D)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root, volume = tmp_path / "project", tmp_path / "volume"
    root.mkdir()
    monkeypatch.setattr(D, "ROOT", root)

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True))

    protocol = {"experiment_id": "replication", "training": {"source_sha256": {"train.py": "fixture"}},
                "data": {"2": {"identity": {"fold": 2, "tf_order_sha256": "fixture"}, "files": {}}}}
    protocol_path = "results/phase7/replication/protocol.json"
    write(root / protocol_path, protocol)
    run = {"fold": 2, "model": "main_reg", "seed": 0, "resources": {"max_hours": .1}}
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0}, "2026-11-29")
    ledger, _ = B.reserve(ledger, "prepared-job", purpose="training", run_key=F.run_key(run), gpu="T4", timeout_seconds=300)
    ledger, reservation = B.dispatch(ledger, "prepared-job")
    ledger_path = root / "results/phase7/modal_usage.json"
    write(ledger_path, ledger)
    job = {"schema_version": 1, "job_id": "prepared-job", "mode": "train", "gpu": "T4", "timeout_seconds": 300,
           "runs": [run], "reservation": reservation, "protocol_path": protocol_path,
           "protocol_sha256": D.M.file_hash(root / protocol_path),
           "inputs": {protocol_path: D.M.file_hash(root / protocol_path)}, "source_sha256": "0" * 64}
    job_path = root / "results/phase7/replication/jobs/prepared-job.json"
    write(job_path, job)
    directory, report_path = D.expected_paths(protocol, job, run)
    identity = {"fold": 2, "model": "main_reg", "seed": 0, "experiment_id": "replication",
                "protocol_sha256": F.digest(protocol), "mode": "production", "architecture": R.architecture("main_reg"),
                "data_identity": protocol["data"]["2"]["identity"], "data_files": {},
                "source_sha256": protocol["training"]["source_sha256"]}
    write(volume / directory / "identity.json", identity)
    receipts = []
    for index in range(4):
        relative = directory / f"ckpt-{index:06d}.pt"
        torch.save({"run_identity_sha256": F.digest(identity), "value": index}, volume / relative)
        receipts.append({"checkpoint_path": str(relative), "checkpoint_sha256": D.M.file_hash(volume / relative),
                         "identity_path": str(directory / "identity.json"),
                         "identity_sha256": D.M.file_hash(volume / directory / "identity.json"),
                         "status": "volume_commit_acknowledged"})
    report = {"fold": 2, "config": {"model": "main_reg", "seed": 0}, "identity": identity,
              "identity_sha256": F.digest(identity), "checkpoint_path": receipts[-1]["checkpoint_path"],
              "checkpoint_sha256": receipts[-1]["checkpoint_sha256"], "status": "budget_stopped",
              "stopped_by": "budget", "training_loop_hours": .1}
    write(volume / report_path, report)
    report |= {"report_path": str(report_path), "report_sha256": D.M.file_hash(volume / report_path)}
    outcome = {"schema_version": 1, "job_id": job["job_id"], "mode": "train", "status": "complete",
               "job_sha256": D.M.file_hash(job_path), "source_sha256": job["source_sha256"],
               "reservation": reservation, "reports": [report], "checkpoints": receipts, "runtime": {"elapsed_seconds": .1}}
    outcome_path = Path("results/phase7/modal_jobs/prepared-job.json")
    write(volume / outcome_path, outcome)
    manifest_path = root / "results/phase7/replication/run_manifest.json"
    write(manifest_path, {"protocol_sha256": F.digest(protocol), "runs": [run | {"required": True, "status": "running"}]})
    write(root / report_path, {"older_report": True})
    calls = []

    def execute(args, **kwargs):
        calls.append(args)
        if args[1] == "run":
            kwargs["stdout"].write("mock Modal job completed\n")
            return subprocess.CompletedProcess(args, 0)
        assert args[1:3] == ["volume", "get"] and args[-1] == "--force"
        source, target = volume / args[4].lstrip("/"), Path(args[5])
        if not source.is_file():
            raise subprocess.CalledProcessError(1, args, stderr="no such remote file")
        shutil.copyfile(source, target)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(D.subprocess, "run", execute)
    return {"root": root, "volume": volume, "job": job, "job_path": job_path, "ledger_path": ledger_path,
            "manifest_path": manifest_path, "outcome_path": outcome_path, "report_path": report_path,
            "outcome": outcome, "calls": calls, "write": write, "execute": execute}


def test_one_dispatch_downloads_latest_two_verifies_and_updates_budget_and_manifest(prepared):
    p = prepared
    result = D.dispatch(p["job_path"])
    assert result["status"] == "complete" and result["returncode"] == 0
    assert result["wall_seconds"] >= 0 and result["accounted_wall_seconds"] >= .1
    assert sum(args[1] == "run" for args in p["calls"]) == 1
    checkpoint_downloads = [args[4] for args in p["calls"] if args[1] == "volume" and args[4].endswith(".pt")]
    assert len(checkpoint_downloads) == 2
    assert {Path(path).name for path in checkpoint_downloads} == {"ckpt-000002.pt", "ckpt-000003.pt"}
    reservation = F.read_json(p["ledger_path"])["replication_budget"]["reservations"][0]
    assert reservation["status"] == "complete" and reservation["accounted_usd"] > 0
    entry = F.read_json(p["manifest_path"])["runs"][0]
    assert entry["status"] == "budget_stopped" and entry["training_loop_hours"] == .1
    assert entry["completed_jobs"] == ["prepared-job"]
    assert F.read_json(p["root"] / p["report_path"])["identity"] == p["outcome"]["reports"][0]["identity"]
    snapshot = p["root"] / p["outcome_path"].with_suffix("") / "fold2_main_reg_s0.report.json"
    assert snapshot.read_bytes() == (p["root"] / p["report_path"]).read_bytes()
    before = len(p["calls"])
    assert D.collect_result(p["job_path"]) == result
    assert len(p["calls"]) == before
    with pytest.raises(ValueError, match="exactly match"):
        D.dispatch(p["job_path"])
    assert len(p["calls"]) == before


@pytest.mark.parametrize("failure", ["no_outcome", "failed_outcome", "bad_report", "bad_checkpoint", "wrong_identity", "immutable_outcome"])
def test_collection_failure_keeps_full_running_reservation_and_original_report(prepared, failure):
    p = prepared
    if failure == "no_outcome":
        (p["volume"] / p["outcome_path"]).unlink()
    elif failure == "failed_outcome":
        p["outcome"]["status"] = "failed"
        p["write"](p["volume"] / p["outcome_path"], p["outcome"])
    elif failure == "bad_report":
        (p["volume"] / p["report_path"]).write_text("changed")
    elif failure == "bad_checkpoint":
        (p["volume"] / p["outcome"]["checkpoints"][-1]["checkpoint_path"]).write_bytes(b"truncated")
    elif failure == "wrong_identity":
        p["outcome"]["reports"][0]["identity"]["seed"] = 2
        p["write"](p["volume"] / p["outcome_path"], p["outcome"])
    else:
        p["write"](p["root"] / p["outcome_path"], {"different": "existing immutable outcome"})
    before_ledger, before_report = p["ledger_path"].read_bytes(), (p["root"] / p["report_path"]).read_bytes()
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        D.dispatch(p["job_path"])
    assert p["ledger_path"].read_bytes() == before_ledger
    assert (p["root"] / p["report_path"]).read_bytes() == before_report
    record = F.read_json(D.dispatch_record(p["job"]))
    assert record["status"] == "collection_failed" and record["returncode"] == 0
    before = len(p["calls"])
    with pytest.raises(FileExistsError):
        D.dispatch(p["job_path"])
    assert len(p["calls"]) == before


@pytest.mark.parametrize("returncode", [1, None])
def test_cli_error_or_missing_binary_always_records_walltime_and_never_releases_reservation(prepared, monkeypatch, returncode):
    p = prepared

    def fail(args, **kwargs):
        p["calls"].append(args)
        if returncode is None:
            raise FileNotFoundError("modal not installed")
        return subprocess.CompletedProcess(args, returncode)

    monkeypatch.setattr(D.subprocess, "run", fail)
    original = p["ledger_path"].read_bytes()
    with pytest.raises((RuntimeError, FileNotFoundError)):
        D.dispatch(p["job_path"])
    record = F.read_json(D.dispatch_record(p["job"]))
    assert record["wall_seconds"] >= 0 and record["returncode"] == returncode
    assert record["status"] == "cli_failed" and len(p["calls"]) == 1
    assert p["ledger_path"].read_bytes() == original


def test_detached_reservation_is_rejected_before_any_cli_call(prepared):
    p = prepared
    ledger = F.read_json(p["ledger_path"])
    ledger["replication_budget"]["reservations"][0]["status"] = "reserved"
    p["write"](p["ledger_path"], ledger)
    with pytest.raises(ValueError, match="exactly match"):
        D.dispatch(p["job_path"])
    assert not p["calls"] and not D.dispatch_record(p["job"]).exists()


def test_latest_two_include_a_resumed_input_when_this_job_published_only_one(prepared):
    p = prepared
    old = p["outcome"]["checkpoints"][-2]
    p["job"]["inputs"].update({old["checkpoint_path"]: old["checkpoint_sha256"],
                                old["identity_path"]: old["identity_sha256"]})
    p["outcome"]["checkpoints"] = p["outcome"]["checkpoints"][-1:]
    directory = Path(old["checkpoint_path"]).parent
    receipts = D.checkpoint_receipts(p["job"], p["outcome"], {directory})[directory]
    assert [Path(r["checkpoint_path"]).name for r in receipts] == ["ckpt-000002.pt", "ckpt-000003.pt"]
