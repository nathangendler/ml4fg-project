import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import torch

from ml4fg import final_budget as B, final_eval as F, final_runs as R

SPEC = importlib.util.spec_from_file_location("replication_queue", Path(__file__).resolve().parents[1] / "scripts/replication_queue.py")
Q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Q)


@pytest.fixture
def planned(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(Q, "ROOT", root)
    monkeypatch.setattr(Q.M, "source_hash", lambda root: "0" * 64)
    monkeypatch.setattr(Q.R, "check_protocol", lambda protocol: None)

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True))

    data_path = "data/processed/pbmc/folds/fold2/fold.json"
    write(root / data_path, {"test": "fixture"})
    protocol = {"experiment_id": "replication", "status": "frozen",
                "training": {"patience": 10, "max_passes": 50, "source_sha256": {"train.py": "fixture"}},
                "data": {"2": {"identity": {"fold": 2, "n_train_units": 191, "n_train_regions": 84473},
                                "files": {data_path: Q.M.file_hash(root / data_path)}}}}
    protocol_path = "results/phase7/replication/protocol.json"
    write(root / protocol_path, protocol)
    run = {"fold": 2, "model": "main_reg", "seed": 0}
    manifest_path = "results/phase7/replication/run_manifest.json"
    write(root / manifest_path, {"protocol_sha256": F.digest(protocol),
                                "runs": [run | R.run_paths(protocol, run) | {"required": True, "status": "planned"}]})
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0}, "2026-11-29")
    jobs = [run | {"job_id": f"fixed-{i}", "gpu": "T4", "timeout_seconds": 300, "max_hours": hours}
            for i, hours in enumerate((.1, .2))]
    for spec in jobs:
        ledger, _ = B.reserve(ledger, spec["job_id"], purpose="training", run_key=F.run_key(run), gpu="T4", timeout_seconds=300)
    ledger_path = root / "results/phase7/modal_usage.json"
    write(ledger_path, ledger)
    plan = {"schema_version": 1, "experiment_id": "replication", "protocol_path": protocol_path,
            "protocol_sha256": Q.M.file_hash(root / protocol_path), "manifest_path": manifest_path,
            "manifest_sha256": Q.M.file_hash(root / manifest_path), "source_sha256": "0" * 64,
            "run_caps_hours": {F.run_key(run): .2}, "jobs": jobs}
    plan_path = root / "results/phase7/replication/job_plan.json"
    write(plan_path, plan)
    calls, dispatched = [], []
    options = {"stop": "budget", "hours": None, "fail": None}

    def execute(args, **kwargs):
        calls.append(args)
        if args[1:3] == ["volume", "put"]:
            assert args[-1] == "--force"
            assert Path(args[4]).is_file()
            if options["fail"] == "upload":
                raise subprocess.CalledProcessError(1, args)
            return subprocess.CompletedProcess(args, 0)
        assert args[1] == "-I" and args[2].endswith("replication_dispatch.py")
        job_path = Path(args[4])
        job = F.read_json(job_path)
        Q.M.validate_dispatch(job, F.read_json(ledger_path))
        dispatched.append(job)
        if options["fail"] == "dispatch":
            raise subprocess.CalledProcessError(1, args)
        spec = job["runs"][0]
        identity = {"schema_version": 1, "experiment_id": "replication", "dataset": "pbmc", **run,
                    "protocol_sha256": F.digest(protocol), "data_identity": protocol["data"]["2"]["identity"],
                    "data_files": protocol["data"]["2"]["files"], "source_sha256": protocol["training"]["source_sha256"],
                    "architecture": R.architecture(run["model"]), "mode": "production"}
        paths = R.run_paths(protocol, run)
        directory = Path(paths["checkpoint_dir"])
        write(root / directory / "identity.json", identity)
        hours = options["hours"] or spec["resources"]["max_hours"] + .01
        receipts = []
        for index in range(2):
            relative = directory / f"ckpt-{2 * len(dispatched) + index:06d}.pt"
            torch.save({"run_identity_sha256": F.digest(identity), "hours": hours, "bad": 10 if options["stop"] == "patience" else 0,
                        "step": 1}, root / relative)
            receipts.append({"checkpoint_path": str(relative), "checkpoint_sha256": Q.M.file_hash(root / relative),
                             "identity_path": str(directory / "identity.json"), "identity_sha256": Q.M.file_hash(root / directory / "identity.json"),
                             "status": "volume_commit_acknowledged"})
        report = {"fold": run["fold"], "config": {"model": run["model"], "seed": run["seed"]},
                  "status": "complete" if options["stop"] != "budget" else "budget_stopped", "stopped_by": options["stop"],
                  "training_loop_hours": hours, "identity": identity, "identity_sha256": F.digest(identity),
                  "checkpoint_path": receipts[-1]["checkpoint_path"], "checkpoint_sha256": receipts[-1]["checkpoint_sha256"]}
        write(root / paths["report_path"], report)
        report |= {"report_path": paths["report_path"], "report_sha256": Q.M.file_hash(root / paths["report_path"])}
        outcome_path = f"results/phase7/modal_jobs/{job['job_id']}.json"
        write(root / outcome_path, {"status": "complete", "job_sha256": Q.M.file_hash(job_path), "reports": [report], "checkpoints": receipts})
        record_path = root / "data/recovery_reports" / f"{job['job_id']}.dispatch.json"
        write(record_path, {"status": "complete", "job_path": str(job_path.relative_to(root)), "job_sha256": Q.M.file_hash(job_path),
                            "outcome_path": outcome_path, "outcome_sha256": Q.M.file_hash(root / outcome_path)})
        manifest = F.read_json(root / manifest_path)
        manifest["runs"][0].update({key: report[key] for key in ("status", "stopped_by", "training_loop_hours", "checkpoint_path",
                                                               "checkpoint_sha256", "report_path", "report_sha256")})
        manifest["runs"][0].setdefault("completed_jobs", []).append(job["job_id"])
        write(root / manifest_path, manifest)
        write(ledger_path, B.finish(F.read_json(ledger_path), job["job_id"], status="complete", dispatch_wall_seconds=1))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(Q.subprocess, "run", execute)
    return {"root": root, "plan": plan, "plan_path": plan_path, "protocol": protocol, "ledger_path": ledger_path,
            "manifest_path": root / manifest_path, "calls": calls, "dispatched": dispatched, "options": options, "write": write}


def test_fixed_budget_chunks_resume_latest_two_without_repeating_or_uploading_data(planned):
    p = planned
    result = Q.execute(p["plan_path"], modal_command="fake-modal")
    assert result["status"] == "complete" and result["next_index"] == 2
    assert [job["job_id"] for job in p["dispatched"]] == ["fixed-0", "fixed-1"]
    first, second = p["dispatched"]
    assert not first["runs"][0]["resume"] and second["runs"][0]["resume"]
    assert len([path for path in second["inputs"] if path.endswith(".pt")]) == 2
    uploads = [args[5] for args in p["calls"] if args[1:3] == ["volume", "put"]]
    assert not any(path.startswith("/data/processed/pbmc/") for path in uploads)
    assert len([path for path in uploads if path.endswith(".pt")]) == 2
    before = len(p["calls"])
    assert Q.execute(p["plan_path"]) == result
    assert len(p["calls"]) == before


@pytest.mark.parametrize("stop,hours,reason", [("patience", .04, "patience"), ("budget", .21, "cumulative_cap_already_reached")])
def test_completed_or_already_reached_chunk_is_cancelled_without_compute(planned, stop, hours, reason):
    p = planned
    p["options"].update(stop=stop, hours=hours)
    result = Q.execute(p["plan_path"])
    assert len(p["dispatched"]) == 1
    assert result["events"][1]["status"] == "cancelled" and result["events"][1]["reason"] == reason
    reservation = F.read_json(p["ledger_path"])["replication_budget"]["reservations"][1]
    assert reservation["status"] == "cancelled" and reservation["accounted_usd"] == 0


@pytest.mark.parametrize("failure", ["upload", "dispatch"])
def test_first_failure_retains_liability_and_never_relaunches(planned, failure):
    p = planned
    p["options"]["fail"] = failure
    with pytest.raises(subprocess.CalledProcessError):
        Q.execute(p["plan_path"])
    reservations = F.read_json(p["ledger_path"])["replication_budget"]["reservations"]
    assert [r["status"] for r in reservations] == ["running", "reserved"]
    before = len(p["calls"])
    with pytest.raises(ValueError, match="no automatic retry"):
        Q.execute(p["plan_path"])
    assert len(p["calls"]) == before


@pytest.mark.parametrize("mutation", ["missing_reservation", "source", "manifest", "caps", "not_increasing", "protocol_cap"])
def test_invalid_fixed_plan_is_rejected_before_paid_cli(planned, mutation, monkeypatch):
    p = planned
    if mutation == "missing_reservation":
        ledger = F.read_json(p["ledger_path"])
        ledger["replication_budget"]["reservations"].pop()
        p["write"](p["ledger_path"], ledger)
    elif mutation == "source":
        monkeypatch.setattr(Q.M, "source_hash", lambda root: "1" * 64)
    elif mutation == "manifest":
        p["manifest_path"].write_text("changed")
    elif mutation == "caps":
        p["plan"]["run_caps_hours"]["fold2/main_reg/seed0"] = .3
    elif mutation == "not_increasing":
        p["plan"]["jobs"][0]["max_hours"] = .2
    else:
        p["protocol"]["training"]["run_caps_hours"] = {"fold2/main_reg/seed0": .1}
        p["write"](p["root"] / p["plan"]["protocol_path"], p["protocol"])
        p["plan"]["protocol_sha256"] = Q.M.file_hash(p["root"] / p["plan"]["protocol_path"])
        manifest = F.read_json(p["manifest_path"])
        manifest["protocol_sha256"] = F.digest(p["protocol"])
        p["write"](p["manifest_path"], manifest)
        p["plan"]["manifest_sha256"] = Q.M.file_hash(p["manifest_path"])
    p["write"](p["plan_path"], p["plan"])
    with pytest.raises(ValueError):
        Q.execute(p["plan_path"])
    assert not p["calls"]


def test_unrecorded_checkpoint_is_not_silently_adopted(planned):
    p = planned
    run = p["plan"]["jobs"][0]
    directory = p["root"] / R.run_paths(p["protocol"], run)["checkpoint_dir"]
    directory.mkdir(parents=True)
    (directory / "ckpt-000001.pt").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="Unrecorded"):
        Q.execute(p["plan_path"])
    assert not p["calls"]


def test_corrupted_downloaded_checkpoint_blocks_next_reserved_chunk(planned, monkeypatch):
    p = planned
    original = Q.subprocess.run

    def corrupt_after_dispatch(args, **kwargs):
        result = original(args, **kwargs)
        if args[1] == "-I":
            entry = F.read_json(p["manifest_path"])["runs"][0]
            (p["root"] / entry["checkpoint_path"]).write_bytes(b"corrupted after download")
        return result

    monkeypatch.setattr(Q.subprocess, "run", corrupt_after_dispatch)
    with pytest.raises(ValueError, match="Frozen file changed"):
        Q.execute(p["plan_path"])
    assert len(p["dispatched"]) == 1
    reservations = F.read_json(p["ledger_path"])["replication_budget"]["reservations"]
    assert [r["status"] for r in reservations] == ["complete", "reserved"]
