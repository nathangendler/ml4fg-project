"""Recovery guards use synthetic evidence and never invoke Modal or inference."""
import copy
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ml4fg import final_budget as B, final_eval as F, final_runs as R


SPEC = importlib.util.spec_from_file_location(
    "replication_resume_finalization",
    Path(__file__).resolve().parents[1] / "scripts/replication_resume_finalization.py",
)
Z = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Z)


@pytest.fixture
def failed_bundle():
    ledger = B.initialize(
        {"budget_usd": 30, "budget_applies_across_months": True,
         "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0},
        "2026-12-01",
    )
    reservations = []
    for fold in (2, 3):
        for model in R.PRIMARY:
            run = {"fold": fold, "model": model, "seed": 0}
            job_id = f"replication-infer-f{fold}-{model}-s0-20261130"
            ledger, reservation = B.reserve(
                ledger, job_id, purpose="inference", run_key=F.run_key(run),
                gpu="T4", timeout_seconds=900,
            )
            reservations.append(reservation)
    first = reservations[0]
    ledger, running = B.dispatch(ledger, first["job_id"])
    record = {
        "job_id": first["job_id"], "run": first["run_key"],
        "reservation": running, "status": "running", "returncode": 1,
        "app_id": "ap-FailedFixture", "dispatch_wall_seconds": 360,
        "selection_sha256": "a" * 64, "source_sha256": "b" * 64,
        "checkpoint_sha256": "c" * 64, "data_identity": {"fold": 2},
    }
    journal = {
        "status": "failed", "inference_jobs": [record],
        "reservations": reservations,
    }
    return {
        "journal": journal, "ledger": ledger, "record": record,
        "failed_id": first["job_id"], "retry_id": first["job_id"] + "-retry1",
    }


def history(bundle):
    return Z.validate_history(
        bundle["journal"], bundle["ledger"], bundle["failed_id"], bundle["retry_id"],
    )


def test_history_requires_exact_failed_first_call_and_five_untouched_reservations(failed_bundle):
    before = copy.deepcopy(failed_bundle)
    failed, remaining = history(failed_bundle)
    assert failed == failed_bundle["record"]
    assert remaining == failed_bundle["journal"]["reservations"][1:]
    assert len({item["job_id"] for item in remaining}) == 5
    assert all(item["status"] == "reserved" for item in remaining)
    assert failed_bundle == before


@pytest.mark.parametrize("invalid", [
    "successful_journal", "extra_attempt", "wrong_first_run", "missing_remaining",
    "duplicate_remaining", "remaining_dispatched", "reservation_changed",
    "first_reservation_changed", "retry_collision",
])
def test_history_rejects_ambiguous_or_previously_used_work(failed_bundle, invalid):
    p = failed_bundle
    entries = p["ledger"]["replication_budget"]["reservations"]
    if invalid == "successful_journal":
        p["journal"]["status"] = "complete"
    elif invalid == "extra_attempt":
        p["journal"]["inference_jobs"].append(copy.deepcopy(p["record"]))
    elif invalid == "wrong_first_run":
        p["record"]["run"] = "fold3/main_reg/seed0"
    elif invalid == "missing_remaining":
        entries.pop()
    elif invalid == "duplicate_remaining":
        entries.append(copy.deepcopy(entries[-1]))
    elif invalid == "remaining_dispatched":
        entries[1]["status"] = "running"
    elif invalid == "reservation_changed":
        entries[1]["reserved_usd"] += .01
    elif invalid == "first_reservation_changed":
        p["journal"]["reservations"][0]["reserved_usd"] += .01
    else:
        p["retry_id"] = entries[-1]["job_id"]
    with pytest.raises(ValueError):
        history(p)


def test_retry_retains_full_failed_liability_and_only_adds_one_reserved_call(failed_bundle):
    p = failed_bundle
    before = copy.deepcopy(p["ledger"])
    ledger, retry = Z.admit_retry(p["ledger"], p["record"], p["retry_id"])
    entries = ledger["replication_budget"]["reservations"]
    old_entries = before["replication_budget"]["reservations"]
    assert p["ledger"] == before
    assert len(entries) == len(old_entries) + 1
    assert entries[0]["status"] == "failed"
    assert entries[0]["accounted_usd"] == old_entries[0]["reserved_usd"]
    assert entries[0]["dispatch_wall_seconds"] is None
    assert entries[1:-1] == old_entries[1:]
    assert retry == entries[-1]
    assert retry["job_id"] == p["retry_id"]
    assert retry["status"] == "reserved"
    B.validate_reservation(retry, gpu="T4", timeout_seconds=900, run_key=p["record"]["run"])
    assert B.accounting(ledger)["running_workers"] == 0
    assert B.accounting(ledger)["accounted_usd"] == pytest.approx(
        B.accounting(before)["accounted_usd"] + retry["reserved_usd"],
    )
    with pytest.raises(ValueError):
        Z.admit_retry(ledger, p["record"], p["retry_id"])


@pytest.fixture
def stopped_proof(failed_bundle):
    now = datetime(2026, 12, 1, 1, 30, tzinfo=timezone.utc)
    proof = {
        "checked_at_utc": (now - timedelta(seconds=30)).isoformat(),
        "app_id": failed_bundle["record"]["app_id"], "state": "stopped",
        "active_project_apps": [],
        "remote_files": {"predictions": False, "metadata": False, "validation_replay": False},
    }
    return proof, now


def test_stopped_proof_is_fresh_complete_and_read_only(failed_bundle, stopped_proof):
    proof, now = stopped_proof
    before = copy.deepcopy(proof)
    Z.validate_stopped_proof(proof, failed_bundle["record"], now=now)
    assert proof == before


@pytest.mark.parametrize("invalid", [
    "wrong_app", "running", "other_active_app", "stale", "future", "naive_time",
    "missing_file", "remote_predictions", "remote_metadata", "remote_validation_replay",
])
def test_retry_requires_fresh_stopped_app_and_all_three_remote_outputs_absent(
        failed_bundle, stopped_proof, invalid):
    proof, now = stopped_proof
    if invalid == "wrong_app":
        proof["app_id"] = "ap-Unrelated"
    elif invalid == "running":
        proof["state"] = "running"
    elif invalid == "other_active_app":
        proof["active_project_apps"] = ["ap-OtherWorker"]
    elif invalid == "stale":
        proof["checked_at_utc"] = (now - timedelta(seconds=900)).isoformat()
    elif invalid == "future":
        proof["checked_at_utc"] = (now + timedelta(seconds=1)).isoformat()
    elif invalid == "naive_time":
        proof["checked_at_utc"] = now.replace(tzinfo=None).isoformat()
    elif invalid == "missing_file":
        proof["remote_files"].pop("metadata")
    else:
        proof["remote_files"][invalid.removeprefix("remote_")] = True
    with pytest.raises(ValueError):
        Z.validate_stopped_proof(proof, failed_bundle["record"], now=now)


def test_check_mode_only_reports_pure_admission(failed_bundle, tmp_path, monkeypatch, capsys):
    p = failed_bundle
    updated, retry = Z.admit_retry(p["ledger"], p["record"], p["retry_id"])
    context = {
        "plan_sha256": "d" * 64, "reserved_retry": retry,
        "remaining": p["journal"]["reservations"][1:], "updated_ledger": updated,
    }
    plan = tmp_path / "plan.json"
    plan.write_text('{"fixture": true}\n')
    before = {item: item.read_bytes() for item in tmp_path.rglob("*") if item.is_file()}
    calls = []

    def check(candidate):
        calls.append(candidate)
        return context

    def forbidden(*args, **kwargs):
        pytest.fail("--check attempted a mutating or remote operation")

    monkeypatch.setattr(Z, "check_plan", check)
    monkeypatch.setattr(Z, "execute", forbidden)
    monkeypatch.setattr(Z, "archive_originals", forbidden)
    monkeypatch.setattr(Z.R, "atomic_json", forbidden)
    monkeypatch.setattr(Z.subprocess, "run", forbidden)
    monkeypatch.setattr(Z.B, "dispatch", forbidden)
    assert Z.main(["--recovery-plan", str(plan), "--check"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert calls == [str(plan)]
    assert result["status"] == "ready"
    assert result["remaining_original_jobs"] == 5
    assert result["retry_job_id"] == p["retry_id"]
    assert result["accounting"]["running_workers"] == 0
    assert {item: item.read_bytes() for item in tmp_path.rglob("*") if item.is_file()} == before


def test_check_plan_rejects_changed_admitted_file_before_state_or_remote_work(tmp_path, monkeypatch):
    monkeypatch.setattr(Z, "ROOT", tmp_path)
    monkeypatch.setattr(Z.Z, "ROOT", tmp_path)
    area = tmp_path / "results/phase7/pbmc-replication/recoveries/hash-fixture"
    area.mkdir(parents=True)
    original = tmp_path / "frozen-input.json"
    original.write_text('{"state": "admitted"}\n')
    plan = {
        "schema_version": 1, "status": "admitted", "recovery_id": "hash-fixture",
        "files": {"frozen-input.json": F.sha256(original)},
    }
    plan_path = area / "plan.json"
    plan_path.write_text(json.dumps(plan))
    original.write_text('{"state": "changed"}\n')
    before = {item: item.read_bytes() for item in tmp_path.rglob("*") if item.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("Changed admitted input reached state reconciliation or remote work")

    monkeypatch.setattr(Z, "validate_history", forbidden)
    monkeypatch.setattr(Z.subprocess, "run", forbidden)
    with pytest.raises(ValueError, match="Frozen file changed"):
        Z.check_plan(plan_path)
    assert {item: item.read_bytes() for item in tmp_path.rglob("*") if item.is_file()} == before


def test_original_evidence_and_plan_are_archived_byte_for_byte_once(tmp_path, monkeypatch):
    monkeypatch.setattr(Z, "ROOT", tmp_path)
    monkeypatch.setattr(Z.Z, "ROOT", tmp_path)
    area = tmp_path / "results/phase7/pbmc-replication/recoveries/archive-fixture"
    area.mkdir(parents=True)
    files = {}
    for name, content in {
        "results/phase7/modal_usage.json": b'{"outstanding": "failed-worker"}\n',
        "data/recovery_reports/failed.log": b"original failure\n",
    }.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        files[name] = F.sha256(target)
    plan_path = area / "plan.json"
    plan = {"files": files}
    plan_path.write_text(json.dumps(plan, sort_keys=True))
    ctx = {
        "area": area, "plan": plan, "plan_path": plan_path,
        "plan_sha256": F.sha256(plan_path),
    }
    originals = {name: (tmp_path / name).read_bytes() for name in files}
    originals[str(plan_path.relative_to(tmp_path))] = plan_path.read_bytes()
    receipts = Z.archive_originals(ctx)
    assert set(receipts) == set(originals)
    for name, content in originals.items():
        assert (tmp_path / name).read_bytes() == content
        archived = tmp_path / receipts[name]["path"]
        assert archived.read_bytes() == content
        assert F.sha256(archived) == receipts[name]["sha256"]
    with pytest.raises(FileExistsError):
        Z.archive_originals(ctx)
