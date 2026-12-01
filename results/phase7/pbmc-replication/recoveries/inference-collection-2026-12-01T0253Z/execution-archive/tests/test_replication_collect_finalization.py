"""Collecting completed outputs must not repeat inference or erase failed history."""
import copy
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ml4fg import final_budget as B, final_eval as F, final_runs as R


SPEC = importlib.util.spec_from_file_location(
    "replication_collect_finalization",
    Path(__file__).resolve().parents[1] / "scripts/replication_collect_finalization.py",
)
Z = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Z)


@pytest.fixture
def collection_bundle():
    ledger = B.initialize(
        {"budget_usd": 30, "budget_applies_across_months": True,
         "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0},
        "2026-12-01",
    )
    reservations = []
    for fold in (2, 3):
        for model in R.PRIMARY:
            run = {"fold": fold, "model": model, "seed": 0}
            ledger, reservation = B.reserve(
                ledger, f"replication-infer-f{fold}-{model}-s0-20261130",
                purpose="inference", run_key=F.run_key(run), gpu="T4", timeout_seconds=900,
            )
            reservations.append(reservation)
    first = reservations[0]
    ledger, original_running = B.dispatch(ledger, first["job_id"])
    original = {
        "job_id": first["job_id"], "run": first["run_key"], "reservation": original_running,
        "status": "running", "returncode": 1, "app_id": "ap-OriginalFixture",
        "dispatch_wall_seconds": 360, "log_path": "data/recovery_reports/original.log",
        "selection_sha256": "a" * 64, "source_sha256": "b" * 64,
        "checkpoint_sha256": "c" * 64, "data_identity": {"fold": 2},
    }
    ledger = B.finish(ledger, first["job_id"], status="failed", app_id=original["app_id"])
    collected_id = first["job_id"] + "-recovery1"
    ledger, retry = B.reserve(
        ledger, collected_id, purpose="inference", run_key=first["run_key"],
        gpu="T4", timeout_seconds=900,
    )
    ledger, retry_running = B.dispatch(ledger, collected_id)
    record = original | {
        "job_id": collected_id, "reservation": retry_running, "app_id": "ap-CompletedFixture",
        "dispatch_wall_seconds": 618, "log_path": "data/recovery_reports/retry.log",
    }
    journal = {
        "status": "failed", "inference_jobs": [record],
        "reservations": [retry, *reservations[1:]],
        "failed_inference_attempts": [{
            "record": original, "terminal_ledger_status": "failed",
            "original_finalization": {"path": "archive/original.json", "sha256": "d" * 64},
        }],
    }
    return {"journal": journal, "ledger": ledger, "record": record, "collected_id": collected_id}


def history(bundle):
    return Z.validate_history(bundle["journal"], bundle["ledger"], bundle["collected_id"])


def test_history_keeps_prior_failed_attempt_and_exact_five_unstarted_jobs(collection_bundle):
    before = copy.deepcopy(collection_bundle)
    record, remaining = history(collection_bundle)
    assert record == collection_bundle["record"]
    assert remaining == collection_bundle["journal"]["reservations"][1:]
    assert len(remaining) == 5
    assert collection_bundle == before


@pytest.mark.parametrize("invalid", [
    "wrong_job", "wrong_run", "extra_attempt", "missing_previous_failure",
    "previous_failure_erased", "remaining_changed", "remaining_running",
    "missing_remaining", "duplicate_remaining", "first_reservation_changed",
])
def test_collection_rejects_changed_history_or_ambiguous_remaining_work(collection_bundle, invalid):
    p = collection_bundle
    entries = p["ledger"]["replication_budget"]["reservations"]
    if invalid == "wrong_job":
        p["collected_id"] = "unrelated-job"
    elif invalid == "wrong_run":
        p["record"]["run"] = "fold3/main_reg/seed0"
    elif invalid == "extra_attempt":
        p["journal"]["inference_jobs"].append(copy.deepcopy(p["record"]))
    elif invalid == "missing_previous_failure":
        p["journal"]["failed_inference_attempts"] = []
    elif invalid == "previous_failure_erased":
        entries[0]["accounted_usd"] = 0
    elif invalid == "remaining_changed":
        entries[1]["reserved_usd"] += .01
    elif invalid == "remaining_running":
        entries[1]["status"] = "running"
    elif invalid == "missing_remaining":
        entries.pop(1)
    elif invalid == "duplicate_remaining":
        entries.append(copy.deepcopy(entries[1]))
    else:
        p["journal"]["reservations"][0]["reserved_usd"] += .01
    with pytest.raises(ValueError):
        history(p)


@pytest.fixture
def stopped_proof(collection_bundle):
    now = datetime(2026, 12, 1, 3, tzinfo=timezone.utc)
    proof = {
        "checked_at_utc": (now - timedelta(seconds=30)).isoformat(),
        "app_id": collection_bundle["record"]["app_id"], "state": "stopped",
        "active_project_apps": [],
        "remote_files": {"predictions": True, "metadata": True, "validation_replay": True},
    }
    return proof, now


def test_collection_requires_fresh_stopped_app_with_all_three_outputs(collection_bundle, stopped_proof):
    proof, now = stopped_proof
    before = copy.deepcopy(proof)
    Z.validate_stopped_proof(proof, collection_bundle["record"], now=now)
    assert proof == before


@pytest.mark.parametrize("invalid", [
    "wrong_app", "running", "active_worker", "stale", "future", "naive_time",
    "missing_predictions", "missing_metadata", "missing_validation_replay", "incomplete_listing",
])
def test_collection_rejects_absent_outputs_or_stale_remote_evidence(collection_bundle, stopped_proof, invalid):
    proof, now = stopped_proof
    if invalid == "wrong_app":
        proof["app_id"] = "ap-Unrelated"
    elif invalid == "running":
        proof["state"] = "running"
    elif invalid == "active_worker":
        proof["active_project_apps"] = ["ap-OtherWorker"]
    elif invalid == "stale":
        proof["checked_at_utc"] = (now - timedelta(seconds=900)).isoformat()
    elif invalid == "future":
        proof["checked_at_utc"] = (now + timedelta(seconds=1)).isoformat()
    elif invalid == "naive_time":
        proof["checked_at_utc"] = now.replace(tzinfo=None).isoformat()
    elif invalid == "incomplete_listing":
        proof["remote_files"].pop("metadata")
    else:
        proof["remote_files"][invalid.removeprefix("missing_")] = False
    with pytest.raises(ValueError):
        Z.validate_stopped_proof(proof, collection_bundle["record"], now=now)


def test_collecting_closes_existing_reservation_at_full_cost_without_new_paid_work(collection_bundle, monkeypatch):
    p = collection_bundle
    before = copy.deepcopy(p["ledger"])

    def forbidden(*args, **kwargs):
        pytest.fail("Collection attempted to reserve or dispatch another paid call")

    monkeypatch.setattr(B, "reserve", forbidden)
    monkeypatch.setattr(B, "dispatch", forbidden)
    updated = Z.reconcile_collected_ledger(p["ledger"], p["record"])
    old_entries = before["replication_budget"]["reservations"]
    new_entries = updated["replication_budget"]["reservations"]
    assert p["ledger"] == before
    assert len(new_entries) == len(old_entries)
    assert new_entries[:-1] == old_entries[:-1]
    assert new_entries[-1]["job_id"] == p["collected_id"]
    assert new_entries[-1]["status"] == "complete"
    assert new_entries[-1]["accounted_usd"] == old_entries[-1]["reserved_usd"]
    assert new_entries[-1]["dispatch_wall_seconds"] is None
    assert new_entries[-1]["app_id"] == p["record"]["app_id"]
    assert B.accounting(updated)["accounted_usd"] == B.accounting(before)["accounted_usd"]
    assert B.accounting(updated)["running_workers"] == 0
    with pytest.raises(ValueError):
        Z.reconcile_collected_ledger(updated, p["record"])


@pytest.fixture
def verified_outputs():
    hashes = {"predictions": "1" * 64, "metadata": "2" * 64, "validation_replay": "3" * 64}
    return {
        "hashes": hashes,
        "artifacts": {name: {"path": f"results/collected/{name}", "sha256": digest}
                      for name, digest in hashes.items()},
        "runtime": {"device": "cuda", "gpu": "Tesla T4", "elapsed_seconds": 600},
        "validation_replay": {"status": "pass", "float32_bce": .24},
    }


def test_collection_receipt_preserves_cli_failure_and_attaches_verified_artifacts(collection_bundle, verified_outputs):
    record = collection_bundle["record"]
    recovery = {"path": "results/recovery/execution-admission.json", "sha256": "e" * 64}
    before = copy.deepcopy((record, verified_outputs, recovery))
    collected = Z.collect_record(record, verified_outputs, recovery)
    assert (record, verified_outputs, recovery) == before
    assert collected["status"] == "complete"
    assert collected["returncode"] == 1
    assert collected["cli_status"] == "failed_deserialization"
    assert collected["collection_status"] == "verified_existing_outputs"
    assert collected["inference_repeated"] is False
    for key in ("job_id", "run", "app_id", "log_path", "reservation", "dispatch_wall_seconds"):
        assert collected[key] == record[key]
    assert collected["artifacts"] == verified_outputs["artifacts"]
    assert collected["runtime"] == verified_outputs["runtime"]
    assert collected["validation_replay"] == verified_outputs["validation_replay"]
    assert collected["collection_recovery"] == recovery
    collected["reservation"]["status"] = "modified-copy"
    assert record["reservation"]["status"] == "running"


@pytest.mark.parametrize("invalid", ["partial", "hash_mismatch"])
def test_collection_receipt_rejects_partial_or_inconsistent_artifacts(collection_bundle, verified_outputs, invalid):
    if invalid == "partial":
        verified_outputs["artifacts"].pop("metadata")
    else:
        verified_outputs["artifacts"]["metadata"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="partial|inconsistent"):
        Z.collect_record(collection_bundle["record"], verified_outputs, {})


def write_json(target, value):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def admitted_plan(collection_bundle, tmp_path, monkeypatch):
    """Real hash-bound files and budget; only expensive scientific audits are stubbed."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(Z, "ROOT", root)
    monkeypatch.setattr(Z.Z, "ROOT", root)
    monkeypatch.setattr(Z.A, "ROOT", root)
    monkeypatch.setattr(Z, "__file__", str(root / "scripts/replication_collect_finalization.py"))
    monkeypatch.setattr(Z.Z, "check_drivers", lambda journal: None)
    monkeypatch.setattr(Z.Z, "queue_state", lambda *args: (
        root / "queue.json", {"status": "complete", "next_index": 1, "events": [{}]},
    ))
    monkeypatch.setattr(Z.Z.I, "source_hash", lambda root: "b" * 64)
    monkeypatch.setattr(Z.Z.I, "selected_run", lambda selection, number, model, seed: next(
        run for run in selection["runs"]
        if (run["fold"], run["model"], run["seed"]) == (number, model, seed)
    ))
    p = collection_bundle
    journal = p["journal"]
    area = root / "results/phase7/pbmc-replication/recoveries/collect-fixture"
    area.mkdir(parents=True)
    selection_name = "results/final/experiments/fixture/snapshots/frozen/model_selection.json"
    selection = {"runs": [
        {"fold": fold, "model": model, "seed": 0, "checkpoint_sha256": "c" * 64,
         "data_identity": {"fold": fold}}
        for fold in (1, 2, 3) for model in R.PRIMARY
    ]}
    write_json(root / selection_name, selection)
    selection_hash = F.sha256(root / selection_name)
    p["record"]["selection_sha256"] = selection_hash
    journal["failed_inference_attempts"][0]["record"]["selection_sha256"] = selection_hash
    previous_name = "results/previous/execution-admission.json"
    write_json(root / previous_name, {"earlier_recovery": True})
    write_json(root / "results/previous/status.json", {"status": "failed_requires_reconciliation"})
    journal.update(
        recovery={"path": previous_name, "sha256": F.sha256(root / previous_name)},
        selection_path=selection_name, selection_sha256=selection_hash,
        reused_predictions={"status": "complete", "inference_performed": False,
                            "scoring_performed": False, "reused_runs": [f"fold1/{model}/seed0" for model in R.PRIMARY]},
        volumes=[{"name": name, "cleanup_status": "retained", "ownership_evidence": "fixture creation"}
                 for name in (Z.Z.I.VOLUME_NAME, Z.Z.Q.M.VOLUME_NAME)],
    )
    client = root / "bin/modal"
    client.parent.mkdir()
    client.write_text("#!/bin/sh\nexit 0\n")
    client.chmod(0o755)
    monkeypatch.setenv("ML4FG_MODAL_CLI", str(client))
    plan = {
        "schema_version": 1, "status": "admitted", "recovery_id": "collect-fixture",
        "collected_job_id": p["collected_id"],
        "finalization_path": "results/phase7/pbmc-replication/finalization.json",
        "job_plan_path": "results/phase7/pbmc-replication/job_plan.json",
        "ledger_path": "results/phase7/modal_usage.json", "selection_path": selection_name,
        "modal_wrapper_path": "scripts/modal_detached.sh", "stopped_proof_path": "evidence/stopped.json",
        "pricing_path": "evidence/pricing.json", "client_manifest_path": "evidence/client.json",
        "client_executable": str(client), "client_executable_sha256": F.sha256(client),
    }
    job_plan = {"jobs": [{}], "protocol_path": "protocol.json"}
    write_json(root / plan["job_plan_path"], job_plan)
    journal["plan_sha256"] = F.sha256(root / plan["job_plan_path"])
    write_json(root / plan["finalization_path"], journal)
    write_json(root / plan["ledger_path"], p["ledger"])
    write_json(root / plan["stopped_proof_path"], {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "app_id": p["record"]["app_id"],
        "state": "stopped", "active_project_apps": [],
        "remote_files": dict.fromkeys(("predictions", "metadata", "validation_replay"), True),
    })
    write_json(root / plan["pricing_path"], {
        "verified_date": datetime.now(timezone.utc).date().isoformat(),
        "t4_rate": B.GPU_RATES["T4"], "cpu_rate": B.CPU_RATE, "memory_rate": B.RAM_RATE,
    })
    write_json(root / plan["client_manifest_path"], {"isolated_client": True})
    for name in ("scripts/replication_collect_finalization.py", "scripts/replication_resume_finalization.py",
                 plan["modal_wrapper_path"], p["record"]["log_path"]):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("immutable fixture\n")
    (root / p["record"]["log_path"]).write_text(
        "ModuleNotFoundError: No module named 'torch'\nDeserializationError\n",
    )
    staged = {}
    for key in ("predictions", "metadata", "validation_replay"):
        name = f"staged/{key}.fixture"
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"validated {key}\n")
        staged[key] = {"path": name, "sha256": F.sha256(target)}
    plan["staged_artifacts"] = staged
    plan["files"] = {str(item.relative_to(root)): F.sha256(item)
                     for item in root.rglob("*") if item.is_file()}
    plan_path = area / "plan.json"
    write_json(plan_path, plan)
    validation_calls = []

    def validate(paths, selected_path, run, source_hash):
        validation_calls.append((paths, selected_path, run, source_hash))
        return {
            "hashes": {key: F.sha256(target) for key, target in paths.items()},
            "runtime": {"device": "cuda", "gpu": "Tesla T4", "elapsed_seconds": 600},
            "validation_replay": {"status": "pass"},
        }

    monkeypatch.setattr(Z.Z, "validate_outputs", validate)
    return {"root": root, "area": area, "plan": plan, "plan_path": plan_path,
            "journal": journal, "ledger": p["ledger"], "validation_calls": validation_calls}


def test_check_plan_validates_all_staged_outputs_without_mutating_files(admitted_plan):
    p = admitted_plan
    before = {item: item.read_bytes() for item in p["root"].rglob("*") if item.is_file()}
    ctx = Z.check_plan(p["plan_path"])
    assert len(p["validation_calls"]) == 1
    paths, selection_path, run, source_hash = p["validation_calls"][0]
    assert set(paths) == {"predictions", "metadata", "validation_replay"}
    assert selection_path == ctx["selection_path"]
    assert F.run_key(run) == "fold2/main_reg/seed0" and source_hash == "b" * 64
    assert len(ctx["remaining"]) == 5
    assert {item: item.read_bytes() for item in p["root"].rglob("*") if item.is_file()} == before


@pytest.mark.parametrize("invalid", ["changed_file", "partial", "duplicate_path", "wrong_identity", "corrupt_predictions"])
def test_check_plan_refuses_changed_partial_or_scientifically_invalid_outputs(admitted_plan, monkeypatch, invalid):
    p = admitted_plan
    plan = p["plan"]
    if invalid == "changed_file":
        (p["root"] / plan["staged_artifacts"]["predictions"]["path"]).write_bytes(b"changed")
    elif invalid == "partial":
        plan["staged_artifacts"].pop("metadata")
        write_json(p["plan_path"], plan)
    elif invalid == "duplicate_path":
        plan["staged_artifacts"]["metadata"] = copy.deepcopy(plan["staged_artifacts"]["predictions"])
        write_json(p["plan_path"], plan)
    else:
        def invalid_output(*args):
            p["validation_calls"].append(invalid)
            raise ValueError(invalid)
        monkeypatch.setattr(Z.Z, "validate_outputs", invalid_output)
    before = {item: item.read_bytes() for item in p["root"].rglob("*") if item.is_file()}
    with pytest.raises(ValueError):
        Z.check_plan(p["plan_path"])
    assert bool(p["validation_calls"]) == (invalid in {"wrong_identity", "corrupt_predictions"})
    assert {item: item.read_bytes() for item in p["root"].rglob("*") if item.is_file()} == before


def test_execute_collects_first_run_and_dispatches_only_five_untouched_jobs(admitted_plan, monkeypatch):
    p = admitted_plan
    prior_recovery = copy.deepcopy(p["journal"]["recovery"])
    prior_failure = copy.deepcopy(p["journal"]["failed_inference_attempts"][0])
    calls, handoffs = [], []

    def forbidden(*args, **kwargs):
        pytest.fail("Collection created a new reservation or invoked an unmocked remote command")

    monkeypatch.setattr(B, "reserve", forbidden)
    monkeypatch.setattr(Z.subprocess, "run", forbidden)

    def infer(selection_path, run, reservation, journal, journal_path, **kwargs):
        key = F.run_key(run)
        calls.append(key)
        assert key != "fold2/main_reg/seed0"
        assert journal["inference_jobs"][0]["collection_status"] == "verified_existing_outputs"
        ledger_path = p["root"] / p["plan"]["ledger_path"]
        ledger, running = B.dispatch(F.read_json(ledger_path), reservation["job_id"])
        write_json(ledger_path, B.finish(ledger, running["job_id"], status="complete"))
        journal["inference_jobs"].append({"status": "complete", "run": key, "job_id": running["job_id"]})
        write_json(journal_path, journal)

    def finish(ctx, journal, journal_path, modal_command):
        handoffs.append(copy.deepcopy(journal))
        assert len(journal["inference_jobs"]) == 6
        assert all(record["status"] == "complete" for record in journal["inference_jobs"])
        journal.update(status="complete", finalization_index="results/finalization-index.json")
        return journal

    monkeypatch.setattr(Z.Z, "infer_one", infer)
    monkeypatch.setattr(Z.A, "finish_outputs", finish)
    result = Z.execute(p["plan_path"])
    expected = [F.run_key(run) for run in Z.Z.NEW_RUNS[1:]]
    assert calls == expected and len(handoffs) == 1
    assert result["status"] == "complete"
    assert result["failed_inference_attempts"][0] == prior_failure
    collected_failure = result["failed_inference_attempts"][1]
    assert collected_failure["record"]["returncode"] == 1
    assert collected_failure["terminal_ledger_status"] == "complete"
    admission_path = p["root"] / result["recovery"]["path"]
    admission = F.read_json(admission_path)
    assert admission["prior_recovery"] == prior_recovery
    assert admission["new_reservations"] == 0 and admission["inference_repeated"] is False
    assert F.sha256(admission_path) == result["recovery"]["sha256"]
    assert collected_failure["collection_recovery"] == result["recovery"]
    assert handoffs[0]["recovery"] == result["recovery"]
    ledger = F.read_json(p["root"] / p["plan"]["ledger_path"])
    assert len(ledger["replication_budget"]["reservations"]) == 7
    assert ledger["replication_budget"]["reservations"][0]["status"] == "failed"
    assert all(entry["status"] == "complete" for entry in ledger["replication_budget"]["reservations"][1:])
    assert F.read_json(p["area"] / "status.json")["finalization_index"] == result["finalization_index"]


def test_copy_failure_before_ledger_close_preserves_running_liability_and_history(admitted_plan, monkeypatch):
    p = admitted_plan
    selection_path = p["root"] / p["plan"]["selection_path"]
    targets = Z.Z.inference_paths(selection_path, Z.Z.NEW_RUNS[0])
    original_copy = Z.Z.I.copy_verified
    before_ledger = (p["root"] / p["plan"]["ledger_path"]).read_bytes()
    prior_failures = copy.deepcopy(p["journal"]["failed_inference_attempts"])

    def copy_with_failure(source, target, digest):
        if target in targets.values():
            raise OSError("fixture canonical copy failure")
        return original_copy(source, target, digest)

    def forbidden(*args, **kwargs):
        pytest.fail("Failed collection advanced to inference or terminal reports")

    monkeypatch.setattr(Z.Z.I, "copy_verified", copy_with_failure)
    monkeypatch.setattr(Z.Z, "infer_one", forbidden)
    monkeypatch.setattr(Z.A, "finish_outputs", forbidden)
    with pytest.raises(OSError, match="canonical copy failure"):
        Z.execute(p["plan_path"])
    assert (p["root"] / p["plan"]["ledger_path"]).read_bytes() == before_ledger
    journal = F.read_json(p["root"] / p["plan"]["finalization_path"])
    assert journal["status"] == "failed"
    assert journal["failed_inference_attempts"] == prior_failures
    assert journal["inference_jobs"][0]["status"] == "running"
    assert B.accounting(F.read_json(p["root"] / p["plan"]["ledger_path"]))["running_workers"] == 1
    assert F.read_json(p["area"] / "status.json")["status"] == "failed_requires_reconciliation"
