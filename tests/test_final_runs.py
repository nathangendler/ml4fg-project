import copy
import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest
import torch

from ml4fg import final_eval as F, final_runs as R
from test_final_artifacts import inventory


@pytest.fixture
def protocol(inventory):
    _, original, manifest, *_ = inventory
    protocol = copy.deepcopy(original)
    protocol["experiment_id"] = "replication-fixture"
    protocol["selected_for_budget"] = [{"fold": 1, "model": m, "seed": 0} for m in R.PRIMARY]
    protocol["training"] = {"patience": 10, "data_seed": 0, "max_passes": 50,
                            "completion_rule": "budget_allowed",
                            "source_sha256": {f"src/ml4fg/{n}.py": F.sha256(R.ROOT / f"src/ml4fg/{n}.py")
                                              for n in R.SOURCE_FILES}}
    protocol["data"] = manifest["data"]
    protocol["reused_runs"] = [manifest["runs"][0] | {"training_code_revision": "fixture",
                                                   "historical_source_sha256": {"train.py": "fixture"}}]
    return protocol


def test_manifest_preserves_reference_and_measured_status_without_training(protocol, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Manifest modes must not train")

    monkeypatch.setattr(R.T.Trainer, "run", forbidden)
    monkeypatch.setattr(R.tx, "train", forbidden)
    path = tmp_path / "run_manifest.json"
    plan = R.write_manifest(protocol, path)
    assert len(plan["runs"]) == len({F.run_key(r) for r in plan["runs"]}) == 27
    assert sum(r["required"] for r in plan["runs"]) == 3
    assert sum(r["status"] == "reused" for r in plan["runs"]) == 1
    assert sum(r["status"] == "deferred_budget" for r in plan["runs"]) == 24
    assert plan["data"] == protocol["data"]
    preflight = F.preflight(protocol, plan)
    assert preflight["status"] == "blocked" and len(preflight["ready"]) == 1
    entry = next(r for r in plan["runs"] if r["status"] == "planned")
    entry.update(status="running", resources={"max_hours": .1}, measured_seconds=19)
    R.atomic_json(path, plan)
    before = path.read_bytes()
    assert R.write_manifest(protocol, path) == plan
    assert path.read_bytes() == before
    audit = R.check_manifest(protocol, plan)
    assert not audit["selected_complete"] and not audit["reference_complete"]
    assert path.read_bytes() == before


def test_manifest_rejects_unmatched_trios_conflicts_and_missing_reuse(protocol, tmp_path):
    changed = copy.deepcopy(protocol)
    changed["selected_for_budget"].pop()
    with pytest.raises(ValueError, match="matched trio"):
        R.plan_manifest(changed)
    path = tmp_path / "replication_manifest.json"
    R.write_manifest(protocol, path)
    changed = copy.deepcopy(protocol)
    changed["training"]["max_passes"] += 1
    with pytest.raises(ValueError, match="different scientific protocol"):
        R.write_manifest(changed, path)
    F.resolve(protocol["reused_runs"][0]["checkpoint_path"]).unlink()
    with pytest.raises(FileNotFoundError):
        R.plan_manifest(protocol)


def test_identity_is_checked_before_loading_or_saving_and_resume_is_explicit(tmp_path):
    identity = {"fold": 1, "seed": 0, "tf_order_sha256": "abc", "model": "main_reg"}
    ck = R.IdentityCheckpoints(tmp_path, identity)
    path = ck.save({"model": {"weight": torch.ones(1)}})
    with pytest.raises(ValueError, match="explicit resume"):
        R.IdentityCheckpoints(tmp_path, identity)
    with pytest.raises(ValueError, match="identity differs"):
        R.IdentityCheckpoints(tmp_path, identity | {"tf_order_sha256": "different"}, resume=True)
    restored = R.IdentityCheckpoints(tmp_path, identity, resume=True)
    assert restored.latest()["run_identity_sha256"] == F.digest(identity)
    state = torch.load(path, weights_only=False)
    state["run_identity_sha256"] = "another run"
    torch.save(state, path)
    with pytest.raises(ValueError, match="another or unidentified"):
        restored.latest()
    R.atomic_json(tmp_path / "identity.json", identity | {"seed": 1})
    with pytest.raises(ValueError, match="identity differs"):
        ck.save({"value": 3})


def test_corrupt_fallback_requires_verified_run_and_never_restarts_silently(tmp_path):
    identity = {"run": "fixture"}
    ck = R.IdentityCheckpoints(tmp_path, identity)
    first = ck.save({"value": 1})
    newest = ck.save({"value": 2})
    newest.write_bytes(b"interrupted")
    resumed = R.IdentityCheckpoints(tmp_path, identity, resume=True)
    assert resumed.latest()["value"] == 1 and resumed.loaded_path == first
    first.write_bytes(b"also interrupted")
    with pytest.raises(ValueError, match="no readable"):
        resumed.latest()
    first.unlink()
    newest.unlink()
    with pytest.raises(ValueError, match="files are missing"):
        R.IdentityCheckpoints(tmp_path, identity, resume=True)


def test_persistence_callback_failure_is_recorded_and_propagated(tmp_path):
    calls = []

    def mirror(path):
        calls.append(path)
        assert json.loads((path.parent / "identity.json").read_text()) == {"run": "fixture"}
        assert torch.load(path, weights_only=False)["run_identity_sha256"] == F.digest({"run": "fixture"})
        raise RuntimeError("remote commit failed")

    ck = R.IdentityCheckpoints(tmp_path, {"run": "fixture"}, callback=mirror)
    with pytest.raises(RuntimeError, match="remote commit failed"):
        ck.save({"value": 7})
    assert len(calls) == 1 and calls[0].is_file()
    assert F.read_json(tmp_path / "persistence.json")["events"][0]["persistence"] == "callback_failed"


@pytest.mark.parametrize("model", ["main_reg", "adaln_reg", "xchrom_tf"])
def test_bounded_synthetic_smoke_uses_real_trainers_and_never_reads_production_data(protocol, tmp_path, monkeypatch, model):
    def forbidden(*args, **kwargs):
        raise AssertionError("Synthetic smoke must not read production folds")

    monkeypatch.setattr(R, "_load_training_fold", forbidden)
    calls = []
    report = R.run_one(protocol, {"fold": 2, "model": model, "seed": 0}, smoke=1,
                       scratch_dir=tmp_path / model, checkpoint_callback=lambda p: calls.append(p))
    assert report["fold"] == 2 and report["config"]["smoke_steps"] == 1
    assert len(report["history"]) == 1 and report["best"] is not None
    assert report["status"] == "complete" and report["stopped_by"] == "backstop"
    assert len(calls) == 1 and report["persistence"][0]["persistence"] == "callback_completed"
    assert F.sha256(Path(report["checkpoint_path"])) == report["checkpoint_sha256"]
    assert report["identity"]["mode"] == "smoke" and report["identity"]["data_files"] == {}
    assert 0 < report["validation_baseline_bce"] < 2
    if model == "xchrom_tf":
        opt = torch.load(report["checkpoint_path"], map_location="cpu", weights_only=False)["opt"]
        assert [g["initial_lr"] for g in opt["param_groups"]] == [0.01] and report["config"]["lr"] == 0.01
    with pytest.raises(ValueError, match="explicit resume"):
        R.run_one(protocol, {"fold": 2, "model": model, "seed": 0}, smoke=1, scratch_dir=tmp_path / model)


def test_scientific_hashes_and_budget_gate_fail_before_training(protocol, tmp_path):
    bad = copy.deepcopy(protocol)
    bad["training"]["source_sha256"]["src/ml4fg/train.py"] = "wrong"
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        R.run_one(bad, {"fold": 1, "model": "main_reg", "seed": 1}, smoke=1, scratch_dir=tmp_path / "bad")
    with pytest.raises((ValueError, KeyError), match="reservation|schema|reserved"):
        R.run_one(protocol, {"fold": 1, "model": "main_reg", "seed": 0})
    with pytest.raises(ValueError, match="production artifact"):
        R.run_one(protocol, {"fold": 1, "model": "main_reg", "seed": 0}, smoke=1,
                  scratch_dir=R.ROOT / "results/invalid-smoke")


@pytest.mark.parametrize("model", ["adaln_reg", "xchrom_tf"])
def test_pilot_times_steps_full_validation_and_checkpoints(protocol, tmp_path, monkeypatch, model):
    from ml4fg import final_budget as B

    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0}, "2026-11-29")
    _, reservation = B.reserve(ledger, "fixture", purpose="pilot", run_key="pilot/T4", gpu="T4", timeout_seconds=600)
    fold = R.synthetic_fold(1)
    data = {"identity": F.fold_identity(fold, 1), "files": {}}
    monkeypatch.setattr(R, "_load_training_fold", lambda *a: (fold, data))
    run = {"fold": 1, "model": model, "seed": 0, "resources": {"max_hours": .1, "reservation": reservation}}
    original = R.tx.predict_logits
    report = R.run_one(protocol, run, smoke=2, pilot=True, scratch_dir=tmp_path / "pilot")
    timing = report["timing"]
    assert timing["first_step_seconds"] > 0 and timing["median_step_seconds_excluding_first"] > 0
    assert timing["validation_units"] == timing["validation_regions"] == 4
    assert timing["validation_seconds"] > 0 and timing["checkpoint_seconds"] > 0
    assert timing["validation_is_full_chr16"] and R.tx.predict_logits is original


def test_check_budget_cli_is_read_only_and_refuses_stale_prices_or_missing_headroom(tmp_path, monkeypatch):
    from ml4fg import final_budget as B

    spec = importlib.util.spec_from_file_location("final_runs_cli", R.ROOT / "scripts/final_runs.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    protocol_path, ledger_path = tmp_path / "protocol.json", tmp_path / "ledger.json"
    protocol_path.write_text('{"experiment_id":"fixture"}')

    def forbidden(*args, **kwargs):
        raise AssertionError("Budget audit must neither train nor write")

    monkeypatch.setattr(R, "run_one", forbidden)
    monkeypatch.setattr(R, "atomic_json", forbidden)
    args = ["--protocol", str(protocol_path), "--check-budget", "--ledger", str(ledger_path)]
    for prior, verified, expected in [(0, date.today().isoformat(), 0), (29, date.today().isoformat(), 2), (0, "2020-01-01", 2)]:
        ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                               "project_spend_confirmed_usd": prior, "pending_reservation_usd": 0}, verified)
        ledger_path.write_text(json.dumps(ledger))
        before = ledger_path.read_bytes()
        assert cli.main(args) == expected
        assert ledger_path.read_bytes() == before
