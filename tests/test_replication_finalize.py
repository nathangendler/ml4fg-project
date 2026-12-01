import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml4fg import final_budget as B, final_eval as F

SPEC = importlib.util.spec_from_file_location("replication_finalize", Path(__file__).resolve().parents[1] / "scripts/replication_finalize.py")
Z = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Z)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def collected(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "data/recovery_reports").mkdir(parents=True)
    monkeypatch.setattr(Z, "ROOT", root)
    monkeypatch.setattr(Z.I, "source_hash", lambda root: "a" * 64)
    obs = pd.DataFrame({"split": ["test", "val", "train", "test"]}, index=["mc1", "mc2", "mc3", "mc4"])
    fold = {"metacells": SimpleNamespace(obs=obs, obs_names=obs.index),
            "regions": pd.DataFrame({"peak": ["p1", "p2", "p3", "p4"], "chrom": ["chr1", "chr16", "chr8", "chr9"],
                                     "split": ["train", "val", "test", "test"]})}
    monkeypatch.setattr(F, "load_fold", lambda number, **kwargs: fold)
    run = Z.NEW_RUNS[0] | {"data_identity": {"fold": 2}, "checkpoint_sha256": "c" * 64,
                          "config": {"amp": True}, "selected": {"val_bce": .25}}
    selection = {"protocol_sha256": "b" * 64, "runs": [run]}
    selection_path = root / "results/final/experiments/replication/snapshots/test/model_selection.json"
    write(selection_path, selection)
    paths = Z.inference_paths(selection_path, run)
    remote = tmp_path / "remote"
    remote.mkdir()
    remote_paths = {key: remote / path.name for key, path in paths.items()}
    provenance = Z.U.provenance(selection, selection_path, run)
    metadata = F.save_predictions(remote_paths["predictions"], np.zeros((2, 3), np.float32), fold, provenance)
    audit = {"status": "pass", "provenance": provenance, "source_sha256": "a" * 64,
             "grid": "val_metacells_x_chr16", "n_units": 1, "n_regions": 1, "historical_amp": True,
             "device": "cuda", "tolerance": .001, "reported_bce": .25, "historical_precision_bce": .2505,
             "float32_bce": .2502, "historical_absolute_difference": .0005, "float32_absolute_difference": .0002}
    metadata["validation_replay"] = audit
    metadata["runtime"] = {"device": "cuda", "source_sha256": "a" * 64, "timeout_seconds": 900,
                           "cpu_limit": 2, "memory_limit_mib": 8192, "gpu": "Tesla T4", "elapsed_seconds": 10}
    write(remote_paths["metadata"], metadata)
    write(remote_paths["validation_replay"], audit)
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0}, "2026-11-29")
    ledger, reservations = Z.reserve_bundle(ledger)
    ledger_path = root / "results/phase7/modal_usage.json"
    write(ledger_path, ledger)
    journal, journal_path = {"inference_jobs": []}, root / "results/phase7/replication/finalization.json"
    write(journal_path, journal)
    calls, options = [], {"returncode": 0, "app_id": True}

    def execute(args, **kwargs):
        calls.append(args)
        if args[1] == "run":
            if options["app_id"]:
                kwargs["stdout"].write("https://modal.com/apps/task/main/ap-Fixture123\n")
            return subprocess.CompletedProcess(args, options["returncode"])
        assert args[1:3] == ["volume", "get"] and args[-1] == "--force"
        shutil.copyfile(remote / Path(args[4]).name, args[5])
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(Z.subprocess, "run", execute)
    return {"root": root, "fold": fold, "run": run, "selection_path": selection_path, "paths": paths,
            "remote_paths": remote_paths, "metadata": metadata, "audit": audit, "ledger_path": ledger_path,
            "reservations": reservations, "journal": journal, "journal_path": journal_path, "calls": calls, "options": options}


def infer(p):
    Z.infer_one(p["selection_path"], p["run"], p["reservations"][0], p["journal"], p["journal_path"], modal_command="fake-modal")


def test_verified_three_artifacts_close_only_the_exact_reserved_call(collected):
    p = collected
    infer(p)
    ledger = F.read_json(p["ledger_path"])
    reservations = ledger["replication_budget"]["reservations"]
    assert [r["status"] for r in reservations] == ["complete"] + ["reserved"] * 5
    assert reservations[0]["app_id"] == "ap-Fixture123"
    assert reservations[0]["dispatch_wall_seconds"] >= 10
    assert sum(args[1] == "run" for args in p["calls"]) == 1
    assert len([args for args in p["calls"] if args[1:3] == ["volume", "get"]]) == 3
    record = p["journal"]["inference_jobs"][0]
    assert record["status"] == "complete" and record["returncode"] == 0
    for key, path in p["paths"].items():
        assert F.sha256(path) == record["artifacts"][key]["sha256"]
    before = len(p["calls"])
    with pytest.raises(ValueError, match="already exist"):
        infer(p)
    assert len(p["calls"]) == before


@pytest.mark.parametrize("failure", ["cli", "no_app", "hash", "ids", "audit", "separate_audit", "resources"])
def test_cli_success_alone_never_releases_a_failed_or_unverified_job(collected, failure):
    p = collected
    if failure == "cli":
        p["options"]["returncode"] = 1
    elif failure == "no_app":
        p["options"]["app_id"] = False
    elif failure == "hash":
        p["remote_paths"]["predictions"].write_bytes(b"truncated")
    elif failure == "ids":
        path = p["remote_paths"]["predictions"]
        with np.load(path) as loaded:
            values = {key: loaded[key] for key in loaded.files}
        values["unit_ids"] = values["unit_ids"][::-1]
        np.savez_compressed(path, **values)
        p["metadata"]["npz_sha256"] = F.sha256(path)
        write(p["remote_paths"]["metadata"], p["metadata"])
    elif failure == "audit":
        p["audit"].update(historical_precision_bce=.26, historical_absolute_difference=.01)
        write(p["remote_paths"]["metadata"], p["metadata"])
        write(p["remote_paths"]["validation_replay"], p["audit"])
    elif failure == "separate_audit":
        write(p["remote_paths"]["validation_replay"], p["audit"] | {"source_sha256": "wrong"})
    else:
        p["metadata"]["runtime"]["cpu_limit"] = 3
        write(p["remote_paths"]["metadata"], p["metadata"])
    with pytest.raises(ValueError):
        infer(p)
    reservations = F.read_json(p["ledger_path"])["replication_budget"]["reservations"]
    assert [r["status"] for r in reservations] == ["running"] + ["reserved"] * 5
    assert not any(path.exists() for path in p["paths"].values())
    assert p["journal"]["inference_jobs"][0]["dispatch_wall_seconds"] >= 0


def test_old_run_is_rejected_before_any_gpu_dispatch(collected):
    p = collected
    p["run"]["fold"] = 1
    with pytest.raises(ValueError, match="six new"):
        infer(p)
    assert not p["calls"]


def test_full_inference_bundle_is_affordable_and_reserved_atomically(collected):
    p = collected
    assert len(p["reservations"]) == 6
    assert sum(r["reserved_usd"] for r in p["reservations"]) == pytest.approx(1.8851928)
    before = F.read_json(p["ledger_path"])
    with pytest.raises(ValueError, match="duplicate"):
        Z.reserve_bundle(before)
    assert F.read_json(p["ledger_path"]) == before


def test_wait_is_finite_with_no_sleep_over_sixty_seconds(monkeypatch):
    states = iter([{"status": "started"}, {"status": "complete"}])
    sleeps = []
    monkeypatch.setattr(Z, "queue_state", lambda *args: (Path("queue.json"), next(states)))
    monkeypatch.setattr(Z.time, "sleep", sleeps.append)
    assert Z.wait_queue(Path("plan.json"), {}, "hash", wait=True)[1]["status"] == "complete"
    assert sleeps == [60]
    with pytest.raises(ValueError, match="48 hours"):
        Z.wait_queue(Path("plan.json"), {}, "hash", wait=True, max_wait_hours=49)
    monkeypatch.setattr(Z, "queue_state", lambda *args: (Path("queue.json"), {"status": "started"}))
    with pytest.raises(ValueError, match="has not completed"):
        Z.wait_queue(Path("plan.json"), {}, "hash", wait=False)


def test_terminal_queue_still_rejects_an_intermediate_budget_checkpoint(tmp_path, monkeypatch):
    plan = {"jobs": [{"job_id": "cancelled"}], "run_caps_hours": {F.run_key(run): 1 for run in Z.NEW_RUNS}}
    queue = {"status": "complete", "next_index": 1, "manifest_sha256": "fixture",
             "events": [{"job_id": "cancelled", "status": "cancelled"}]}
    protocol = {"selected_for_budget": Z.NEW_RUNS + [{"fold": 1, "model": model, "seed": 0} for model in Z.R.PRIMARY]}
    entries = {F.run_key(run): run for run in Z.NEW_RUNS}
    monkeypatch.setattr(Z.Q, "validate_plan", lambda *args: (protocol, {}, entries))
    monkeypatch.setattr(Z.Q, "verify_reservations", lambda *args: None)
    monkeypatch.setattr(Z.Q, "prior_state", lambda *args: ({}, {"stopped_by": "budget", "training_loop_hours": .5}))
    monkeypatch.setattr(Z, "ROOT", tmp_path)
    write(tmp_path / "results/phase7/modal_usage.json", {})
    with pytest.raises(ValueError, match="Intermediate budget checkpoint"):
        Z.audit_completed_queue(plan, tmp_path / "queue.json", queue)


@pytest.mark.parametrize("existing", [False, True])
def test_staging_only_creates_fresh_volume_and_never_invokes_gpu(collected, monkeypatch, existing):
    p = collected
    selection = F.read_json(p["selection_path"])
    runs = []
    for spec in Z.NEW_RUNS:
        path = p["root"] / f"checkpoints/f{spec['fold']}-{spec['model']}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        runs.append(spec | {"checkpoint_path": Z.relative(path), "checkpoint_sha256": F.sha256(path)})
    data = p["root"] / "data/processed/pbmc/sequences.h5"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_bytes(b"fixture data")
    selection["data"] = {str(fold): {"files": {Z.relative(data): F.sha256(data)}} for fold in (2, 3)}
    write(p["selection_path"], selection)
    monkeypatch.setattr(F, "required_files", lambda fold: [data, data.with_name("atac.h5ad")])
    monkeypatch.setattr(Z.I, "selected_run", lambda sel, fold, model, seed: next(r for r in runs if (r['fold'], r['model']) == (fold, model)))
    calls, created = [], []

    def execute(args, **kwargs):
        calls.append(args)
        assert args[1] == "volume"
        stdout = json.dumps([{"name": Z.I.VOLUME_NAME}] if existing else []) if args[2] == "list" else ""
        return subprocess.CompletedProcess(args, 0, stdout)

    monkeypatch.setattr(Z.subprocess, "run", execute)
    with (p["root"] / "stage.log").open("w") as log:
        if existing:
            with pytest.raises(ValueError, match="unexpectedly exists"):
                Z.stage_inputs(p["selection_path"], modal_command="modal", log=log, volume_created=created.append)
            assert len(calls) == 1 and not created
        else:
            inputs = Z.stage_inputs(p["selection_path"], modal_command="modal", log=log, volume_created=created.append)
            assert created == [Z.I.VOLUME_NAME]
            assert len(inputs) == 8  # Selection, shared sequence file, and exactly six checkpoints.
            assert not any("atac.h5ad" in path for path in inputs)
            assert all(args[-1] == "--force" for args in calls if args[2] == "put")


def test_cleanup_deletes_only_owned_names_and_records_partial_failure(collected, monkeypatch):
    p = collected
    volumes = [{"name": name, "cleanup_status": "retained", "ownership_evidence": "verified fixture"}
               for name in (Z.I.VOLUME_NAME, Z.Q.M.VOLUME_NAME)]
    journal = {"volumes": volumes}
    calls = []

    def execute(args, **kwargs):
        calls.append(args)
        if args[2] == "delete":
            assert args[-1] == "--yes"
            if args[3] == Z.Q.M.VOLUME_NAME:
                raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0, "[]")

    monkeypatch.setattr(Z.subprocess, "run", execute)
    with (p["root"] / "cleanup.log").open("w") as log:
        with pytest.raises(subprocess.CalledProcessError):
            Z.cleanup_volumes(journal, p["journal_path"], modal_command="modal", log=log)
    assert [volume["cleanup_status"] for volume in volumes] == ["deleted", "retained"]
    assert {args[3] for args in calls if args[2] == "delete"} == {Z.I.VOLUME_NAME, Z.Q.M.VOLUME_NAME}


def test_finite_pipeline_reuses_old_runs_reproduces_cpu_results_then_cleans_up_once(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "data/recovery_reports").mkdir(parents=True)
    monkeypatch.setattr(Z, "ROOT", root)
    for name in Z.DRIVERS:
        path = root / f"scripts/{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# immutable driver fixture\n")
    old = root / Z.OLD_SELECTION
    write(old, {"old": "selection"})
    protocol = {"previous_snapshot_sha256": F.sha256(old)}
    plan = {"source_sha256": "fixture", "protocol_path": "results/final/protocol.json",
            "manifest_path": "results/phase7/replication/run_manifest.json"}
    plan_path = root / "results/phase7/replication/job_plan.json"
    write(plan_path, plan)
    queue_path = root / "data/recovery_reports/queue.json"
    write(queue_path, {"status": "complete"})
    monkeypatch.setattr(Z, "queue_state", lambda *args: (queue_path, {"status": "complete"}))
    monkeypatch.setattr(Z, "audit_completed_queue", lambda *args: (protocol, {"verified": True}))
    selection_path = root / f"results/final/experiments/replication/snapshots/{Z.SNAPSHOT}/model_selection.json"
    selection = {"runs": Z.NEW_RUNS + [{"fold": 1, "model": model, "seed": 0} for model in Z.R.PRIMARY]}
    write(selection_path, selection)
    monkeypatch.setattr(F, "freeze_selection", lambda *args: selection_path)
    events = []

    def reuse(*args):
        events.append("reuse")
        return {"reused_runs": [f"fold1/{model}/seed0" for model in Z.R.PRIMARY]}

    monkeypatch.setattr(Z.U, "reuse_predictions", reuse)

    def old_reference(source, destination):
        target = destination.parent / "pbmc/fold1/evaluation-reference.json"
        write(target, {"source_selection": str(source)})
        return target

    monkeypatch.setattr(Z, "reference_old_evaluation", old_reference)
    ledger_path = root / "results/phase7/modal_usage.json"
    ledger = B.initialize({"budget_usd": 30, "budget_applies_across_months": True,
                           "project_spend_confirmed_usd": 0, "pending_reservation_usd": 0}, "2026-11-29")
    write(ledger_path, ledger)

    def stage(path, **kwargs):
        kwargs["volume_created"](Z.I.VOLUME_NAME)
        return {"selection": F.sha256(path)}

    monkeypatch.setattr(Z, "stage_inputs", stage)
    monkeypatch.setattr(Z.I, "selected_run", lambda sel, fold, model, seed: next(r for r in sel["runs"] if (r["fold"], r["model"], r["seed"]) == (fold, model, seed)))

    def fake_infer(path, run, reservation, journal, journal_path, **kwargs):
        assert run["fold"] in (2, 3) and run["seed"] == 0
        events.append(F.run_key(run))
        ledger, running = B.dispatch(F.read_json(ledger_path), reservation["job_id"])
        write(ledger_path, B.finish(ledger, running["job_id"], status="complete", dispatch_wall_seconds=1))
        journal["inference_jobs"].append({"status": "complete", "run": F.run_key(run)})
        write(journal_path, journal)

    monkeypatch.setattr(Z, "infer_one", fake_infer)

    def score(path, number, **kwargs):
        assert number in (2, 3) and kwargs == {"from_predictions": True, "device": "cpu"}
        events.append(f"score{number}")
        result = path.parent / f"pbmc/fold{number}/evaluation.json"
        write(result, {"fold": number})
        return result

    monkeypatch.setattr(F, "evaluate_selection", score)

    def compare(*args, **kwargs):
        events.append("compare")
        return {"identical": "scientific results"}, [{"seconds": len(events)}]

    def comparisons(report, path):
        result = path.parent / "uncertainty/primary_comparisons.json"
        F.write_once(result, report)
        result.with_suffix(".tsv").write_text("same scientific table\n")
        return result

    monkeypatch.setattr(Z.C, "compare", compare)
    monkeypatch.setattr(Z.C, "write_comparisons", comparisons)
    monkeypatch.setattr(Z, "verify_local_completion", lambda *args: events.append("verified_local"))
    volumes = {Z.Q.M.VOLUME_NAME, Z.I.VOLUME_NAME}

    def execute(args, **kwargs):
        if args[1] == "-I":
            assert args[2].endswith("replication_summary.py") and events.count("compare") == 2
            events.append("summary")
            (selection_path.parent / "SUMMARY.md").write_text("Verified summary\n")
            write(selection_path.parent / "cost_at_completion.json", F.read_json(ledger_path))
            write(selection_path.parent / "summary_provenance.json", {"verified": True})
            return subprocess.CompletedProcess(args, 0)
        assert args[1] == "volume" and "verified_local" in events
        if args[2] == "delete":
            events.append("delete:" + args[3])
            volumes.remove(args[3])
        return subprocess.CompletedProcess(args, 0, json.dumps([{"name": name} for name in volumes]))

    monkeypatch.setattr(Z.subprocess, "run", execute)
    result = Z.execute(plan_path, modal_command="fake-modal", wait=True)
    assert result["status"] == "complete" and not volumes
    assert [event for event in events if "/seed" in event] == [F.run_key(run) for run in Z.NEW_RUNS]
    assert [event for event in events if event.startswith("score")] == ["score2", "score3"]
    assert events.count("compare") == 2
    assert events.index("summary") < events.index("verified_local") < next(i for i, event in enumerate(events) if event.startswith("delete:"))
    index = F.read_json(selection_path.parent / "finalization-index.json")
    reproduction = index["saved_predictions_reproduction"]
    assert reproduction["status"] == "pass" and reproduction["hashes_before"] == reproduction["hashes_after"]
    assert index["artifacts"]["budget"]["path"].endswith("cost_at_completion.json")
    before = list(events)
    with pytest.raises(FileExistsError):
        Z.execute(plan_path)
    assert events == before
