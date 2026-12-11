import copy
import hashlib
import importlib.util
import io
import json
import subprocess
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml4fg import final_budget as B

MODULE = importlib.util.spec_from_file_location(
    "interpret_dispatch",
    Path(__file__).resolve().parents[1] / "scripts/interpret_dispatch.py",
)
D = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(D)
M = D.M


def ledger():
    return B.initialize(
        {
            "budget_usd": 30,
            "budget_applies_across_months": True,
            "project_spend_confirmed_usd": 0,
            "pending_reservation_usd": 0.5,
        },
        date.today().isoformat(),
    )


def job_and_ledger():
    current, reservation = B.reserve(
        ledger(),
        "interpret-fixture",
        purpose="inference",
        run_key="fixture",
        gpu="T4",
        timeout_seconds=M.TIMEOUT,
    )
    current, reservation = B.dispatch(current, reservation["job_id"])
    job = {
        "schema_version": 1,
        "purpose": "interpretation",
        "job_id": reservation["job_id"],
        "analysis_id": "fixture",
        "reservation": reservation,
        "spec_path": "spec.json",
        "spec_sha256": "1" * 64,
        "inputs": {"spec.json": "1" * 64, "results/phase7/modal_usage.json": "2" * 64},
    }
    return job, current


def test_remote_dispatch_requires_exact_single_running_funded_reservation():
    job, current = job_and_ledger()
    M.validate_job(job, current)
    for change, error in [
        (lambda j, l: j["reservation"].update(reserved_usd=0.01), "Exact active"),
        (
            lambda j, l: l["replication_budget"].update(prior_accounted_usd=29),
            "cumulative budget",
        ),
        (lambda j, l: l["replication_budget"].update(reservations=[]), "Exactly one"),
        (lambda j, l: j["inputs"].pop("spec.json"), "Hashed specification"),
        (lambda j, l: j["inputs"].update({"../escape": "0" * 64}), "project-relative"),
    ]:
        candidate, candidate_ledger = copy.deepcopy(job), copy.deepcopy(current)
        change(candidate, candidate_ledger)
        with pytest.raises(ValueError, match=error):
            M.validate_job(candidate, candidate_ledger)
    nondispatched = copy.deepcopy(current)
    nondispatched["replication_budget"]["reservations"][0]["status"] = "reserved"
    with pytest.raises(ValueError, match="Exact active"):
        M.validate_job(
            job
            | {"reservation": nondispatched["replication_budget"]["reservations"][0]},
            nondispatched,
        )
    concurrent = copy.deepcopy(current)
    concurrent["replication_budget"]["reservations"].append(
        dict(job["reservation"], job_id="another")
    )
    with pytest.raises(ValueError, match="only paid worker"):
        M.validate_job(job, concurrent)


def test_copy_publishes_only_complete_verified_bytes(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "dest" / "target"
    source.write_bytes(b"complete evidence")
    sha = M.digest(source)

    def interrupted(src, dest):
        Path(dest).write_bytes(b"partial")
        raise OSError("interrupted copy")

    with monkeypatch.context() as patch:
        patch.setattr(M.shutil, "copy2", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            M.copy_verified(source, target, sha)
    assert not target.exists()
    with pytest.raises(ValueError, match="explicit reconciliation"):
        M.copy_verified(source, target, sha)
    target.with_name(target.name + ".copy-tmp").unlink()
    M.copy_verified(source, target, sha)
    M.copy_verified(source, target, sha)
    assert target.read_bytes() == source.read_bytes()
    target.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Conflicting"):
        M.copy_verified(source, target, sha)


def test_local_guard_works_in_the_separate_modal_cli_python(tmp_path):
    interpreter = Path("/usr/bin/python3")
    if not interpreter.exists():
        pytest.skip("System Modal CLI interpreter is unavailable")
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "src").symlink_to(root / "src", target_is_directory=True)
    job, current = job_and_ledger()
    (tmp_path / "job.json").write_text(json.dumps(job))
    destination = tmp_path / "results/phase7/modal_usage.json"
    destination.parent.mkdir(parents=True)
    destination.write_text(json.dumps(current))
    code = """import pathlib, runpy, sys
sys.modules['modal'] = None
module = runpy.run_path(sys.argv[1], run_name='isolated_adapter')
guard = module['validate_local_job']
guard.__globals__['LOCAL_ROOT'] = pathlib.Path(sys.argv[2])
assert guard('job.json') == pathlib.Path(sys.argv[2]) / 'job.json'
"""
    subprocess.run(
        [
            str(interpreter),
            "-I",
            "-c",
            code,
            str(root / "scripts/modal_interpret.py"),
            str(tmp_path),
        ],
        check=True,
        timeout=30,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def scope(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ROOT", tmp_path)
    monkeypatch.setattr(D.F, "ROOT", tmp_path)
    entry = {
        "run": {"fold": 1, "model": "main_reg", "seed": 0},
        "unit_indices": [0, 1],
        "unit_ids": ["u1", "u2"],
        "region_ids": ["r1", "r2"],
        "tfs": ["A", "B", "REST"],
        "untrained_tfs": [],
    }
    spec = {
        "analysis_id": "fixture",
        "grid": "test",
        "selection_path": "selection.json",
        "runs": [],
        "focal_tfs": ["A", "REST"],
        "negative_control": "REST",
        "groups": {"A": ["A", "B"], "REST": ["REST"]},
        "parameters": {"random_controls": 2, "random_seed": 0},
    }
    for fold in (1, 2, 3):
        item = copy.deepcopy(entry)
        item["run"]["fold"] = fold
        spec["runs"].append(item)
    mc = SimpleNamespace(
        obs=pd.DataFrame(
            {"split": ["test", "test"], "rna_total": [100, 100]},
            index=entry["unit_ids"],
        ),
        obsm={"tf_counts": np.array([[1, 2, 3], [0, 0, 0]], np.float32)},
        uns={"tfs": entry["tfs"]},
    )
    monkeypatch.setattr(D.W, "load_fold", lambda *a, **kw: {"metacells": mc})
    expression = D.W.TX.cell_inputs(mc, "tf", np.array([False, False]))
    return spec, expression


def evidence(spec, expression, job, entry=None):
    entry = entry or spec["runs"][0]
    records, active, controls = D.W.interventions(spec, entry, expression)
    n, m, r, c = (
        len(active),
        len(entry["unit_ids"]),
        len(entry["region_ids"]),
        spec["parameters"]["random_controls"],
    )
    baseline = np.array([[0.1, 0.2], [0.3, 0.4]], np.float32)
    arrays = {
        "baseline_logits": baseline,
        "intervention_logits": np.broadcast_to(baseline, (n, m, r)).copy(),
        "control_logits": np.broadcast_to(baseline, (n, c, m, r)).copy(),
        "baseline_attention": np.zeros((n, m, r, 28), np.float32),
    }
    for i, record in enumerate(controls):
        for unit, draws in enumerate(record["columns"]):
            for control, columns in enumerate(draws):
                if columns is None:
                    arrays["control_logits"][i, control, unit] = np.nan
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    artifact = {
        "path": D.F.relative(D.W.directory(spec) / f"fold{entry['run']['fold']}.npz"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "arrays": array_metadata(arrays),
    }
    receipt = {
        "schema_version": 1,
        "spec_sha256": job["spec_sha256"],
        "run": entry["run"],
        "unit_ids": entry["unit_ids"],
        "region_ids": entry["region_ids"],
        "interventions": records,
        "active_intervention_ids": [item["id"] for item in active],
        "controls": controls,
        "artifact": artifact,
        "runtime": {
            "device": "cuda",
            "inference_precision": "float32, no autocast",
            "explicit_attention_logit_tolerance": 1e-4,
            "explicit_attention_logit_parity_status": "pass",
            "explicit_attention_logit_max_abs_difference": 1e-7,
        },
    }
    return receipt, arrays, data, active, controls


def array_metadata(arrays):
    return {
        name: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": D.W.array_digest(value),
        }
        for name, value in arrays.items()
    }


def test_collection_reconstructs_controls_and_checks_unit_identity(scope):
    spec, expression = scope
    job, _ = job_and_ledger()
    receipt, arrays, _, active, controls = evidence(spec, expression, job)
    got_active, got_controls, got_expression = D.validate_receipt(
        receipt, spec["runs"][0], spec, job
    )
    assert got_active == active and got_controls == controls
    np.testing.assert_array_equal(got_expression, expression)
    D.validate_arrays(
        arrays, receipt["artifact"], spec["runs"][0], active, controls, expression
    )
    for change, error in [
        (lambda r: r.update(unit_ids=["u2", "u1"]), "identity"),
        (
            lambda r: r["controls"][0]["columns"][0].__setitem__(0, [0]),
            "random-control",
        ),
        (lambda r: r["active_intervention_ids"].reverse(), "random-control"),
        (
            lambda r: r["runtime"].update(
                explicit_attention_logit_parity_status="failed"
            ),
            "parity gate",
        ),
        (
            lambda r: r["artifact"].update(path="elsewhere.npz"),
            "unexpected output path",
        ),
    ]:
        bad = copy.deepcopy(receipt)
        change(bad)
        with pytest.raises(ValueError, match=error):
            D.validate_receipt(bad, spec["runs"][0], spec, job)


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda a: a.update(baseline_logits=a["baseline_logits"][:, :1]), "shape"),
        (
            lambda a: a.update(baseline_logits=a["baseline_logits"].astype(np.float64)),
            "dtype",
        ),
        (
            lambda a: a["control_logits"].__setitem__((1, 0, 0), 0),
            "Unavailable controls",
        ),
        (
            lambda a: a["control_logits"].__setitem__((0, 0, 0), np.nan),
            "Available controls",
        ),
        (lambda a: a["control_logits"].__setitem__((0, 0, 1), 1), "No-op control"),
        (
            lambda a: a["intervention_logits"].__setitem__((0, 1), 1),
            "No-op intervention",
        ),
        (
            lambda a: a["baseline_attention"].__setitem__((0, 0, 0, 0), 1.1),
            "probabilities",
        ),
    ],
)
def test_collection_rejects_semantic_corruption_even_with_matching_array_hashes(
    scope, mutation, error
):
    spec, expression = scope
    receipt, arrays, _, active, controls = evidence(
        spec, expression, job_and_ledger()[0]
    )
    mutation(arrays)
    receipt["artifact"]["arrays"] = array_metadata(arrays)
    with pytest.raises(ValueError, match=error):
        D.validate_arrays(
            arrays, receipt["artifact"], spec["runs"][0], active, controls, expression
        )


@pytest.fixture
def dispatch(scope, monkeypatch):
    spec, expression = scope
    root = D.ROOT
    spec_path = root / "results/interpretability/fixture/analysis_spec.json"
    D.F.write_once(spec_path, spec)
    ledger_path = root / "results/phase7/modal_usage.json"
    D.F.write_once(ledger_path, ledger())
    D.F.write_once(
        root / "results/phase7/pbmc-replication/finalization.json",
        {"status": "complete", "selection_path": spec["selection_path"]},
    )
    D.F.write_once(
        root / "results/interpretability/pricing-2026-11-30.json",
        {
            "verified_date": date.today().isoformat(),
            "t4_rate": B.GPU_RATES["T4"],
            "cpu_rate": B.CPU_RATE,
            "memory_rate": B.RAM_RATE,
        },
    )
    monkeypatch.setattr(D.S, "validate", lambda path: spec)
    monkeypatch.setattr(
        D,
        "inputs_for",
        lambda *a: {
            D.F.relative(spec_path): D.F.sha256(spec_path),
            D.F.relative(ledger_path): D.F.sha256(ledger_path),
        },
    )
    monkeypatch.setattr(D.subprocess, "check_output", lambda *a, **kw: "[]")
    calls, remote = [], {}
    options = {
        "fail_staging": False,
        "duplicate_receipts": False,
        "corrupt_arrays": False,
    }

    def run(command, **kwargs):
        calls.append(command)
        operation = command[1:3]
        if operation == ["volume", "create"]:
            assert B.accounting(D.F.read_json(ledger_path))["running_workers"] == 0
        elif operation == ["volume", "put"]:
            if options["fail_staging"]:
                raise subprocess.CalledProcessError(1, command)
            remote[command[5].lstrip("/")] = Path(command[4]).read_bytes()
        elif command[1] == "run":
            job_path = root / command[-1]
            job = D.F.read_json(job_path)
            M.validate_job(job, D.F.read_json(ledger_path))
            assert D.F.sha256(ledger_path) == job["inputs"][D.F.relative(ledger_path)]
            receipts = []
            for entry in spec["runs"]:
                receipt, arrays, data, _, _ = evidence(spec, expression, job, entry)
                if options["corrupt_arrays"]:
                    arrays["control_logits"][1, 0, 0] = 0
                    stream = io.BytesIO()
                    np.savez_compressed(stream, **arrays)
                    data = stream.getvalue()
                    receipt["artifact"]["sha256"] = hashlib.sha256(data).hexdigest()
                    receipt["artifact"]["arrays"] = array_metadata(arrays)
                path = D.F.relative(
                    D.W.directory(spec) / f"fold{entry['run']['fold']}.json"
                )
                remote[path] = json.dumps(receipt).encode()
                remote[receipt["artifact"]["path"]] = data
                receipts.append(
                    {
                        "path": path,
                        "sha256": hashlib.sha256(remote[path]).hexdigest(),
                        "artifact": receipt["artifact"],
                    }
                )
            if options["duplicate_receipts"]:
                receipts.append(copy.deepcopy(receipts[0]))
            outcome = {
                "schema_version": 1,
                "job_id": job["job_id"],
                "job_sha256": D.F.sha256(job_path),
                "status": "complete",
                "error": None,
                "spec_sha256": job["spec_sha256"],
                "reservation": job["reservation"],
                "receipts": receipts,
                "runtime": {
                    "elapsed_seconds": 10,
                    "gpu": "Tesla T4",
                    "torch": "2.9.1+cu126",
                    "timeout_seconds": M.TIMEOUT,
                    "cpu": 2,
                    "memory_gib": 8,
                },
            }
            remote[f"results/interpretability/jobs/{job['job_id']}.outcome.json"] = (
                json.dumps(outcome).encode()
            )
            kwargs["stdout"].write("app ap-fixture\n")
            kwargs["stdout"].flush()
        elif operation == ["volume", "get"]:
            Path(command[5]).write_bytes(remote[command[4].lstrip("/")])
        elif operation == ["volume", "delete"]:
            assert (
                D.F.read_json(ledger_path)["replication_budget"]["reservations"][-1][
                    "status"
                ]
                == "complete"
            )
            assert all(
                (D.W.directory(spec) / f"fold{i}.npz").exists() for i in (1, 2, 3)
            )
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(D.subprocess, "run", run)
    return spec_path, ledger_path, calls, options


def test_complete_dispatch_collects_validates_then_deletes_only_its_volume(dispatch):
    spec_path, ledger_path, calls, _ = dispatch
    result = D.execute(spec_path, modal_command="mock-modal")
    journal = D.F.read_json(result)
    assert journal["status"] == "complete" and journal["volume_deleted"]
    assert B.accounting(D.F.read_json(ledger_path))["running_workers"] == 0
    assert sum(c[1] == "run" for c in calls) == 1
    deletes = [c for c in calls if c[1:3] == ["volume", "delete"]]
    assert deletes == [["mock-modal", "volume", "delete", M.VOLUME_NAME, "--yes"]]


def test_bad_inputs_do_not_change_the_ledger_or_launch_storage(dispatch, monkeypatch):
    spec_path, ledger_path, calls, _ = dispatch
    before = ledger_path.read_bytes()

    def failed(*args):
        raise ValueError("Input identity mismatch")

    monkeypatch.setattr(D, "inputs_for", failed)
    with pytest.raises(ValueError, match="Input identity"):
        D.execute(spec_path, modal_command="mock-modal")
    assert ledger_path.read_bytes() == before and calls == []


def test_staging_failure_never_marks_or_launches_a_gpu_worker(dispatch):
    spec_path, ledger_path, calls, options = dispatch
    options["fail_staging"] = True
    with pytest.raises(subprocess.CalledProcessError):
        D.execute(spec_path, modal_command="mock-modal")
    current = D.F.read_json(ledger_path)
    assert B.accounting(current)["running_workers"] == 0
    assert current["replication_budget"]["reservations"][-1]["status"] == "reserved"
    assert not any(c[1] == "run" for c in calls)
    assert not any(c[1:3] == ["volume", "delete"] for c in calls)


@pytest.mark.parametrize(
    "option,error",
    [("duplicate_receipts", "duplicate"), ("corrupt_arrays", "Unavailable controls")],
)
def test_collection_failure_retains_full_reservation_and_remote_evidence(
    dispatch, option, error
):
    spec_path, ledger_path, calls, options = dispatch
    options[option] = True
    with pytest.raises(ValueError, match=error):
        D.execute(spec_path, modal_command="mock-modal")
    current = D.F.read_json(ledger_path)
    assert current["replication_budget"]["reservations"][-1]["status"] == "running"
    assert not any(c[1:3] == ["volume", "delete"] for c in calls)
    journal = D.F.read_json(
        D.ROOT / "results/interpretability/jobs/interpret-fixture.dispatch.json"
    )
    assert journal["status"] == "failed"
