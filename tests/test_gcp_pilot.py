"""The launcher's plan, preflight and commands, and the collector feeding `final_v2.freeze_selection` from a local
directory standing in for the bucket that a real driver run filled."""
import importlib.util
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ml4fg import final_eval as F, gcp_budget as G
from ml4fg.paths import ROOT
from test_gcp_driver import REPORTS, RUNS, dump, driver, python, synthetic, tree, vm_tree  # noqa: F401

SPEC = importlib.util.spec_from_file_location("gcp_pilot", ROOT / "scripts/gcp_pilot.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def build(protocol, ledger, runs, store, path):
    plan = P.build_plan(protocol, P.PROTOCOL, P.sha256_bytes(dump(protocol).encode()), ledger, runs, str(store),
                        "fixture", "0" * 64, datetime(2026, 12, 11, tzinfo=timezone.utc))
    path.write_text(dump(plan))
    return plan, F.sha256(path)


def test_the_pilot_order_runs_xchrom_first_then_the_transformers_by_variant():
    protocol = F.read_json(ROOT / P.PROTOCOL)
    assert [F.run_key(r) for r in P.pilot_order(protocol)] == [
        "fold1/xchrom_tf/seed0/v2-size30-deviation", "fold1/xchrom_tf/seed0/v2-size30-plain",
        "fold1/xchrom_tf/seed0/v2-size10-deviation",
        "fold1/main_reg/seed0/v2-size30-deviation", "fold1/adaln_reg/seed0/v2-size30-deviation",
        "fold1/main_reg/seed0/v2-size30-plain", "fold1/adaln_reg/seed0/v2-size30-plain",
        "fold1/main_reg/seed0/v2-size10-deviation", "fold1/adaln_reg/seed0/v2-size10-deviation"]


@pytest.fixture
def pilot(tmp_path):
    protocol, ledger = F.read_json(ROOT / P.PROTOCOL), F.read_json(ROOT / P.LEDGER)
    plan, digest = build(protocol, ledger, P.pilot_order(protocol), P.STORE, tmp_path / "plan.json")
    return ledger, plan, digest


def test_the_pilot_plan_reserves_every_run_at_its_cap(pilot):
    _, plan, _ = pilot
    assert [r["max_hours"] for r in plan["runs"]] == [0.6] * 3 + [4.0] * 4 + [6.0] * 2
    assert plan["worst_case"]["vm_hours"] == pytest.approx(36.8)
    assert plan["worst_case"]["total_usd"] == pytest.approx(20.6260728)
    assert sorted({k.rsplit("/", 1)[0] for k in plan["inputs"]}) == [
        "data/processed/pbmc_v2/size10/fold1", "data/processed/pbmc_v2/size30/fold1"] and len(plan["inputs"]) == 10


def test_the_launch_commands_change_scheduling_only_after_upload_and_admission(pilot, tmp_path):
    ledger, plan, digest = pilot
    commands = P.launch_commands(plan, tmp_path / "plan.json", digest, tmp_path / "code.tar.gz", "python3")
    steps = [c.get("argv", ["admit"])[:4] for c in commands]
    assert steps[0] == ["gcloud", "compute", "instances", "describe"] and commands[0]["expect"] == "TERMINATED"
    assert steps.index(["admit"]) < steps.index(["gcloud", "compute", "instances", "set-scheduling"]) < \
        steps.index(["gcloud", "compute", "instances", "start"]) < steps.index(["gcloud", "compute", "ssh", "ml4fg-t4"])
    assert sum(s[:3] == ["gcloud", "storage", "cp"] for s in steps) == len(plan["inputs"]) + 2 == 12
    scheduling = next(c["argv"] for c in commands if "set-scheduling" in c.get("argv", []))
    assert scheduling[4:] == ["ml4fg-t4", "--project=ml4fg-scatac", "--zone=us-central1-a",
                              "--provisioning-model=STANDARD", "--clear-max-run-duration",
                              "--clear-instance-termination-action", "--maintenance-policy=TERMINATE",
                              "--no-restart-on-failure"]
    ssh = commands[-1]
    assert "--tunnel-through-iap" in ssh["argv"]
    lines = ssh["stdin"].splitlines()
    assert lines[2] == f"sudo shutdown -P +{math.ceil(plan['worst_case']['vm_hours'] * 60)}" == "sudo shutdown -P +2208"
    assert f"--plan-sha256 {digest}" in ssh["stdin"] and "sha256sum -c -" in ssh["stdin"]


def test_execute_admits_before_the_vm_starts_and_stops_it_when_the_driver_fails_to_start(pilot, tmp_path):
    ledger, plan, digest = pilot
    commands = P.launch_commands(plan, tmp_path / "plan.json", digest, tmp_path / "code.tar.gz", "python3")
    ledger_path = tmp_path / "ledger.json"
    calls = []

    def runner(argv, stdin):
        calls.append(argv[:4])
        if argv[2:4] == ["instances", "start"]:
            assert F.read_json(ledger_path)["plans"][0]["plan_id"] == plan["plan_id"]
        if argv[:3] == ["gcloud", "compute", "ssh"]:
            raise subprocess.CalledProcessError(255, argv)
        return "TERMINATED\n" if "describe" in argv else ""

    with pytest.raises(subprocess.CalledProcessError):
        P.execute(commands, ledger_path, ledger, plan, runner)
    assert calls[-1] == ["gcloud", "compute", "instances", "stop"]
    assert ["git", "-C", str(ROOT), "archive"] not in calls

    calls.clear()
    with pytest.raises(ValueError, match="got 'RUNNING'"):
        P.execute(commands, tmp_path / "other.json", ledger, plan, lambda argv, stdin: calls.append(argv) or "RUNNING")
    assert len(calls) == 1 and not (tmp_path / "other.json").exists()


def test_preflight_refuses_a_draft_protocol_and_a_plan_past_the_credit_cap(pilot):
    ledger, plan, _ = pilot
    protocol = F.read_json(ROOT / P.PROTOCOL)
    checks = {name: (ok, detail) for name, ok, detail in P.preflight(protocol, ROOT / P.PROTOCOL, {}, ledger, plan)}
    assert checks["protocol frozen"][0] is (protocol["status"] == "frozen") and checks["credit"][0] is True
    spent = ledger | {"spent_before_usd": 10.0}
    checks = {name: (ok, detail) for name, ok, detail in P.preflight(protocol, ROOT / P.PROTOCOL, {}, spent, plan)}
    assert checks["credit"][0] is False and "exceeds the $30 cap" in checks["credit"][1]


def test_the_head_fingerprints_cover_the_files_the_protocol_fingerprints():
    assert set(P.head_fingerprints()) == set(F.source_fingerprints())


def test_the_collector_rebuilds_the_results_layout_for_freeze_selection(synthetic, tmp_path):
    base, protocol = synthetic
    ledger = F.read_json(ROOT / P.LEDGER)
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    specs = {F.run_key(r): r for r in protocol["pilot_matrix"]}
    plan, digest = build(protocol, ledger, [specs[k] for k in RUNS], bucket, tmp_path / "plan.json")
    ran = subprocess.run(driver(vm, bucket, tmp_path / "plan.json", digest, marks), cwd=vm, capture_output=True,
                         text=True, timeout=900, env=os.environ | {"PYTHONPATH": str(vm / "src")})
    assert ran.returncode == 0, ran.stdout + ran.stderr

    mac = tree(tmp_path / "mac", base, protocol, G.admit(ledger, plan))
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                                                 "commit", "-qm", "fixture"]):
        subprocess.run(["git", *args], cwd=mac, check=True)
    collect = [mac / "scripts/gcp_pilot.py", "collect", "--plan-id", plan["plan_id"], "--store", bucket]
    collected = python(mac, *collect)
    assert collected.returncode == 0, collected.stderr
    assert json.loads(collected.stdout)["collected"] == RUNS and json.loads(collected.stdout)["plan_closed"] is True
    manifest = json.loads((mac / "results/phase7/pbmc-v2/run_manifest.json").read_text())
    entries = {F.run_key(e): e for e in manifest["runs"]}
    on_vm = {F.run_key(e): e for e in json.loads((vm / "results/phase7/pbmc-v2/run_manifest.json").read_text())["runs"]}
    for key, path in zip(RUNS, REPORTS):
        assert entries[key]["report_path"] == str(path) and (mac / path).read_bytes() == (bucket / path).read_bytes()
        assert F.sha256(mac / entries[key]["checkpoint_path"]) == entries[key]["checkpoint_sha256"]
        assert entries[key]["status"] == "complete" and entries[key]["resources"]["reservation"]["run_key"] == key
        assert entries[key]["resources"]["reservation"]["status"] == on_vm[key]["resources"]["reservation"]["status"] \
            == "used"
        with pytest.raises(ValueError, match="not available for execution"):
            G.validate_reservation(entries[key]["resources"]["reservation"], run_key=key)
    assert entries["fold1/xchrom_tf/seed0/v2-size30-plain"]["status"] == "planned"
    closed = json.loads((mac / P.LEDGER).read_text())["plans"][0]
    assert closed["status"] == "closed" and closed["measured"]["vm_hours"] > 0.05
    frozen = python(mac, "-c", "from ml4fg import final_v2 as V; print(V.freeze_selection("
                    "'results/final/protocol-v2.json', 'results/phase7/pbmc-v2/run_manifest.json', 'gcp-smoke', "
                    "allow_incomplete=True))")
    assert frozen.returncode == 0, frozen.stderr
    selection = json.loads(Path(frozen.stdout.strip()).read_text())
    assert [F.run_key(r) for r in selection["runs"]] == RUNS
    assert [m["run"] for m in selection["missing"]] == ["fold1/xchrom_tf/seed0/v2-size30-plain"]

    repeat = python(mac, *collect)
    assert repeat.returncode == 0 and json.loads((mac / P.LEDGER).read_text())["plans"][0] == closed
    checkpoint = Path(entries[RUNS[0]]["checkpoint_path"])
    (mac / checkpoint).unlink()
    original = (bucket / checkpoint).read_bytes()
    (bucket / checkpoint).write_bytes(b"corrupt")
    corrupt = python(mac, *collect)
    assert corrupt.returncode == 2 and "Checkpoint hash differs from its report" in corrupt.stderr
    assert not (mac / checkpoint).exists()
    (bucket / checkpoint).write_bytes(original)
    (mac / REPORTS[1]).write_text("{}\n")
    again = python(mac, *collect)
    assert again.returncode == 2 and "Refusing to replace a different local file" in again.stderr
