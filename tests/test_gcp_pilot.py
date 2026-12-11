"""The launcher's plan, preflight and commands, and the collector feeding `final_v2.freeze_selection` from a local
directory standing in for the bucket that a real driver run filled."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ml4fg import final_eval as F, gcp_budget as G
from ml4fg.paths import ROOT
from test_gcp_driver import REPORTS, RUNS, dump, driver, python, synthetic, tree, vm_tree  # noqa: F401

SPEC = importlib.util.spec_from_file_location("gcp_pilot", ROOT / "scripts/gcp_pilot.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
STOP = ["gcloud", "compute", "instances", "stop"]
START = ["gcloud", "compute", "instances", "start"]
SCHEDULING = {"automaticRestart": False, "onHostMaintenance": "TERMINATE", "provisioningModel": "STANDARD"}
# ml4fg-t4 as `gcloud compute instances describe --format=json(scheduling)` showed it on 2026-12-11.
SPOT = SCHEDULING | {"instanceTerminationAction": "STOP", "maxRunDuration": {"nanos": 0, "seconds": "14400"},
                     "preemptible": True, "provisioningModel": "SPOT"}
BOOTSTRAP = "bash -s"


def build(protocol, ledger, runs, store, path):
    plan = P.build_plan(protocol, P.PROTOCOL, P.sha256_bytes(dump(protocol).encode()), ledger, runs, str(store),
                        "fixture", "0" * 64, datetime(2026, 12, 11, tzinfo=timezone.utc))
    path.write_text(dump(plan))
    return plan, F.sha256(path)


def label(argv):
    """What a command does: its verb, or for ssh the remote command."""
    if argv[:3] == ["gcloud", "compute", "ssh"]:
        return argv[-1]
    return argv[2] if argv[:2] == ["gcloud", "storage"] else argv[3]


def gcp(calls, fail=None, scheduling=SCHEDULING):
    """A runner standing in for gcloud: it records each argv, raises what `fail` raises, answers the scheduling
    describe with `scheduling` and the status describe with TERMINATED."""
    def runner(argv, stdin):
        calls.append(argv)
        if fail is not None:
            fail(argv)
        if "--format=json(scheduling)" in argv:
            return json.dumps({"scheduling": scheduling})
        return "TERMINATED\n" if "describe" in argv else ""
    return runner


def fails_on(predicate, exc):
    def fail(argv):
        if predicate(argv):
            raise exc
    return fail


def fake_gcloud(tmp_path, status):
    """A `gcloud` first on PATH that logs its arguments to `gcloud-calls` and prints the file `vm-status`."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "vm-status").write_text(status + "\n")
    script = tmp_path / "bin/gcloud"
    script.write_text(f'#!/bin/sh\necho "$*" >> {tmp_path / "gcloud-calls"}\ncat {tmp_path / "vm-status"}\n')
    script.chmod(0o755)
    return {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"}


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
    plan, digest = build(protocol, ledger, P.pilot_order(protocol), tmp_path / "bucket", tmp_path / "plan.json")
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
    steps = [label(c["argv"]) if "argv" in c else c["step"] for c in commands]
    assert commands[0]["check"]("TERMINATED\n") and not commands[0]["check"]("RUNNING\n")
    assert steps == ["describe", "archive"] + ["cp"] * (len(plan["inputs"]) + 2) + [
        "admit the plan to the credit ledger", "set-scheduling", "describe", "add-metadata",
        "count the start in the ledger", "start", "true", BOOTSTRAP] and len(plan["inputs"]) == 10
    flags = ["ml4fg-t4", "--project=ml4fg-scatac", "--zone=us-central1-a"]
    assert commands[15]["argv"][4:] == flags + ["--provisioning-model=STANDARD", "--no-preemptible",
                                                "--clear-max-run-duration", "--clear-instance-termination-action",
                                                "--maintenance-policy=TERMINATE", "--no-restart-on-failure"]
    assert commands[17]["argv"][4:] == flags + ["--metadata=startup-script=#!/bin/bash\nshutdown -P +15"]
    assert commands[-2]["retry"] == 10 and commands[-2]["argv"][3:] == flags + ["--tunnel-through-iap", "--command", "true"]
    lines = commands[-1]["stdin"].splitlines()
    assert lines[2:4] == ["for i in $(seq 30); do sudo test -f /run/systemd/shutdown/scheduled && break; sleep 10; done",
                          "sudo test -f /run/systemd/shutdown/scheduled"]
    assert not [line for line in lines if "shutdown -P" in line and "--deadline" not in line]
    assert f"--plan-sha256 {digest}" in commands[-1]["stdin"] and "sha256sum -c -" in commands[-1]["stdin"]


def test_execute_admits_before_the_vm_starts_and_stops_it_when_the_driver_fails_to_start(pilot, tmp_path):
    ledger, plan, digest = pilot
    commands = P.launch_commands(plan, tmp_path / "plan.json", digest, tmp_path / "code.tar.gz", "python3")
    ledger_path = tmp_path / "ledger.json"
    calls = []

    def fail(argv):
        if argv[:4] == START:
            assert [(p["plan_id"], p["status"], p["starts"]) for p in F.read_json(ledger_path)["plans"]] == \
                [(plan["plan_id"], "admitted", 1)]
        if argv[-1] == BOOTSTRAP:
            raise subprocess.CalledProcessError(255, argv)

    with pytest.raises(subprocess.CalledProcessError):
        P.execute(commands, ledger_path, ledger, plan, gcp(calls, fail))
    assert calls[-1][:4] == STOP and [label(c) for c in calls].count(BOOTSTRAP) == 1
    assert ["git", "-C", str(ROOT), "archive"] not in [c[:4] for c in calls]

    calls.clear()
    with pytest.raises(ValueError, match="got 'RUNNING'"):
        P.execute(commands, tmp_path / "other.json", ledger, plan, lambda argv, stdin: calls.append(argv) or "RUNNING")
    assert len(calls) == 1 and not (tmp_path / "other.json").exists()


@pytest.mark.parametrize("fail", [fails_on(lambda argv: argv[-1] == BOOTSTRAP, KeyboardInterrupt()),
                                  fails_on(lambda argv: argv[:4] == START, subprocess.CalledProcessError(1, "start"))],
                         ids=["ctrl-c during the bootstrap", "a start that fails after the VM booted"])
def test_execute_stops_the_vm_on_an_interrupt_and_on_a_start_that_fails(pilot, tmp_path, fail):
    ledger, plan, digest = pilot
    commands = P.launch_commands(plan, tmp_path / "plan.json", digest, tmp_path / "code.tar.gz", "python3")
    calls = []
    with pytest.raises((KeyboardInterrupt, subprocess.CalledProcessError)):
        P.execute(commands, tmp_path / "ledger.json", ledger, plan, gcp(calls, fail))
    assert calls[-1][:4] == STOP


def test_a_sigterm_to_the_launcher_during_the_bootstrap_stops_the_vm(pilot, tmp_path):
    ledger, plan, digest = pilot
    (tmp_path / "ledger-in.json").write_text(dump(ledger))
    script = tmp_path / "launcher.py"
    script.write_text(f"""
import importlib.util, json, time
spec = importlib.util.spec_from_file_location("gcp_pilot", {str(ROOT / 'scripts/gcp_pilot.py')!r})
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
plan = json.load(open({str(tmp_path / 'plan.json')!r}))
commands = P.launch_commands(plan, {str(tmp_path / 'plan.json')!r}, {digest!r}, {str(tmp_path / 'c.tgz')!r}, "python3")
log = open({str(tmp_path / 'calls.txt')!r}, "a", buffering=1)
def runner(argv, stdin):
    log.write(" ".join(argv[:4]) + "\\n")
    if argv[-1] == "bash -s":
        time.sleep(60)
    if "--format=json(scheduling)" in argv:
        return {json.dumps({"scheduling": SCHEDULING})!r}
    return "TERMINATED" if "describe" in argv else ""
P.execute(commands, {str(tmp_path / 'ledger.json')!r}, json.load(open({str(tmp_path / 'ledger-in.json')!r})), plan,
          runner)
""")
    child = subprocess.Popen([sys.executable, "-s", str(script)], env=os.environ | {"PYTHONPATH": str(ROOT / "src")},
                             stderr=subprocess.DEVNULL)
    calls = tmp_path / "calls.txt"
    end = time.monotonic() + 60
    while not calls.exists() or calls.read_text().splitlines().count("gcloud compute ssh ml4fg-t4") < 2:
        assert time.monotonic() < end and child.poll() is None, "the launcher never reached the bootstrap"
        time.sleep(0.05)
    time.sleep(0.2)
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=30) == 128 + signal.SIGTERM
    assert calls.read_text().splitlines()[-1] == "gcloud compute instances stop"


def test_the_launcher_waits_for_ssh_and_stops_the_vm_when_it_never_comes(pilot, tmp_path):
    ledger, plan, digest = pilot
    commands = P.launch_commands(plan, tmp_path / "plan.json", digest, tmp_path / "code.tar.gz", "python3")
    probes, sleeps = [], []

    def flaky(argv):
        if argv[-1] == "true":
            probes.append(argv)
            if len(probes) < 3:
                raise subprocess.CalledProcessError(255, argv)

    calls = []
    P.execute(commands, tmp_path / "a.json", ledger, plan, gcp(calls, flaky), sleep=sleeps.append)
    assert [label(c) for c in calls][-5:] == ["start", "true", "true", "true", BOOTSTRAP] and sleeps == [30, 30]
    calls.clear()
    with pytest.raises(subprocess.CalledProcessError):
        P.execute(commands, tmp_path / "b.json", ledger, plan,
                  gcp(calls, fails_on(lambda argv: argv[-1] == "true", subprocess.CalledProcessError(255, "ssh"))),
                  sleep=lambda seconds: None)
    assert [label(c) for c in calls][-12:] == ["start"] + ["true"] * 10 + ["stop"]


def test_a_restart_sets_and_checks_standard_scheduling_and_a_boot_deadline_before_it_starts(pilot, tmp_path):
    ledger, plan, _ = pilot
    admitted = G.admit(ledger, plan)
    restart = P.start_commands(plan, "0" * 64, "python3")
    calls = []
    with pytest.raises(ValueError, match="must be STANDARD, not preemptible"):
        P.execute(restart, tmp_path / "spot.json", admitted, plan, gcp(calls, scheduling=SPOT))
    assert [label(c) for c in calls] == ["set-scheduling", "describe"] and "--no-preemptible" in calls[0]
    calls.clear()
    P.execute(restart, tmp_path / "ledger.json", admitted, plan, gcp(calls))
    assert [label(c) for c in calls] == ["set-scheduling", "describe", "add-metadata", "start", "true", BOOTSTRAP]
    assert calls[2][-1] == "--metadata=startup-script=#!/bin/bash\nshutdown -P +15"
    assert F.read_json(tmp_path / "ledger.json")["plans"][0]["starts"] == 1


def test_a_restart_names_the_uploaded_plan_hash_after_starts_were_counted(pilot, tmp_path, capsys):
    ledger, plan, digest = pilot
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(dump(G.count_start(G.admit(ledger, plan), plan["plan_id"])))
    assert P.main(["--ledger", str(ledger_path), "launch", "--restart", plan["plan_id"]]) == 0
    assert f"--plan-sha256 {digest} " in capsys.readouterr().out


def test_preflight_refuses_a_store_that_holds_a_driver_status(pilot, tmp_path):
    ledger, plan, _ = pilot
    protocol = F.read_json(ROOT / P.PROTOCOL)

    def store_check():
        return next(ok for name, ok, _ in P.preflight(protocol, ROOT / P.PROTOCOL, {}, ledger, plan)
                    if name == "store holds no other plan's status")

    assert store_check() is True
    (tmp_path / "bucket/driver").mkdir(parents=True)
    (tmp_path / "bucket/driver/status.json").write_text(dump({"plan_id": "earlier"}))
    assert store_check() is False


@pytest.fixture
def closing(synthetic, tmp_path):
    """A Mac tree whose ledger holds one admitted plan with two counted starts, a bucket with no driver status yet,
    and a fake gcloud whose describe prints the file `vm-status` (RUNNING to begin with)."""
    base, protocol = synthetic
    ledger = F.read_json(ROOT / P.LEDGER)
    specs = {F.run_key(r): r for r in protocol["pilot_matrix"]}
    plan, _ = build(protocol, ledger, [specs[RUNS[0]]], tmp_path / "bucket", tmp_path / "plan.json")
    counted = G.count_start(G.count_start(G.admit(ledger, plan), plan["plan_id"]), plan["plan_id"])
    mac = tree(tmp_path / "mac", base, protocol, counted, data=False)
    (tmp_path / "bucket/driver").mkdir(parents=True)
    env = fake_gcloud(tmp_path, "RUNNING")

    def collect(*extra):
        return python(mac, mac / "scripts/gcp_pilot.py", "collect", "--plan-id", plan["plan_id"], *extra, env=env)

    return collect, lambda: F.read_json(mac / P.LEDGER)["plans"][0]


def test_collect_keeps_a_failed_plan_open_and_closes_it_with_final_only_once_the_vm_is_stopped(closing, tmp_path):
    collect, ledger_plan = closing
    sessions = [{"started_at": "2026-12-11T00:00:00+00:00", "last_seen_at": "2026-12-11T03:00:00+00:00",
                 "ended_at": "2026-12-11T03:00:00+00:00"}]
    (tmp_path / "bucket/driver/status.json").write_text(dump({"plan_id": ledger_plan()["plan_id"], "state": "failed",
                                                              "sessions": sessions, "runs": {}}))
    kept = collect()
    assert kept.returncode == 0 and json.loads(kept.stdout)["plan_closed"] is False, kept.stderr
    assert ledger_plan()["status"] == "admitted" and ledger_plan()["measured"]["vm_hours"] == pytest.approx(3.05 + 0.3)
    assert not (tmp_path / "gcloud-calls").exists()
    running = collect("--final")
    assert running.returncode == 2 and "The VM is RUNNING, not TERMINATED" in running.stderr
    assert ledger_plan()["status"] == "admitted"
    (tmp_path / "vm-status").write_text("TERMINATED\n")
    closed = collect("--final")
    assert closed.returncode == 0 and json.loads(closed.stdout)["plan_closed"] is True, closed.stderr
    assert ledger_plan()["status"] == "closed"
    assert (tmp_path / "gcloud-calls").read_text().splitlines() == [
        "compute instances describe ml4fg-t4 --project=ml4fg-scatac --zone=us-central1-a --format=value(status)"] * 2


def test_collect_final_closes_a_plan_whose_driver_never_ran_at_its_boot_deadlines(closing, tmp_path):
    collect, ledger_plan = closing
    missing = collect()
    assert missing.returncode == 2 and "The store has no driver status" in missing.stderr
    (tmp_path / "vm-status").write_text("TERMINATED\n")
    closed = collect("--final")
    assert closed.returncode == 0, closed.stderr
    assert ledger_plan()["status"] == "closed" and ledger_plan()["measured"]["vm_hours"] == pytest.approx(2 * 0.3)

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
    gcloud = fake_gcloud(tmp_path, "TERMINATED")
    collected = python(mac, *collect, env=gcloud)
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

    repeat = python(mac, *collect, env=gcloud)
    assert repeat.returncode == 0 and json.loads((mac / P.LEDGER).read_text())["plans"][0] == closed
    checkpoint = Path(entries[RUNS[0]]["checkpoint_path"])
    (mac / checkpoint).unlink()
    original = (bucket / checkpoint).read_bytes()
    (bucket / checkpoint).write_bytes(b"corrupt")
    corrupt = python(mac, *collect, env=gcloud)
    assert corrupt.returncode == 2 and "Checkpoint hash differs from its report" in corrupt.stderr
    assert not (mac / checkpoint).exists()
    (bucket / checkpoint).write_bytes(original)
    (mac / REPORTS[1]).write_text("{}\n")
    again = python(mac, *collect, env=gcloud)
    assert again.returncode == 2 and "Refusing to replace a different local file" in again.stderr
