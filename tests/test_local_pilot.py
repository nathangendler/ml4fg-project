"""The v2 pilot on the owner's Mac: per-device caps, the local reservation in `run_one`, MPS through the CLI, and
`scripts/local_pilot.py` against a stub CLI, with every path under the test's directory."""
import copy
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from ml4fg import final_eval as F, final_runs as R, final_v2 as V
from ml4fg.paths import ROOT
from test_gcp_driver import clean_ledger, python, synthetic, tree  # noqa: F401 (synthetic is a fixture)

VARIANTS = [(30, False), (30, True), (10, True)]
ORDER = ["fold1/xchrom_tf/seed0/v2-size30-deviation", "fold1/xchrom_tf/seed0/v2-size30-plain",
         "fold1/xchrom_tf/seed0/v2-size10-deviation",
         "fold1/main_reg/seed0/v2-size30-deviation", "fold1/adaln_reg/seed0/v2-size30-deviation",
         "fold1/main_reg/seed0/v2-size30-plain", "fold1/adaln_reg/seed0/v2-size30-plain",
         "fold1/main_reg/seed0/v2-size10-deviation", "fold1/adaln_reg/seed0/v2-size10-deviation"]
FINAL = ["fold2/xchrom_tf/seed0/v2-size30-plain", "fold3/xchrom_tf/seed0/v2-size30-plain",
         "fold2/main_reg/seed0/v2-size30-plain", "fold2/adaln_reg/seed0/v2-size30-plain",
         "fold3/main_reg/seed0/v2-size30-plain", "fold3/adaln_reg/seed0/v2-size30-plain"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frozen():
    return {"schema_version": 2, "experiment_id": "pbmc-v2", "status": "frozen", "selection": V.SELECTION,
            "data": {f"size{s}/fold{k}": {"files": {}, "identity": {}} for s in V.SIZES for k in (1, 2, 3)},
            "pilot_matrix": [{"fold": 1, "model": m, "seed": 0, "variant": {"data": "v2", "size": s, "deviation": d}}
                             for s, d in VARIANTS for m in V.MODELS],
            "final_matrix": {"variant": None},
            "caps_hours": {"t4": {m: {"30": 4.0, "10": 6.0} for m in V.MODELS},
                           "mps": {m: {"30": 7.4, "10": 11.1} for m in V.MODELS}},
            "training": {"patience": 10, "data_seed": 0, "max_passes": 50, "completion_rule": "budget_allowed",
                         "source_sha256": F.source_fingerprints()}}


def test_the_protocol_caps_each_run_per_device_and_refuses_any_other_device():
    protocol = F.read_json(ROOT / "results/final/protocol-v2.json")
    caps = {(F.run_key(r), d): V.cap_hours(protocol, r, d) for r in protocol["pilot_matrix"] for d in ("t4", "mps")}
    expected = {"main_reg": {30: (4.0, 7.4), 10: (6.0, 11.1)}, "adaln_reg": {30: (4.0, 7.4), 10: (6.0, 11.1)},
                "xchrom_tf": {30: (0.6, 0.6), 10: (0.6, 0.6)}}
    for run in protocol["pilot_matrix"]:
        assert (caps[F.run_key(run), "t4"], caps[F.run_key(run), "mps"]) == \
            expected[run["model"]][run["variant"]["size"]]
    for device in ("cuda", "cpu", "T4"):
        with pytest.raises(ValueError, match="No max_hours caps for device"):
            V.cap_hours(protocol, protocol["pilot_matrix"][0], device)


def test_run_one_admits_a_local_reservation_only_at_its_device_cap(frozen, monkeypatch):
    run = next(r for r in frozen["pilot_matrix"] if r["model"] == "main_reg" and r["variant"]["size"] == 30)
    key = F.run_key(run)

    def with_reservation(reservation):
        return run | {"resources": {"reservation": reservation, "max_hours": reservation["max_hours"]}}

    def loaded(*args, **kwargs):
        raise RuntimeError("past every guard")

    monkeypatch.setattr(V, "load", loaded)
    with pytest.raises(RuntimeError, match="past every guard"):
        R.run_one(frozen, with_reservation(R.local_reservation(key, "mps", 7.4)), device="mps")
    with pytest.raises(ValueError, match="exceeds the protocol cap"):
        R.run_one(frozen, with_reservation(R.local_reservation(key, "mps", 7.5)), device="mps")
    other = R.local_reservation("fold1/adaln_reg/seed0/v2-size30-plain", "mps", 7.4)
    with pytest.raises(ValueError, match="run_key mismatch"):
        R.run_one(frozen, with_reservation(other), device="mps")
    for device in ("cuda", "cpu"):
        with pytest.raises(ValueError, match="device mismatch"):
            R.run_one(frozen, with_reservation(R.local_reservation(key, "mps", 4.0)), device=device)
    used = R.local_reservation(key, "mps", 7.4) | {"status": "used"}
    with pytest.raises(ValueError, match="not available"):
        R.run_one(frozen, with_reservation(used), device="mps")
    v1 = F.read_json(ROOT / "results/final/protocol-replication.json")
    v1_run = {"fold": 1, "model": "main_reg", "seed": 0}
    with pytest.raises(ValueError, match="trains only v2 runs"):
        R.run_one(v1, v1_run | {"resources": {"reservation": R.local_reservation(F.run_key(v1_run), "mps", 4.0),
                                              "max_hours": 4.0}}, device="mps")


def test_the_cli_takes_mps_and_run_one_smokes_on_cpu_or_mps_only(frozen, tmp_path, monkeypatch):
    cli, seen = load_script("final_runs"), []
    monkeypatch.setattr(R, "run_one", lambda protocol, run, **kwargs: seen.append(kwargs["device"]) or {
        "status": "complete", "report_path": "r", "checkpoint_path": "c", "stopped_by": "backstop"})
    assert cli.main(["--protocol", str(ROOT / "results/final/protocol-v2.json"), "--run", ORDER[0], "--device", "mps",
                     "--smoke", "1", "--dir", str(tmp_path / "cli")]) == 0
    assert seen == ["mps"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="CPU or MPS only"):
        R.run_one(frozen, frozen["pilot_matrix"][0], device="cuda", smoke=1, scratch_dir=tmp_path / "cuda")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
@pytest.mark.parametrize("model", V.MODELS)
def test_a_synthetic_smoke_step_trains_each_model_on_mps_in_fp32(frozen, tmp_path, model):
    run = next(r for r in frozen["pilot_matrix"] if r["model"] == model and r["variant"]["deviation"])
    report = R.run_one(frozen, run, device="mps", smoke=1, scratch_dir=tmp_path / model)
    assert report["runtime"]["device"] == "mps" and report["config"]["amp"] is False
    assert report["variant"] == run["variant"] and len(report["history"]) == 1


@pytest.fixture
def pilot(tmp_path, monkeypatch, frozen):
    """The runner with ROOT at tmp_path, a stub CLI as `--python`, and stub caffeinate, poweroff, shutdown, halt,
    reboot and pmset first on PATH, each recording its call under `marks`."""
    runner = load_script("local_pilot")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    protocol = copy.deepcopy(frozen)
    protocol["caps_hours"]["mps"] = {m: {"30": 0.0005, "10": 0.0005} for m in V.MODELS}
    (tmp_path / "results/final").mkdir(parents=True)
    (tmp_path / "results/final/protocol-v2.json").write_text(json.dumps(protocol))
    marks, bin_dir = tmp_path / "marks", tmp_path / "bin"
    marks.mkdir()
    bin_dir.mkdir()
    for name in ("poweroff", "shutdown", "halt", "reboot", "pmset"):
        (bin_dir / name).write_text(f'#!/bin/sh\necho "$@" >> {marks / name}\n')
    (bin_dir / "caffeinate").write_text(f'#!/bin/sh\necho "$$ $@" >> {marks / "caffeinate"}\nexec sleep 60\n')
    stub = tmp_path / "stub_cli.py"
    stub.write_text(STUB.format(marks=marks))
    python = bin_dir / "python"
    python.write_text(f'#!/bin/sh\nexec {sys.executable} -I {stub} "$@"\n')
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    def behave(actions):
        """Each run key's actions, one per attempt: ok, fail (leaves a checkpoint, then exits 1), silent (exits 0
        without a report) or hang."""
        written = json.loads((tmp_path / "results/final/protocol-v2.json").read_text())
        specs = {F.run_key(r): r for r in V.declared_runs(written)}
        rows = {}
        for key, steps in actions.items():
            paths = R.run_paths(protocol, specs[key])
            rows[key] = {"actions": steps, "checkpoint_dir": str(tmp_path / paths["checkpoint_dir"]),
                         "report": str(tmp_path / paths["report_path"])}
        (marks / "behaviour.json").write_text(json.dumps(rows))
        return rows

    def calls():
        lines = (marks / "calls.jsonl").read_text().splitlines() if (marks / "calls.jsonl").exists() else []
        return [json.loads(line) for line in lines]

    yield runner, ["--python", str(python)], behave, calls, marks
    for name in ("stub.pid", "grandchild.pid"):
        if (marks / name).exists():
            try:
                os.kill(int((marks / name).read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


STUB = '''import json, os, subprocess, sys, time
from pathlib import Path
marks = Path("{marks}")
args = sys.argv[1:]
with (marks / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps(args) + "\\n")
if "--dry-run" in args:
    sys.exit(0)
key = args[args.index("--run") + 1]
row = json.loads((marks / "behaviour.json").read_text())[key]
attempt = sum(1 for line in (marks / "calls.jsonl").read_text().splitlines()
              if "--run" in json.loads(line) and json.loads(line)[json.loads(line).index("--run") + 1] == key)
action = row["actions"][attempt - 1]
if action == "ok":
    Path(row["report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(row["report"]).write_text("{{}}")
elif action == "fail":
    Path(row["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(row["checkpoint_dir"]) / "ckpt-000000.pt").write_bytes(b"checkpoint")
    time.sleep(3)
    sys.exit(1)
elif action == "silent":
    sys.exit(0)
else:
    (marks / "stub.pid").write_text(str(os.getpid()))
    child = subprocess.Popen(["sleep", "3600"])
    (marks / "grandchild.pid").write_text(str(child.pid))
    time.sleep(3600)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def run_calls(calls):
    return [c[c.index("--run") + 1] for c in calls() if "--run" in c]


def test_the_runner_trains_every_pilot_run_in_gcp_order_awake_and_never_powers_off(pilot, tmp_path):
    runner, args, behave, calls, marks = pilot
    behave({key: ["ok"] for key in ORDER})
    assert runner.main(args) == 0
    assert "--dry-run" in calls()[0] and run_calls(calls) == ORDER
    for call in calls()[1:]:
        key = call[call.index("--run") + 1]
        assert call[call.index("--device") + 1] == "mps" and "--resume" not in call
        assert json.loads(open(call[call.index("--reservation") + 1]).read()) == {
            "schema_version": 1, "provider": "local", "purpose": "training", "status": "reserved", "run_key": key,
            "device": "mps", "max_hours": 0.0005}
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert status["state"] == "complete" and {r["state"] for r in status["runs"].values()} == {"done"}
    pid, *flags = (marks / "caffeinate").read_text().split()
    assert flags == ["-i", "-s", "-w", str(os.getpid())] and not alive(int(pid))
    assert not any((marks / name).exists() for name in ("poweroff", "shutdown", "halt", "reboot", "pmset"))


def test_the_runner_skips_a_reported_run_and_resumes_one_with_checkpoints(pilot):
    runner, args, behave, calls, _ = pilot
    rows = behave({key: ["ok"] for key in ORDER[:3]})
    os.makedirs(os.path.dirname(rows[ORDER[0]]["report"]))
    open(rows[ORDER[0]]["report"], "w").write("{}")
    os.makedirs(rows[ORDER[1]]["checkpoint_dir"])
    open(os.path.join(rows[ORDER[1]]["checkpoint_dir"], "ckpt-000003.pt"), "wb").write(b"checkpoint")
    assert runner.main(args + ["--runs", ORDER[2], ORDER[1], ORDER[0]]) == 0
    assert run_calls(calls) == ORDER[1:3]
    assert "--resume" in calls()[1] and "--resume" not in calls()[2]


def test_a_hung_retry_is_killed_with_its_group_at_the_bound_from_the_first_attempt(pilot, tmp_path, monkeypatch):
    runner, args, behave, calls, marks = pilot
    monkeypatch.setattr(runner, "OVERHEAD_HOURS", 0.0005)
    behave({ORDER[0]: ["fail", "hang"], ORDER[1]: ["ok"]})

    def overdue(signum, frame):
        raise TimeoutError("the runner was still going 30 s after it started")

    previous = signal.signal(signal.SIGALRM, overdue)
    signal.alarm(30)
    began = time.monotonic()
    try:
        code = runner.main(args + ["--runs", ORDER[0], ORDER[1]])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    elapsed = time.monotonic() - began
    assert 3.6 <= elapsed < 6, f"stopped {elapsed:.1f} s after the first attempt began; the bound is 3.6 s"
    assert code == 1
    assert run_calls(calls) == [ORDER[0], ORDER[0]] and "--resume" in calls()[2]
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert status["runs"][ORDER[0]] == {"state": "failed", "attempts": 2, "exit_codes": [1, -signal.SIGKILL]}
    assert status["runs"][ORDER[1]]["state"] == "pending"
    assert status["state"] == "failed" and status["error"] == f"RuntimeError: {ORDER[0]} ran past its 0.0010 h bound"
    assert not alive(int((marks / "grandchild.pid").read_text()))


def test_a_run_that_exits_0_without_a_report_is_retried(pilot, tmp_path):
    runner, args, behave, calls, _ = pilot
    behave({ORDER[0]: ["silent", "ok"]})
    assert runner.main(args + ["--runs", ORDER[0]]) == 0
    assert run_calls(calls) == [ORDER[0], ORDER[0]]
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert status["runs"][ORDER[0]] == {"state": "done", "attempts": 2, "exit_codes": [0, 0]}


def test_a_run_that_fails_twice_stops_the_runner(pilot, tmp_path):
    runner, args, behave, calls, _ = pilot
    behave({ORDER[0]: ["fail", "fail"], ORDER[1]: ["ok"]})
    assert runner.main(args + ["--runs", ORDER[0], ORDER[1]]) == 1
    assert run_calls(calls) == [ORDER[0], ORDER[0]]
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert status["runs"][ORDER[0]] == {"state": "failed", "attempts": 2, "exit_codes": [1, 1]}
    assert status["error"] == f"RuntimeError: {ORDER[0]} failed 2 attempt(s)"


def test_the_runner_prints_a_draft_plan_but_trains_only_a_frozen_protocol(pilot, tmp_path, capsys):
    runner, args, behave, calls, marks = pilot
    path = tmp_path / "results/final/protocol-v2.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"status": "draft"}))
    assert runner.main(args + ["--dry-run"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out[:-1]] == ORDER
    assert out[-1] == "total: 9 runs, at most 6.75 h; protocol draft"
    assert runner.main(args) == 2 and "freeze the protocol" in capsys.readouterr().err
    assert runner.main(args + ["--dry-run", "--runs", "fold1/main_reg/seed0/v2-size20-plain"]) == 2
    assert calls() == [] and not (marks / "caffeinate").exists()


def test_the_plan_runs_the_pilot_then_the_final_runs_xchrom_first_at_their_mps_caps():
    runner = load_script("local_pilot")
    jobs = runner.plan(F.read_json(ROOT / "results/final/protocol-v2.json"))
    assert [(j["run_key"], j["max_hours"]) for j in jobs] == [
        *zip(ORDER, [0.6, 0.6, 0.6, 7.4, 7.4, 7.4, 7.4, 11.1, 11.1]), *zip(FINAL, [0.6, 0.6, 7.4, 7.4, 7.4, 7.4])]
    assert jobs[10]["report"] == ROOT / "results/phase7/pbmc-v2/pbmc/fold3/xchrom_tf/v2-size30-plain/seed0.json"


def test_with_the_variant_chosen_the_runner_skips_the_reported_pilot_and_trains_the_final_runs(pilot, tmp_path, capsys):
    runner, args, behave, calls, _ = pilot
    path = tmp_path / "results/final/protocol-v2.json"
    protocol = json.loads(path.read_text())
    protocol["final_matrix"]["variant"] = {"data": "v2", "size": 30, "deviation": False}
    path.write_text(json.dumps(protocol))
    rows = behave({key: ["ok"] for key in ORDER + FINAL})
    for key in ORDER:
        os.makedirs(os.path.dirname(rows[key]["report"]), exist_ok=True)
        open(rows[key]["report"], "w").write("{}")
    assert runner.main(args + ["--dry-run"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [(line.split(":")[0], line.endswith("skip: its report exists")) for line in out[:-1]] == \
        [(key, True) for key in ORDER] + [(key, False) for key in FINAL]
    assert out[-1] == "total: 15 runs, at most 11.26 h; protocol frozen"
    assert runner.main(args) == 0
    assert run_calls(calls) == FINAL and not any("--resume" in c for c in calls())
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert sorted(status["runs"]) == sorted(ORDER + FINAL) and {r["state"] for r in status["runs"].values()} == {"done"}
    assert [status["runs"][key]["attempts"] for key in ORDER + FINAL] == [0] * 9 + [1] * 6


DRIVE = '''import importlib.util, signal, sys
from pathlib import Path
signal.signal(signal.SIGHUP, signal.SIG_IGN)
spec = importlib.util.spec_from_file_location("local_pilot", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT = Path(sys.argv[2])
sys.exit(runner.main(sys.argv[3:]))
'''


def test_sigterm_stops_the_runner_and_its_run_and_sighup_under_nohup_does_not(pilot, tmp_path):
    runner, args, behave, calls, marks = pilot
    behave({ORDER[0]: ["hang"]})
    drive = tmp_path / "drive.py"
    drive.write_text(DRIVE)
    child = subprocess.Popen([sys.executable, "-I", str(drive), str(ROOT / "scripts/local_pilot.py"), str(tmp_path),
                              *args, "--runs", ORDER[0]], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 60
        while not (marks / "grandchild.pid").exists():
            assert child.poll() is None and time.monotonic() < end, "the run never started"
            time.sleep(0.05)
        child.send_signal(signal.SIGHUP)
        time.sleep(1)
        assert child.poll() is None, "SIGHUP stopped a runner that started with it ignored"
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=30) == 1
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    status = json.loads((tmp_path / runner.WORK / "status.json").read_text())
    assert status["state"] == "stopped" and status["error"] == f"SystemExit: {128 + signal.SIGTERM}"
    assert not alive(int((marks / "grandchild.pid").read_text()))
    assert not alive(int((marks / "caffeinate").read_text().split()[0]))


def test_a_second_runner_is_refused_while_the_first_or_a_run_it_started_lives(pilot, tmp_path, capsys):
    runner, args, behave, calls, marks = pilot
    behave({ORDER[0]: ["hang"], ORDER[1]: ["ok"]})
    drive = tmp_path / "drive.py"
    drive.write_text(DRIVE)
    first = subprocess.Popen([sys.executable, "-I", str(drive), str(ROOT / "scripts/local_pilot.py"), str(tmp_path),
                              *args, "--runs", ORDER[0]], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        end = time.monotonic() + 60
        while not (marks / "grandchild.pid").exists():
            assert first.poll() is None and time.monotonic() < end, "the first run never started"
            time.sleep(0.05)
        status = tmp_path / runner.WORK / "status.json"
        before = status.read_text()
        assert runner.main(args + ["--runs", ORDER[1]]) == 2
        assert f"another runner (pid {first.pid} in status.json)" in capsys.readouterr().err
        first.kill()
        first.wait()
        assert runner.main(args + ["--runs", ORDER[1]]) == 2, "a run left by a killed runner must keep the lock"
        assert run_calls(calls) == [ORDER[0]] and status.read_text() == before
        stub = int((marks / "stub.pid").read_text())
        os.killpg(stub, signal.SIGKILL)
        while alive(stub):
            assert time.monotonic() < end, "the orphaned run did not die"
            time.sleep(0.05)
        assert runner.main(args + ["--runs", ORDER[1]]) == 0
        assert run_calls(calls) == [ORDER[0], ORDER[1]]
    finally:
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait()
        try:
            os.kill(int((marks / "caffeinate").read_text().split()[0]), signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_the_runner_trains_through_the_real_cli_on_mps_and_records_the_local_reservation(synthetic, tmp_path):
    base, protocol = synthetic
    root = tree(tmp_path.resolve() / "repo", base, protocol, clean_ledger())
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "caffeinate").write_text("#!/bin/sh\nexec sleep 60\n")
    (stubs / "caffeinate").chmod(0o755)
    keys = ["fold1/xchrom_tf/seed0/v2-size30-plain", "fold1/main_reg/seed0/v2-size30-plain"]
    done = python(root, root / "scripts/local_pilot.py", "--runs", *keys, timeout=900,
                  env={"PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}"})
    assert done.returncode == 0, done.stdout + done.stderr
    entries = {F.run_key(e): e for e in json.loads((root / "results/phase7/pbmc-v2/run_manifest.json").read_text())["runs"]}
    for key in keys:
        assert entries[key]["status"] in ("complete", "budget_stopped")
        assert entries[key]["resources"] == {"max_hours": 7.4, "reservation": {
            "schema_version": 1, "provider": "local", "purpose": "training", "status": "used", "run_key": key,
            "device": "mps", "max_hours": 7.4}}
        report = json.loads((root / entries[key]["report_path"]).read_text())
        assert report["runtime"]["device"] == "mps" and report["identity"]["mode"] == "production"
    assert json.loads((root / "results/phase7/pbmc-v2/local-pilot/status.json").read_text())["state"] == "complete"
