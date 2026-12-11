"""The VM driver on a local directory standing in for the bucket: killed mid-run, restarted on a wiped disk, and
powered off on success and on error. It runs as a subprocess in a copied tree, so every ROOT path it writes is
inside the test's directory."""
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import pytest

from ml4fg import final_eval as F, final_runs as R, final_v2 as V, gcp_budget as G
from ml4fg.folds import load_fold
from ml4fg.paths import ROOT

PROTOCOL, LEDGER = "results/final/protocol-v2.json", "results/phase7/gcp_usage.json"
PLAIN = {"data": "v2", "size": 30, "deviation": False}
DATA = "data/processed/pbmc_v2/size30/fold1"
RUNS = ["fold1/main_reg/seed0/v2-size30-plain", "fold1/adaln_reg/seed0/v2-size30-plain"]
REPORTS = [Path(f"results/phase7/pbmc-v2/pbmc/fold1/{m}/v2-size30-plain/seed0.json") for m in ("main_reg", "adaln_reg")]


def write_fold(directory):
    fold, _ = R.synthetic_atac(1)
    directory.mkdir(parents=True)
    fold["regions"].to_csv(directory / "regions.tsv.gz", sep="\t", index=False)
    with h5py.File(directory / "sequences.h5", "w") as handle:
        handle["onehot"] = fold["sequences"]
        handle["peak"] = fold["regions"].peak.to_numpy(dtype="S")
    (directory / "fold.json").write_text(json.dumps(fold["info"]))
    fold["cells"].rename_axis("barcode").to_csv(directory / "cells.tsv.gz", sep="\t")
    fold["metacells"].write_h5ad(directory / "metacells.h5ad")
    return F.fold_identity(load_fold(1, sequences=False, root=directory), 1)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """A frozen v2 protocol over one synthetic size-30 fold 1 (4 passes per run), and that fold's files."""
    base = tmp_path_factory.mktemp("synthetic")
    identity = write_fold(base / DATA)
    files = {f"{DATA}/{name}": F.sha256(base / DATA / name) for name in V.FILES}
    protocol = {"schema_version": 2, "experiment_id": "pbmc-v2", "status": "frozen", "selection": V.SELECTION,
                "data": {"size30/fold1": {"files": files, "identity": identity}},
                "pilot_matrix": [{"fold": 1, "model": m, "seed": 0, "variant": PLAIN} for m in V.MODELS],
                "final_matrix": {"variant": None},
                "caps_hours": {"t4": {m: {"30": 4.0, "10": 6.0} for m in V.MODELS},
                               "mps": {m: {"30": 7.4, "10": 11.1} for m in V.MODELS}},
                "cell_atac": {"path": "data/raw/pbmc.h5", "sha256": "fixture"},
                "training": {"patience": 10, "data_seed": 0, "max_passes": 4, "completion_rule": "budget_allowed",
                             "source_sha256": F.source_fingerprints()}}
    return base, protocol


def dump(value):
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def clean_ledger():
    """The recorded prices and overheads with no plans and no spend, whatever plans the live ledger holds."""
    return F.read_json(ROOT / LEDGER) | {"plans": [], "spent_before_usd": 0.0}


def tree(path, base, protocol, ledger, data=True):
    """A copy of src and scripts with the protocol and ledger: a ROOT of its own."""
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    for name in ("src", "scripts"):
        shutil.copytree(ROOT / name, path / name, ignore=ignore)
    if data:
        shutil.copytree(base / "data", path / "data")
    (path / "results/final").mkdir(parents=True)
    (path / "results/phase7").mkdir(parents=True)
    (path / PROTOCOL).write_text(dump(protocol))
    (path / LEDGER).write_text(dump(ledger))
    return path


def python(root, *args, env=None, **kwargs):
    return subprocess.run([sys.executable, "-s", *map(str, args)], cwd=root, capture_output=True, text=True,
                          env=os.environ | {"PYTHONPATH": str(root / "src")} | (env or {}), **kwargs)


def make_plan(protocol, ledger, keys, store, path):
    specs = {F.run_key(r): r for r in V.declared_runs(protocol)}
    caps = {key: V.cap_hours(protocol, specs[key], "t4") for key in keys}
    plan = {"plan_id": "fixture-plan", "store": str(store), "code_version": "fixture", "protocol_path": PROTOCOL,
            "protocol_sha256": hashlib.sha256(dump(protocol).encode()).hexdigest(), "retries": 1,
            "boot_hours_per_session": ledger["overheads"]["boot_hours_per_session"],
            "inputs": protocol["data"]["size30/fold1"]["files"], "worst_case": G.worst_case(ledger, caps, 1),
            "runs": [G.reservation("fixture-plan", key, hours, ledger, 1) for key, hours in caps.items()]}
    path.write_text(dump(plan))
    return plan, F.sha256(path)


def driver(root, store, plan_path, digest, marks, **extra):
    args = [root / "scripts/gcp_driver.py", "--store", store, "--plan", plan_path, "--plan-sha256", digest,
            "--device", "cpu", "--sync-seconds", "0.1", "--power-off", f"echo off >> {marks / 'power-off'}",
            "--deadline", f"echo {{minutes}} >> {marks / 'deadline'}", "--uptime", marks / "uptime"]
    if not (marks / "uptime").exists():
        (marks / "uptime").write_text("0.00 0.00\n")
    for key, value in extra.items():
        args += [f"--{key}", value]
    return [sys.executable, "-s", *map(str, args)]


def vm_tree(tmp_path, synthetic):
    """The VM: code and protocol but no data; the bucket holds the inputs, as the launcher uploads them."""
    base, protocol = synthetic
    vm = tree(tmp_path.resolve() / "vm", base, protocol, clean_ledger(), data=False)
    (vm / "VERSION").write_text("fixture\n")
    shutil.copytree(base / DATA, tmp_path / "bucket" / DATA)
    (tmp_path / "marks").mkdir()
    return vm, tmp_path / "bucket", tmp_path / "marks"


def wait_for(predicate, process, seconds=600):
    end = time.monotonic() + seconds
    while not predicate():
        assert process.poll() is None, "the driver ended before the expected point"
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_the_driver_skips_finished_runs_and_resumes_after_a_kill_on_a_wiped_disk(synthetic, tmp_path):
    protocol = synthetic[1]
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    plan, digest = make_plan(protocol, clean_ledger(), RUNS, bucket, tmp_path / "plan.json")
    command = driver(vm, bucket, tmp_path / "plan.json", digest, marks)
    env = os.environ | {"PYTHONPATH": str(vm / "src")}

    first = subprocess.Popen(command, cwd=vm, env=env, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    second_dir = Path("data/processed/phase7/pbmc-v2/pbmc/fold1/adaln_reg/v2-size30-plain/seed0")
    wait_for(lambda: list((bucket / second_dir).glob("ckpt-*.pt")), first)
    os.killpg(first.pid, signal.SIGKILL)
    first.wait()
    assert not (vm / REPORTS[1]).exists() and not (marks / "power-off").exists()
    first_bytes = (bucket / REPORTS[0]).read_bytes()
    shutil.rmtree(vm / "data/processed/phase7")
    shutil.rmtree(vm / "results/phase7/pbmc-v2")

    done = subprocess.run(command, cwd=vm, env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout + done.stderr
    log = (vm / "driver/logs/driver.log").read_text()
    assert f"skip {RUNS[0]}: its report exists" in log and f"resume {RUNS[0]}" not in log
    assert f"checkpoint(s) of {vm / second_dir} from the store" in log and f"resume {RUNS[1]}" in log
    report = json.loads((vm / REPORTS[1]).read_text())
    assert len(report["history"]) == 4 and 1 <= len(report["persistence"]) < 4
    assert (bucket / REPORTS[0]).read_bytes() == first_bytes and not (vm / REPORTS[0]).exists()
    assert (marks / "power-off").read_text() == "off\n"
    deadlines = [int(m) for m in (marks / "deadline").read_text().split()]
    assert deadlines[0] == math.ceil((plan["worst_case"]["vm_hours"] - 0.05) * 60) == 582 and deadlines[1] < 582
    status = json.loads((bucket / "driver/status.json").read_text())
    assert status["state"] == "complete" and len(status["sessions"]) == 2 and "ended_at" not in status["sessions"][0]
    assert {s["state"] for s in status["runs"].values()} == {"done"}
    assert (bucket / "driver/logs/driver.log").read_text() == log
    assert sorted(p.name for p in (bucket / second_dir).glob("ckpt-*.pt")) == \
        sorted(p.name for p in (vm / second_dir).glob("ckpt-*.pt"))


def test_the_driver_powers_off_and_publishes_its_logs_when_a_run_keeps_failing(synthetic, tmp_path):
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    plan, digest = make_plan(synthetic[1], clean_ledger(), RUNS[:1], bucket, tmp_path / "plan.json")
    command = driver(vm, bucket, tmp_path / "plan.json", digest, marks, smoke="11", scratch=tmp_path / "scratch")
    done = subprocess.run(command, cwd=vm, env=os.environ | {"PYTHONPATH": str(vm / "src")}, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 1
    assert (marks / "power-off").read_text() == "off\n"
    status = json.loads((bucket / "driver/status.json").read_text())
    assert status["state"] == "failed" and "failed 2 attempt(s)" in status["error"]
    assert status["runs"][RUNS[0]] == {"state": "failed", "attempts": 2, "exit_codes": [2, 2]}
    assert "Scratch runs require 1–10 steps" in (bucket / f"driver/logs/{RUNS[0].replace('/', '_')}.log").read_text()
    assert "ended_at" in status["sessions"][0]


def test_a_session_starts_at_kernel_boot_and_its_deadline_counts_the_time_before_the_driver(synthetic, tmp_path):
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    plan, digest = make_plan(synthetic[1], clean_ledger(), RUNS[:1], bucket, tmp_path / "plan.json")
    (marks / "uptime").write_text("600.00 1200.00\n")
    command = driver(vm, bucket, tmp_path / "plan.json", digest, marks, smoke="11", scratch=tmp_path / "scratch")
    done = subprocess.run(command, cwd=vm, env=os.environ | {"PYTHONPATH": str(vm / "src")}, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 1 and (marks / "power-off").read_text() == "off\n"
    assert int((marks / "deadline").read_text()) == math.ceil((plan["worst_case"]["vm_hours"] - 0.05) * 60) - 10 == 287
    session = json.loads((bucket / "driver/status.json").read_text())["sessions"][0]
    assert 600 <= G.session_hours(session, 0) * 3600 < 900



def hung(tmp_path):
    """A `--python` whose every run hangs: it ignores its arguments and sleeps for an hour."""
    path = tmp_path / "hang.sh"
    path.write_text("#!/bin/sh\nexec sleep 3600\n")
    path.chmod(0o755)
    return path


def reap(child):
    """Kill the driver's process group, its hung run included, and check that none of the group is left."""
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()
    end = time.monotonic() + 10
    while True:
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < end, "a process of the driver's group outlived it"
        time.sleep(0.05)


def hung_driver(synthetic, tmp_path, plan_change=None, child_python=None):
    """A smoke driver, in its own process group, whose one run hangs (or runs `child_python`)."""
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    plan, _ = make_plan(synthetic[1], clean_ledger(), RUNS[:1], bucket, tmp_path / "plan.json")
    if plan_change:
        plan_change(plan)
        (tmp_path / "plan.json").write_text(dump(plan))
    command = driver(vm, bucket, tmp_path / "plan.json", F.sha256(tmp_path / "plan.json"), marks, smoke="2",
                     scratch=tmp_path / "scratch", python=child_python or hung(tmp_path))
    child = subprocess.Popen(command, cwd=vm, env=os.environ | {"PYTHONPATH": str(vm / "src")}, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return child, bucket, marks


def test_a_hard_killed_session_is_measured_to_within_a_few_sync_ticks(synthetic, tmp_path):
    child, bucket, _ = hung_driver(synthetic, tmp_path)
    try:
        time.sleep(6)
    finally:
        reap(child)
    session = json.loads((bucket / "driver/status.json").read_text())["sessions"][-1]
    assert "ended_at" not in session and G.session_hours(session, 0) * 3600 > 4


def test_a_hung_run_is_killed_once_it_passes_its_reserved_hours(synthetic, tmp_path):
    child, bucket, marks = hung_driver(synthetic, tmp_path,
                                       lambda plan: plan["runs"][0].update(max_hours=0.0005, overhead_hours=0.0))
    try:
        code = child.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("the driver still waits on a hung run 60 s after its 1.8 s reservation")
    finally:
        reap(child)
    assert code == 1 and (marks / "power-off").read_text() == "off\n"
    status = json.loads((bucket / "driver/status.json").read_text())
    assert status["error"] == f"RuntimeError: {RUNS[0]} ran past its reserved 0.0005 h"
    assert status["runs"][RUNS[0]] == {"state": "failed", "attempts": 1, "exit_codes": [-signal.SIGKILL]}


def shell(tmp_path, name, body):
    """A `--python` running `body` under sh, with the run directory the driver passes after `--dir` in $2."""
    path = tmp_path / name
    path.write_text('#!/bin/sh\nwhile [ "$1" != "--dir" ]; do shift; done\n' + body)
    path.chmod(0o755)
    return path


def test_a_run_may_spend_its_overhead_past_max_hours_without_being_killed(synthetic, tmp_path):
    slow = shell(tmp_path, "slow.sh", 'sleep 3\nmkdir -p "$2"\necho "{}" > "$2/report.json"\n')
    child, bucket, _ = hung_driver(synthetic, tmp_path,
                                   lambda plan: plan["runs"][0].update(max_hours=0.0001, overhead_hours=0.01), slow)
    try:
        code = child.wait(timeout=60)
    finally:
        reap(child)
    status = json.loads((bucket / "driver/status.json").read_text())
    assert code == 0 and status["runs"][RUNS[0]] == {"state": "done", "attempts": 1, "exit_codes": [0],
                                                     "report_sha256": hashlib.sha256(b"{}\n").hexdigest()}


def test_a_run_is_bounded_from_its_first_attempt_not_from_each_retry(synthetic, tmp_path):
    tried = tmp_path / "tried"
    flaky = shell(tmp_path, "flaky.sh", f"[ -e {tried} ] && exec sleep 3600\ntouch {tried}\nsleep 4\nexit 1\n")
    child, bucket, _ = hung_driver(synthetic, tmp_path,
                                   lambda plan: plan["runs"][0].update(max_hours=0.002, overhead_hours=0.0005), flaky)
    try:
        code = child.wait(timeout=60)
    finally:
        reap(child)
    status = json.loads((bucket / "driver/status.json").read_text())
    assert code == 1 and status["runs"][RUNS[0]] == {"state": "failed", "attempts": 2,
                                                     "exit_codes": [1, -signal.SIGKILL]}
    log = (tmp_path / "scratch/driver/logs/driver.log").read_text().splitlines()
    first = datetime.fromisoformat(next(line for line in log if f" start {RUNS[0]}: " in line).split(" ", 1)[0])
    elapsed = (datetime.fromisoformat(status["sessions"][-1]["ended_at"]) - first).total_seconds()
    assert 8.5 < elapsed < 12, f"killed {elapsed:.1f} s after the first attempt began; the bound is 9 s"


def test_sigterm_records_the_session_end_and_powers_off(synthetic, tmp_path):
    child, bucket, marks = hung_driver(synthetic, tmp_path)
    log = tmp_path / "scratch/driver/logs/driver.log"
    try:
        wait_for(lambda: log.exists() and f"start {RUNS[0]}" in log.read_text(), child, 120)
        os.kill(child.pid, signal.SIGTERM)
        code = child.wait(timeout=30)
    finally:
        reap(child)
    status = json.loads((bucket / "driver/status.json").read_text())
    assert code == 1 and (marks / "power-off").read_text() == "off\n"
    assert status["state"] == "failed" and status["error"] == "SystemExit: 143" and "ended_at" in status["sessions"][-1]


def other_plan_status(vm, bucket):
    (bucket / "driver").mkdir()
    (bucket / "driver/status.json").write_text(dump({"plan_id": "other", "plan_sha256": "0" * 64, "sessions": [],
                                                     "runs": {}}))


@pytest.mark.parametrize("breakage, message", [
    (lambda vm, bucket: (bucket / DATA / "fold.json").write_text("{}\n"),
     "Input missing from the store or hash mismatch"),
    (lambda vm, bucket: (vm / PROTOCOL).write_text((vm / PROTOCOL).read_text() + "\n"),
     "The protocol differs from the plan's"),
    (lambda vm, bucket: (vm / "VERSION").write_text("other\n"), "The shipped code is not the plan's commit"),
    (None, "ml4fg imports from"),
    (other_plan_status, "The store holds another plan's status"),
], ids=["input", "protocol", "version", "import", "other plan"])
def test_the_driver_refuses_unverified_inputs_code_or_store_before_any_training(synthetic, tmp_path, breakage, message):
    vm, bucket, marks = vm_tree(tmp_path, synthetic)
    _, digest = make_plan(synthetic[1], clean_ledger(), RUNS[:1], bucket, tmp_path / "plan.json")
    if breakage:
        breakage(vm, bucket)
    src = vm / "src" if breakage else ROOT / "src"
    done = subprocess.run(driver(vm, bucket, tmp_path / "plan.json", digest, marks), cwd=vm, capture_output=True,
                          text=True, timeout=300, env=os.environ | {"PYTHONPATH": str(src)})
    assert done.returncode == 1 and (marks / "power-off").read_text() == "off\n"
    assert message in done.stdout + done.stderr
    assert not (vm / "driver/logs" / (RUNS[0].replace("/", "_") + ".log")).exists()

def test_the_driver_refuses_a_plan_whose_hash_differs_and_still_powers_off(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}\n")
    marks = tmp_path / "marks"
    marks.mkdir()
    done = subprocess.run(driver(ROOT, tmp_path / "bucket", plan, "0" * 64, marks), capture_output=True, text=True,
                          env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 1 and "Plan hash mismatch" in done.stderr
    assert (marks / "power-off").read_text() == "off\n" and not (tmp_path / "bucket").exists()


def test_the_cli_trains_a_v2_run_named_by_key(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("final_runs_cli", ROOT / "scripts/final_runs.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    protocol = str(ROOT / PROTOCOL)
    key = "fold1/adaln_reg/seed0/v2-size30-deviation"
    assert cli.main(["--protocol", protocol, "--run", key, "--smoke", "2", "--dir", str(tmp_path / "run")]) == 0
    report = json.loads((tmp_path / "run/report.json").read_text())
    assert report["variant"] == {"data": "v2", "size": 30, "deviation": True} and report["config"]["model"] == "adaln_reg"
    assert cli.main(["--protocol", protocol, "--run", "fold1/adaln_reg/seed0/v2-size20-plain", "--smoke", "2",
                     "--dir", str(tmp_path / "other")]) == 2
    assert "not declared in the v2 protocol" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--protocol", protocol, "--run", key, "--fold", "1", "--smoke", "2", "--dir", str(tmp_path / "x")])


def test_the_local_store_lists_keys_by_prefix_like_gsutil(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gcp_store import LocalStore

    store = LocalStore(tmp_path)
    for key in ("a/b/report.json", "a/b/report.json.part", "a/bc/x.pt", "a/b/c/y.pt"):
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / key).write_text(key)
    assert store.list("a/b/report.json") == ["a/b/report.json", "a/b/report.json.part"]
    assert store.list("a/b/") == ["a/b/c/y.pt", "a/b/report.json", "a/b/report.json.part"]
    assert store.list("a/b") == ["a/b/c/y.pt", "a/b/report.json", "a/b/report.json.part", "a/bc/x.pt"]
    assert store.list("missing/") == [] and store.get("a/b/none", tmp_path / "out") is False
