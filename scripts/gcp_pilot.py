"""Launch the v2 pilot on the GCP T4 VM, and collect its results.

`launch` (a dry run unless `--execute`) checks the protocol, the HEAD source fingerprints, the v2 input hashes, that
the store holds no driver status, and the credit ledger, then prints every command: describe the VM, archive HEAD
with a VERSION file, upload the code, the inputs and the plan to the store, then the start commands. Every start, on
launch and on restart, sets the VM to STANDARD provisioning with no run limit and checks it, writes a startup script
that powers each boot off after the plan's session overhead unless the driver moves the deadline, counts the start in
the ledger, starts the VM, waits for ssh, and starts `scripts/gcp_driver.py` over IAP ssh. With `--execute` it runs
them in order, admits the plan to the ledger before the VM starts, and stops the VM if a later step fails or the
launcher is interrupted (Ctrl-C, SIGTERM, SIGHUP). `launch --restart PLAN_ID` runs the start commands again for an
admitted plan; the driver skips finished runs and resumes the partial one.

`collect` pulls each finished run's report, its checkpoint and identity from the store into the paths
`final_runs.run_paths` gives, refusing to replace a different local file; records them in the v2 manifest as
`scripts/final_runs.py` does; and adds the driver's measured VM sessions to the ledger at the recorded price. It
closes the plan when the driver completed, or with `--final`, and only once the VM is TERMINATED.
"""
import argparse
import hashlib
import json
import math
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gcp_store import open_store  # noqa: E402

from ml4fg import final_eval as F, final_runs as R, final_v2 as V, gcp_budget as G  # noqa: E402

PROTOCOL = "results/final/protocol-v2.json"
LEDGER = "results/phase7/gcp_usage.json"
STORE = "gs://ml4fg-scatac-runs/pbmc-v2"
VARIANT_ORDER = [(30, True), (30, False), (10, True)]
RETRIES = 1
SSH_TRIES, SSH_WAIT_SECONDS = 10, 30


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, binary=False):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=not binary).stdout


def pilot_order(protocol):
    """The three XChrom runs first (short), then main_reg and adaln_reg at size 30 deviation, size 30 plain and
    size 10 deviation."""
    def rank(run):
        v = run["variant"]
        return (run["model"] != "xchrom_tf", VARIANT_ORDER.index((v["size"], v["deviation"])),
                V.MODELS.index(run["model"]))
    return sorted(protocol["pilot_matrix"], key=rank)


def head_fingerprints():
    """`final_eval.source_fingerprints` of HEAD: every `src/ml4fg/*.py`, not the subpackages."""
    return {name: sha256_bytes(git("show", f"HEAD:{name}", binary=True))
            for name in git("ls-tree", "--name-only", "HEAD", "src/ml4fg/").split() if name.endswith(".py")}


def preflight(protocol, protocol_path, inputs, ledger, plan):
    """Every check as (name, passed, detail); launch refuses unless all pass."""
    checks = [("protocol frozen", protocol["status"] == "frozen",
               f"status {protocol['status']!r}; final_runs.run_one trains a v2 run only under a frozen protocol")]
    dirty = git("status", "--porcelain", "--", "src", "scripts", PROTOCOL).strip()
    checks.append(("tree matches HEAD", not dirty, dirty or "src, scripts and the protocol are committed"))
    head = head_fingerprints()
    expected = protocol["training"]["source_sha256"]
    differ = sorted(k for k in set(head) | set(expected) if head.get(k) != expected.get(k))
    checks.append(("source fingerprints match HEAD", not differ, ", ".join(differ) or f"{len(head)} files"))
    bad = [rel for rel, digest in inputs.items() if not (ROOT / rel).is_file() or F.sha256(ROOT / rel) != digest]
    checks.append(("v2 input hashes match the protocol", not bad, ", ".join(bad) or f"{len(inputs)} files"))
    checks.append(("protocol file is the plan's", F.sha256(protocol_path) == plan["protocol_sha256"], protocol_path.name))
    held = open_store(plan["store"]).list("driver/status.json")
    checks.append(("store holds no other plan's status", not held,
                   f"{plan['store']}{' has driver/status.json; use a new store prefix' if held else ''}"))
    try:
        G.admit(ledger, plan)
        checks.append(("credit", True, f"${G.committed_usd(ledger):.2f} committed + ${plan['worst_case']['total_usd']:.2f}"
                                       f" worst case <= ${ledger['cap_usd']}"))
    except ValueError as exc:
        checks.append(("credit", False, str(exc)))
    return checks


def build_plan(protocol, protocol_relative, protocol_sha256, ledger, runs, store, code_version, archive_sha256, created):
    caps = {F.run_key(run): V.cap_hours(protocol, run) for run in runs}
    plan_id = f"{protocol['experiment_id']}-pilot-{created.strftime('%Y%m%dT%H%M%SZ')}"
    inputs = {}
    for run in runs:
        inputs |= protocol["data"][V.data_key(run)]["files"]
    return {"schema_version": 1, "plan_id": plan_id, "created_at_utc": created.isoformat(), "store": store,
            "vm": ledger["vm"], "code_version": code_version,
            "code_archive": {"key": f"code/{code_version}.tar.gz", "sha256": archive_sha256},
            "protocol_path": protocol_relative, "protocol_sha256": protocol_sha256,
            "retries": RETRIES, "boot_hours_per_session": ledger["overheads"]["boot_hours_per_session"],
            "inputs": dict(sorted(inputs.items())), "worst_case": G.worst_case(ledger, caps, RETRIES),
            "runs": [G.reservation(plan_id, key, hours, ledger, RETRIES) for key, hours in caps.items()]}


def bootstrap(plan, plan_sha256, python):
    """The script the VM runs over ssh: a check that the startup script's boot deadline is pending (waiting up to 5
    min for it), then the verified code and plan, a GPU check, and the driver under nohup. Any failure before the
    driver runs powers the VM off."""
    store, sha = plan["store"], plan["code_version"]
    q = shlex.quote
    return "\n".join([
        "set -euo pipefail",
        "trap 'sudo poweroff' ERR",
        "for i in $(seq 30); do sudo test -f /run/systemd/shutdown/scheduled && break; sleep 10; done",
        "sudo test -f /run/systemd/shutdown/scheduled",
        f'D="$HOME/pbmc-v2/{sha}"', 'mkdir -p "$D"', 'cd "$D"',
        f"gsutil -q cp {q(store + '/' + plan['code_archive']['key'])} code.tar.gz",
        f"echo {q(plan['code_archive']['sha256'] + '  code.tar.gz')} | sha256sum -c -",
        "tar xzf code.tar.gz",
        f"gsutil -q cp {q(store + '/driver/plans/' + plan['plan_id'] + '.json')} plan.json",
        f"echo {q(plan_sha256 + '  plan.json')} | sha256sum -c -",
        f'PYTHONPATH="$D/src" {python} -s -c "import torch; assert torch.cuda.is_available()"',
        f'nohup env PYTHONPATH="$D/src" {python} -s scripts/gcp_driver.py --store {q(store)} --plan plan.json '
        f"--plan-sha256 {plan_sha256} --device cuda --power-off 'sudo poweroff' "
        f"--deadline 'sudo shutdown -P +{{minutes}}' > driver.out 2>&1 < /dev/null &",
        "PID=$!", "sleep 60",
        'kill -0 "$PID" || { cat driver.out; sudo poweroff; exit 1; }',
        'echo "driver running: $PID"', ""])


def vm_flags(vm):
    return [vm["instance"], f"--project={vm['project']}", f"--zone={vm['zone']}"]


def standard_scheduling(out):
    s = json.loads(out)["scheduling"]
    return (s.get("provisioningModel") == "STANDARD" and not s.get("preemptible") and "maxRunDuration" not in s
            and "instanceTerminationAction" not in s and s.get("automaticRestart") is False
            and s.get("onHostMaintenance") == "TERMINATE")


def start_commands(plan, plan_sha256, python):
    """Every start, on launch and on restart."""
    vm, grace = plan["vm"], math.ceil(plan["worst_case"]["session_overhead_hours"] * 60)
    ssh = ["gcloud", "compute", "ssh", *vm_flags(vm), "--tunnel-through-iap", "--command"]
    return [
        {"step": "STANDARD provisioning, no max run duration, no automatic restart",
         "argv": ["gcloud", "compute", "instances", "set-scheduling", *vm_flags(vm), "--provisioning-model=STANDARD",
                  "--no-preemptible", "--clear-max-run-duration", "--clear-instance-termination-action",
                  "--maintenance-policy=TERMINATE", "--no-restart-on-failure"]},
        {"step": "the VM must be STANDARD, not preemptible, with no run limit or termination action",
         "check": standard_scheduling,
         "argv": ["gcloud", "compute", "instances", "describe", *vm_flags(vm), "--format=json(scheduling)"]},
        {"step": f"every boot powers off after {grace} min unless the driver moves the deadline",
         "argv": ["gcloud", "compute", "instances", "add-metadata", *vm_flags(vm),
                  f"--metadata=startup-script=#!/bin/bash\nshutdown -P +{grace}"]},
        {"step": "count the start in the ledger", "count_start": True},
        {"step": "start the VM", "spend": True, "argv": ["gcloud", "compute", "instances", "start", *vm_flags(vm)]},
        {"step": f"wait for ssh: up to {SSH_TRIES} tries, {SSH_WAIT_SECONDS} s apart", "spend": True,
         "retry": SSH_TRIES, "argv": ssh + ["true"]},
        {"step": "start the driver over IAP ssh (bootstrap on stdin)", "spend": True, "argv": ssh + ["bash -s"],
         "stdin": bootstrap(plan, plan_sha256, python)}]


def describe(vm):
    return {"step": "the VM must be TERMINATED (stopped) before its scheduling changes",
            "check": lambda out: out.strip() == "TERMINATED",
            "argv": ["gcloud", "compute", "instances", "describe", *vm_flags(vm), "--format=value(status)"]}


def launch_commands(plan, plan_path, plan_sha256, archive, python):
    store = plan["store"]
    commands = [describe(plan["vm"]),
                {"step": "archive HEAD with a VERSION file (done before the plan, which records its hash)", "local": True,
                 "argv": ["git", "-C", str(ROOT), "archive", "--format=tar.gz",
                          f"--add-virtual-file=VERSION:{plan['code_version']}", "-o", str(archive), "HEAD"]},
                {"step": f"upload the code (sha256 {plan['code_archive']['sha256']})",
                 "argv": ["gcloud", "storage", "cp", str(archive), f"{store}/{plan['code_archive']['key']}"]}]
    for relative, digest in plan["inputs"].items():
        commands.append({"step": f"upload an input (sha256 {digest})",
                         "argv": ["gcloud", "storage", "cp", str(ROOT / relative), f"{store}/{relative}"]})
    commands += [
        {"step": f"upload the plan (sha256 {plan_sha256})",
         "argv": ["gcloud", "storage", "cp", str(plan_path), f"{store}/driver/plans/{plan['plan_id']}.json"]},
        {"step": "admit the plan to the credit ledger", "admit": True}]
    return commands + start_commands(plan, plan_sha256, python)


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def run_tries(command, runner, sleep):
    for attempt in range(1, command.get("retry", 1) + 1):
        try:
            return runner(command["argv"], command.get("stdin"))
        except subprocess.CalledProcessError:
            if attempt == command.get("retry", 1):
                raise
            sleep(SSH_WAIT_SECONDS)


def execute(commands, ledger_path, ledger, plan, runner, sleep=time.sleep):
    """Run the commands in order. The VM counts as started from its start command on, so any exception, Ctrl-C,
    SIGTERM or SIGHUP after that point stops it."""
    started = False
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        for command in commands:
            if command.get("admit"):
                ledger = G.admit(ledger, plan)
                R.atomic_json(ledger_path, ledger)
            elif command.get("count_start"):
                ledger = G.count_start(ledger, plan["plan_id"])
                R.atomic_json(ledger_path, ledger)
            elif not command.get("local"):
                started = started or command["argv"][2:4] == ["instances", "start"]
                out = run_tries(command, runner, sleep)
                if "check" in command and not command["check"](out):
                    raise ValueError(f"{command['step']}: got {out.strip()!r}")
    except BaseException:
        if started:
            runner(["gcloud", "compute", "instances", "stop", *vm_flags(plan["vm"])], None)
        raise
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def run_command(argv, stdin):
    return subprocess.run(argv, input=stdin, check=True, capture_output=True, text=True).stdout


def print_commands(commands):
    for number, command in enumerate(commands, 1):
        print(f"{number}. {command['step']}{'  [spends credit]' if command.get('spend') else ''}")
        if "argv" in command:
            print("   " + shlex.join(command["argv"]))
        if "stdin" in command:
            print("   stdin:\n" + "".join(f"     {line}\n" for line in command["stdin"].splitlines()))


def launch(args, runner=run_command):
    ledger_path, protocol_path = ROOT / args.ledger, ROOT / args.protocol
    ledger, protocol = F.read_json(ledger_path), F.read_json(protocol_path)
    V.check_protocol(protocol)
    if args.restart:
        plan = next((p for p in ledger["plans"] if p["plan_id"] == args.restart), None)
        if plan is None or plan["status"] != "admitted":
            raise ValueError(f"No open admitted plan {args.restart}")
        plan = {k: v for k, v in plan.items() if k not in ("status", "measured", "starts")}
        plan_sha256 = sha256_bytes((json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
        commands = [describe(plan["vm"])] + start_commands(plan, plan_sha256, args.vm_python)
        print(f"restart {plan['plan_id']}: its worst case is already admitted")
        print_commands(commands)
        if args.execute:
            execute(commands, ledger_path, ledger, plan, runner)
        return 0
    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="gcp-launch-"))
    workdir.mkdir(parents=True, exist_ok=True)
    code_version = git("rev-parse", "HEAD").strip()
    archive = workdir / f"{code_version}.tar.gz"
    subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar.gz", f"--add-virtual-file=VERSION:{code_version}",
                    "-o", str(archive), "HEAD"], check=True)
    runs = pilot_order(protocol)
    plan = build_plan(protocol, args.protocol, F.sha256(protocol_path), ledger, runs, args.store, code_version,
                      F.sha256(archive), datetime.now(timezone.utc))
    plan_path = workdir / f"{plan['plan_id']}.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    plan_sha256 = F.sha256(plan_path)
    checks = preflight(protocol, protocol_path, plan["inputs"], ledger, plan)
    w = plan["worst_case"]
    print(f"plan {plan['plan_id']} (code {code_version}), runs in order:")
    for r in plan["runs"]:
        print(f"  {r['run_key']}: max_hours {r['max_hours']}, overhead {r['overhead_hours']:.2f} h, "
              f"reserved ${r['reserved_usd']:.2f}")
    print(f"worst case: {w['training_hours']:.2f} training h + {w['run_overhead_hours']:.2f} run overhead h + "
          f"{w['session_overhead_hours']:.2f} session h = {w['vm_hours']:.2f} VM h x ${w['usd_per_vm_hour']:.6f} = "
          f"${w['vm_usd']:.2f}, + ${w['storage_and_egress_usd']:.2f} storage and egress = ${w['total_usd']:.2f}")
    print("preflight:")
    for name, passed, detail in checks:
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}")
    commands = launch_commands(plan, plan_path, plan_sha256, archive, args.vm_python)
    print_commands(commands)
    if not all(passed for _, passed, _ in checks):
        print("launch refused: a preflight check failed", file=sys.stderr)
        return 2
    if args.execute:
        execute(commands, ledger_path, ledger, plan, runner)
    else:
        print("dry run: nothing was uploaded, started or admitted")
    return 0


def pull(store, key, path, sha256=None):
    """Copy a store object to `path`, refusing an object whose hash differs from `sha256` and a different local
    file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".collect-tmp")
    if not store.get(key, temporary):
        raise ValueError(f"Missing from the store: {key}")
    if sha256 is not None and F.sha256(temporary) != sha256:
        temporary.unlink()
        raise ValueError(f"Checkpoint hash differs from its report: {key}")
    if path.exists():
        same = F.sha256(path) == F.sha256(temporary)
        temporary.unlink()
        if not same:
            raise ValueError(f"Refusing to replace a different local file: {path}")
        return
    temporary.replace(path)


def collect(args):
    ledger_path, protocol_path = ROOT / args.ledger, ROOT / args.protocol
    ledger, protocol = F.read_json(ledger_path), F.read_json(protocol_path)
    plan = next((p for p in ledger["plans"] if p["plan_id"] == args.plan_id), None)
    if plan is None:
        raise ValueError(f"No plan {args.plan_id} in the ledger")
    store = open_store(args.store or plan["store"])
    with tempfile.TemporaryDirectory() as scratch:
        if store.get("driver/status.json", Path(scratch) / "status.json"):
            status = json.loads((Path(scratch) / "status.json").read_text())
        elif args.final:
            status = {"plan_id": plan["plan_id"], "state": "never ran", "sessions": []}
        else:
            raise ValueError("The store has no driver status; --final closes a plan whose driver never ran")
    if status["plan_id"] != plan["plan_id"]:
        raise ValueError("The store's status belongs to another plan")
    specs = {F.run_key(r): r for r in V.declared_runs(protocol)}
    manifest_path = R.manifest_path(protocol)
    manifest = R.write_manifest(protocol, manifest_path)
    entries = {F.run_key(e): e for e in manifest["runs"]}
    collected = []
    for reservation in plan["runs"]:
        key = reservation["run_key"]
        paths = R.run_paths(protocol, specs[key])
        if paths["report_path"] not in store.list(paths["report_path"]):
            continue
        report_path = ROOT / paths["report_path"]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        pull(store, paths["report_path"], report_path)
        report = F.read_json(report_path)
        checkpoint = Path(report["checkpoint_path"])
        if checkpoint.is_absolute() or checkpoint.parent != Path(paths["checkpoint_dir"]):
            raise ValueError(f"Report names a checkpoint outside its run directory: {checkpoint}")
        (ROOT / checkpoint.parent).mkdir(parents=True, exist_ok=True)
        pull(store, str(checkpoint), ROOT / checkpoint, report["checkpoint_sha256"])
        pull(store, str(checkpoint.parent / "identity.json"), ROOT / checkpoint.parent / "identity.json")
        if F.read_json(ROOT / checkpoint.parent / "identity.json") != report["identity"]:
            raise ValueError(f"Identity sidecar differs from its report: {checkpoint.parent}")
        entries[key] |= {"status": report["status"], "checkpoint_path": report["checkpoint_path"],
                         "checkpoint_sha256": report["checkpoint_sha256"], "report_path": paths["report_path"],
                         "report_sha256": F.sha256(report_path), "stopped_by": report["stopped_by"],
                         "training_loop_hours": report["training_loop_hours"],
                         "resources": {"reservation": reservation | {"status": "used"},
                                       "max_hours": reservation["max_hours"]}}
        collected.append(key)
    R.atomic_json(manifest_path, manifest)
    final = status["state"] == "complete" or args.final
    if final and plan["status"] != "closed":
        vm = run_command(describe(plan["vm"])["argv"], None).strip()
        if vm != "TERMINATED":
            raise ValueError(f"The VM is {vm}, not TERMINATED; a plan closes only once its VM is stopped")
    if plan["status"] != "closed":
        ledger = G.record_uptime(ledger, plan["plan_id"], status["sessions"], final)
        R.atomic_json(ledger_path, ledger)
    elif plan["measured"]["sessions"] != status["sessions"]:
        raise ValueError("The plan is closed but the driver has run since; record the new sessions by hand")
    measured = next(p for p in ledger["plans"] if p["plan_id"] == plan["plan_id"])["measured"]
    print(json.dumps({"collected": collected, "driver_state": status["state"], "plan_closed": final,
                      "vm_hours": measured["vm_hours"], "usd": measured["usd"],
                      "committed_usd": G.committed_usd(ledger)}, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default=PROTOCOL)
    parser.add_argument("--ledger", default=LEDGER)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("launch")
    one.add_argument("--execute", action="store_true", help="Run the commands; the default is a dry run")
    one.add_argument("--restart", metavar="PLAN_ID")
    one.add_argument("--store", default=STORE)
    one.add_argument("--workdir", help="Local directory for the code archive and plan")
    one.add_argument("--vm-python", default="python3")
    two = sub.add_parser("collect")
    two.add_argument("--plan-id", required=True)
    two.add_argument("--store", help="Defaults to the plan's store")
    two.add_argument("--final", action="store_true",
                     help="Close the plan although the driver did not complete (the VM must be TERMINATED)")
    args = parser.parse_args(argv)
    try:
        return launch(args) if args.command == "launch" else collect(args)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        print(f"{args.command} stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
