"""VM driver for one admitted GCP plan (`scripts/gcp_pilot.py launch` writes the plan and starts this driver).

Trains the plan's runs one at a time, in plan order, each through `scripts/final_runs.py --run KEY` with the run's
reservation. While a run trains, new checkpoint files go to the store every `--sync-seconds`; after it ends, its
checkpoint directory and report do. On a restart it skips every run whose report is local or in the store, and
resumes a partial run from its checkpoints, pulled back from the store when the local disk lost them. A failed run
is retried `retries` times (the plan's), then the driver stops. A run still going once its wall time passes its
reservation's `max_hours + overhead_hours` is killed and fails without a retry. It writes `driver/status.json` to the
store after every run and every sync tick, copies its logs to `driver/logs/`, and always ends with the `--power-off`
command, on success, on error and on SIGTERM. A session starts at kernel boot (`--uptime`). At start it schedules
`--deadline` at the plan's worst-case VM hours less the hours its sessions used, this boot's included, so a hung
driver still stops the VM.

`--smoke STEPS --scratch DIR` runs the CLI's synthetic CPU smoke instead, with every path under DIR; with a local
directory as `--store` it exercises the same restart logic without the cloud.
"""
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gcp_store import open_store  # noqa: E402

KEEP = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_import():
    """The shipped `src` must be the ml4fg this process and its children import, not an older editable install."""
    import ml4fg
    if not Path(ml4fg.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError(f"ml4fg imports from {ml4fg.__file__}, not {ROOT / 'src'}")


class Driver:
    def __init__(self, args, plan, plan_sha256):
        self.args, self.plan, self.store = args, plan, open_store(args.store)
        self.smoke = args.smoke is not None
        self.base = Path(args.scratch).resolve() if self.smoke else ROOT
        self.work = self.base / "driver"
        self.logs = self.work / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.status = {"plan_id": plan["plan_id"], "plan_sha256": plan_sha256, "state": "running", "sessions": [],
                       "runs": {r["run_key"]: {"state": "pending", "attempts": 0, "exit_codes": []} for r in plan["runs"]}}
        previous = self.work / "previous-status.json"
        if self.store.get("driver/status.json", previous):
            old = json.loads(previous.read_text())
            if old["plan_sha256"] != plan_sha256:
                raise ValueError("The store holds another plan's status; use a new store prefix")
            self.status["sessions"], self.status["runs"] = old["sessions"], old["runs"]
        booted = datetime.now(timezone.utc) - timedelta(seconds=float(Path(args.uptime).read_text().split()[0]))
        self.status["sessions"].append({"started_at": booted.isoformat(), "last_seen_at": now()})

    def log(self, message):
        line = f"{now()} {message}"
        print(line, flush=True)
        with (self.logs / "driver.log").open("a") as stream:
            stream.write(line + "\n")

    def save_status(self):
        self.status["sessions"][-1]["last_seen_at"] = self.status["updated_at"] = now()
        path = self.work / "status.json"
        path.write_text(json.dumps(self.status, indent=2, sort_keys=True) + "\n")
        self.store.put(path, "driver/status.json")

    def copy_logs(self):
        for path in sorted(self.logs.glob("*.log")):
            self.store.put(path, f"driver/logs/{path.name}")

    def hook(self, command, **values):
        self.log(f"hook: {command.format(**values)}")
        subprocess.run(command.format(**values), shell=True, check=True)

    def schedule_deadline(self):
        from ml4fg.gcp_budget import session_hours
        boot = self.plan["boot_hours_per_session"]
        used = sum(session_hours(s, boot) for s in self.status["sessions"])
        remaining = self.plan["worst_case"]["vm_hours"] - used
        if remaining <= 0:
            raise RuntimeError(f"Sessions used {used:.2f} of the plan's {self.plan['worst_case']['vm_hours']:.2f} VM hours")
        self.hook(self.args.deadline, minutes=math.ceil(remaining * 60))

    def paths(self, key):
        """(checkpoint dir, report) of a run; their store keys are the same paths relative to the base."""
        if self.smoke:
            run = self.base / "runs" / key
            return run / "checkpoints", run / "report.json"
        from ml4fg import final_eval as F, final_runs as R, final_v2 as V
        protocol = F.read_json(ROOT / self.plan["protocol_path"])
        spec = next(r for r in V.declared_runs(protocol) if F.run_key(r) == key)
        paths = R.run_paths(protocol, spec)
        return ROOT / paths["checkpoint_dir"], ROOT / paths["report_path"]

    def key(self, path):
        return str(Path(path).relative_to(self.base))

    def sync(self, directory, report=None):
        """Upload new checkpoints, the identity and persistence records and the report; then remove the checkpoints
        the run dropped from the store, so a failed upload never leaves the store without one."""
        prefix = self.key(directory) + "/"
        remote = set(self.store.list(prefix))
        local = sorted(directory.glob("ckpt-*.pt"))
        uploaded = [p for p in local if self.key(p) not in remote]
        for path in uploaded + [p for p in (directory / "identity.json", directory / "persistence.json") if p.exists()]:
            self.store.put(path, self.key(path))
        names = {self.key(p) for p in local}
        for key in sorted(remote):
            if Path(key).name.startswith("ckpt-") and key.endswith(".pt") and key not in names and local:
                self.store.delete(key)
        if report is not None and report.exists():
            self.store.put(report, self.key(report))

    def restore(self, directory):
        """Pull the newest checkpoints and the identity back from the store when the local directory has none."""
        if list(directory.glob("ckpt-*.pt")):
            return
        remote = sorted(k for k in self.store.list(self.key(directory) + "/") if Path(k).name.startswith("ckpt-"))
        for key in remote[-KEEP:] + [self.key(directory / "identity.json")]:
            self.store.get(key, self.base / key)
        if remote:
            self.log(f"restored {len(remote[-KEEP:])} checkpoint(s) of {directory} from the store")

    def command(self, reservation, directory, resume):
        key = reservation["run_key"]
        command = [self.args.python, "-s", str(ROOT / "scripts/final_runs.py"),
                   "--protocol", str(ROOT / self.plan["protocol_path"]), "--run", key, "--device", self.args.device]
        if self.smoke:
            command += ["--smoke", str(self.args.smoke), "--dir", str(directory.parent)]
        else:
            path = self.work / "reservations" / (key.replace("/", "_") + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reservation, indent=2, sort_keys=True) + "\n")
            command += ["--reservation", str(path)]
        return command + (["--resume"] if resume else [])

    def train(self, reservation):
        key = reservation["run_key"]
        state = self.status["runs"][key]
        directory, report = self.paths(key)
        if report.exists() or self.key(report) in self.store.list(self.key(report)):
            if report.exists():
                self.sync(directory, report)
            state["state"] = "done"
            self.log(f"skip {key}: its report exists")
            self.save_status()
            return
        began, limit = time.monotonic(), (reservation["max_hours"] + reservation["overhead_hours"]) * 3600
        for _ in range(1 + self.plan["retries"]):
            self.restore(directory)
            resume = bool(list(directory.glob("ckpt-*.pt")))
            command = self.command(reservation, directory, resume)
            state |= {"state": "running", "attempts": state["attempts"] + 1}
            self.log(f"{'resume' if resume else 'start'} {key}: {' '.join(command)}")
            self.save_status()
            with (self.logs / (key.replace("/", "_") + ".log")).open("a") as out:
                process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT,
                                           env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
                while True:
                    try:
                        code = process.wait(timeout=self.args.sync_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        if directory.exists():
                            self.sync(directory)
                        self.save_status()
                        if time.monotonic() - began > limit:
                            process.kill()
                            state |= {"state": "failed", "exit_codes": state["exit_codes"] + [process.wait()]}
                            raise RuntimeError(f"{key} ran past its reserved {limit / 3600:.4f} h")
            state["exit_codes"].append(code)
            if code == 0 and report.exists():
                self.sync(directory, report)
                state |= {"state": "done", "report_sha256": sha256(report)}
                self.log(f"done {key}")
                self.save_status()
                self.copy_logs()
                return
            self.log(f"{key} exited {code}")
        state["state"] = "failed"
        raise RuntimeError(f"{key} failed {state['attempts']} attempt(s)")

    def inputs(self):
        for relative, expected in self.plan["inputs"].items():
            path = ROOT / relative
            if path.is_file() and sha256(path) == expected:
                continue
            temporary = path.with_name(path.name + ".part")
            if not self.store.get(relative, temporary) or sha256(temporary) != expected:
                raise ValueError(f"Input missing from the store or hash mismatch: {relative}")
            temporary.replace(path)
        self.log(f"{len(self.plan['inputs'])} inputs match the plan's hashes")

    def check_code(self):
        if sha256(ROOT / self.plan["protocol_path"]) != self.plan["protocol_sha256"]:
            raise ValueError("The protocol differs from the plan's")
        if not self.smoke and (ROOT / "VERSION").read_text().strip() != self.plan["code_version"]:
            raise ValueError("The shipped code is not the plan's commit")

    def run(self):
        self.save_status()
        checked_import()
        self.check_code()
        self.schedule_deadline()
        if not self.smoke:
            self.inputs()
            subprocess.run([self.args.python, "-s", str(ROOT / "scripts/final_runs.py"), "--protocol",
                            str(ROOT / self.plan["protocol_path"]), "--dry-run"], check=True, cwd=ROOT,
                           env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
        for reservation in self.plan["runs"]:
            self.train(reservation)
        self.status["state"] = "complete"


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", required=True, help="gs://bucket/prefix, or a local directory for smokes")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--power-off", required=True, help="Shell command that powers the VM off")
    parser.add_argument("--deadline", required=True, help="Shell command scheduling a power-off in {minutes}")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--sync-seconds", type=float, default=60)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--uptime", default="/proc/uptime", help="Seconds since kernel boot; a session starts at boot")
    parser.add_argument("--smoke", type=int, metavar="STEPS")
    parser.add_argument("--scratch", help="Smoke only: every local path goes under this directory")
    args = parser.parse_args(argv)
    if (args.smoke is None) != (args.scratch is None):
        parser.error("--smoke and --scratch go together")
    signal.signal(signal.SIGTERM, terminate)
    driver = None
    try:
        if sha256(args.plan) != args.plan_sha256:
            raise ValueError("Plan hash mismatch")
        driver = Driver(args, json.loads(Path(args.plan).read_text()), args.plan_sha256)
        driver.run()
        return 0
    except BaseException as exc:
        if driver is not None:
            driver.status |= {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}
            driver.log(traceback.format_exc())
        else:
            traceback.print_exc()
        return 1
    finally:
        try:
            if driver is not None:
                driver.status["sessions"][-1]["ended_at"] = now()
                driver.save_status()
                driver.copy_logs()
        except BaseException:
            traceback.print_exc()
        subprocess.run(args.power_off, shell=True)


if __name__ == "__main__":
    raise SystemExit(main())
