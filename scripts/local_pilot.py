"""Train every declared v2 run (`final_v2.declared_runs`) on this Mac's GPU (MPS), one run at a time: the pilot in the
GCP plan's order (`gcp_pilot.pilot_order`), then, once `final_matrix.variant` is filled, the final runs on folds 2 and
3, the short XChrom runs first, then main_reg and adaln_reg on fold 2, then on fold 3. The chosen variant's fold-1
runs are pilot runs, so they run once.

It first runs `scripts/final_runs.py --dry-run` to write or check the v2 manifest. Each run then goes through
`scripts/final_runs.py --run KEY --device mps --reservation FILE` in its own process group, with a local reservation
at the run's mps cap (`final_runs.local_reservation`); the CLI writes the checkpoints, the report and the manifest
entry at the repo's own paths. A run whose report exists is skipped; a run with checkpoints resumes (`--resume`). A
failed run is retried once. A run still going once its wall time, counted from its first attempt, passes its cap plus
OVERHEAD_HOURS is killed with its process group and fails without a retry. The runner stops at the first run that
fails, and on Ctrl-C, SIGTERM or SIGHUP, killing the run in progress; started again, it picks up where it stopped.

It logs to `WORK/pilot.log` (each run's output to `WORK/logs/`), writes `WORK/status.json`, and holds
`caffeinate -i -s -w PID` on itself so the Mac stays awake while it lives. It also holds an exclusive lock on
`WORK/pilot.lock`, which each run inherits, so a second start is refused while this runner or a run it started lives.
`--dry-run` prints the plan.
"""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gcp_pilot import PROTOCOL, pilot_order  # noqa: E402

from ml4fg import final_eval as F, final_runs as R, final_v2 as V  # noqa: E402

DEVICE = "mps"
RETRIES = 1
# The GCP reservation's per-run overhead with one retry (gcp_budget.reservation): 0.25 h per attempt, x 2, plus
# 0.25 h of lost work.
OVERHEAD_HOURS = 0.75
WORK = "results/phase7/pbmc-v2/local-pilot"
CAFFEINATE = ["caffeinate", "-i", "-s", "-w"]


def now():
    return datetime.now(timezone.utc).isoformat()


def run_order(protocol):
    pilot = pilot_order(protocol)
    final = [run for run in V.declared_runs(protocol) if run not in pilot]
    return pilot + sorted(final, key=lambda run: (run["model"] != "xchrom_tf", run["fold"],
                                                  V.MODELS.index(run["model"])))


def plan(protocol, keys=None):
    """Every declared run in `run_order`, each with its mps cap and its checkpoint directory and report under ROOT."""
    runs = run_order(protocol)
    known = [F.run_key(run) for run in runs]
    if keys is not None and set(keys) - set(known):
        raise ValueError(f"Not declared runs: {', '.join(sorted(set(keys) - set(known)))}")
    jobs = []
    for run in runs:
        if keys is None or F.run_key(run) in keys:
            paths = R.run_paths(protocol, run)
            jobs.append({"run_key": F.run_key(run), "max_hours": V.cap_hours(protocol, run, DEVICE),
                         "checkpoint_dir": ROOT / paths["checkpoint_dir"], "report": ROOT / paths["report_path"]})
    return jobs


def hold_lock(work):
    """An exclusive lock on `work/pilot.lock`, held while the returned file stays open, or None if it is taken."""
    work.mkdir(parents=True, exist_ok=True)
    stream = (work / "pilot.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


class Pilot:
    def __init__(self, args, jobs, lock):
        self.args, self.jobs, self.work, self.lock = args, jobs, ROOT / args.work, lock
        (self.work / "logs").mkdir(parents=True, exist_ok=True)
        (self.work / "reservations").mkdir(exist_ok=True)
        self.status = {"device": DEVICE, "pid": os.getpid(), "started_at": now(), "state": "running",
                       "runs": {j["run_key"]: {"state": "pending", "attempts": 0, "exit_codes": []} for j in jobs}}

    def log(self, message):
        line = f"{now()} {message}"
        print(line, flush=True)
        with (self.work / "pilot.log").open("a") as stream:
            stream.write(line + "\n")

    def save_status(self):
        self.status["updated_at"] = now()
        R.atomic_json(self.work / "status.json", self.status)

    def cli(self, *extra):
        return [self.args.python, "-s", str(ROOT / "scripts/final_runs.py"), "--protocol", str(ROOT / self.args.protocol),
                *extra]

    def call(self, command, log_name, seconds=None):
        """Run `command` in its own process group, its output appended to `logs/log_name`. Returns its exit code and
        whether it was killed for outliving `seconds`. The group is also killed on Ctrl-C or a signal."""
        with (self.work / "logs" / log_name).open("a") as out:
            process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True,
                                       pass_fds=(self.lock.fileno(),),
                                       env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
            try:
                return process.wait(timeout=seconds), False
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return process.wait(), True
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    def train(self, job):
        key, state = job["run_key"], self.status["runs"][job["run_key"]]
        if job["report"].exists():
            state["state"] = "done"
            self.log(f"skip {key}: its report exists")
            self.save_status()
            return
        reservation = self.work / "reservations" / (key.replace("/", "_") + ".json")
        R.atomic_json(reservation, R.local_reservation(key, DEVICE, job["max_hours"]))
        deadline = time.monotonic() + (job["max_hours"] + OVERHEAD_HOURS) * 3600
        for _ in range(1 + RETRIES):
            resume = bool(list(job["checkpoint_dir"].glob("ckpt-*.pt")))
            command = self.cli("--run", key, "--device", DEVICE, "--reservation", str(reservation),
                               *(["--resume"] if resume else []))
            state |= {"state": "running", "attempts": state["attempts"] + 1}
            self.log(f"{'resume' if resume else 'start'} {key}: {' '.join(command)}")
            self.save_status()
            code, killed = self.call(command, key.replace("/", "_") + ".log", max(0.0, deadline - time.monotonic()))
            if killed:
                state |= {"state": "failed", "exit_codes": state["exit_codes"] + [code]}
                raise RuntimeError(f"{key} ran past its {job['max_hours'] + OVERHEAD_HOURS:.4f} h bound")
            state["exit_codes"].append(code)
            if code == 0 and job["report"].exists():
                state["state"] = "done"
                self.log(f"done {key}")
                self.save_status()
                return
            self.log(f"{key} exited {code}")
        state["state"] = "failed"
        raise RuntimeError(f"{key} failed {state['attempts']} attempt(s)")

    def run(self):
        self.save_status()
        if self.call(self.cli("--dry-run"), "manifest.log")[0] != 0:
            raise RuntimeError(f"final_runs.py --dry-run failed; see {self.work / 'logs/manifest.log'}")
        for job in self.jobs:
            self.train(job)
        self.status["state"] = "complete"


def stop(signum, frame):
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default=PROTOCOL)
    parser.add_argument("--runs", nargs="+", metavar="KEY", help="Only these declared runs, still in plan order")
    parser.add_argument("--work", default=WORK, help="Log, status and reservation directory, relative to the repo")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit")
    args = parser.parse_args(argv)
    try:
        protocol = F.read_json(ROOT / args.protocol)
        V.check_protocol(protocol)
        jobs = plan(protocol, args.runs)
    except (ValueError, KeyError, OSError) as exc:
        print(f"local pilot stopped: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        for job in jobs:
            step = "skip: its report exists" if job["report"].exists() else \
                "resume" if list(job["checkpoint_dir"].glob("ckpt-*.pt")) else "start"
            print(f"{job['run_key']}: {DEVICE}, max_hours {job['max_hours']}, killed past "
                  f"{job['max_hours'] + OVERHEAD_HOURS:.2f} h from its first attempt; {step}")
        print(f"total: {len(jobs)} runs, at most {sum(j['max_hours'] + OVERHEAD_HOURS for j in jobs):.2f} h; "
              f"protocol {protocol['status']}")
        return 0
    if protocol["status"] != "frozen":
        print("local pilot stopped: freeze the protocol before training", file=sys.stderr)
        return 2
    work = ROOT / args.work
    lock = hold_lock(work)
    if lock is None:
        pid = F.read_json(work / "status.json").get("pid") if (work / "status.json").exists() else None
        print(f"local pilot stopped: another runner (pid {pid} in status.json), or a run it started, still holds "
              f"{work / 'pilot.lock'}", file=sys.stderr)
        return 2
    pilot = Pilot(args, jobs, lock)
    # A signal already ignored stays ignored, so under nohup a closed terminal does not stop the runner.
    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP)
                if signal.getsignal(s) is not signal.SIG_IGN}
    awake = subprocess.Popen(CAFFEINATE + [str(os.getpid())])
    try:
        pilot.run()
        return 0
    except BaseException as exc:
        pilot.status |= {"state": "stopped" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                         "error": f"{type(exc).__name__}: {exc}"}
        pilot.log(f"{pilot.status['state']}: {pilot.status['error']}")
        return 1
    finally:
        pilot.save_status()
        awake.terminate()
        awake.wait()
        for s, handler in previous.items():
            signal.signal(s, handler)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
