"""Write the Modal job JSON for the v2 pilot matrix: one T4 call per run, its timeout set by the run's max_hours cap.

Dry run only: each job embeds the reservation it would need, priced at the ledger's verified rates, but nothing is
added to the ledger, uploaded or dispatched. Prints one cost line per job, the total, and whether the cumulative
ledger would admit the jobs.
"""
import argparse
import importlib.util
import json
import sys

from ml4fg import final_budget as B, final_eval as F, final_v2 as V
from ml4fg.paths import ROOT

SPEC = importlib.util.spec_from_file_location("modal_final", ROOT / "scripts/modal_final.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def job_id(run):
    return f"v2-f{run['fold']}-{run['model']}-{F.variant_key(run['variant'])}-s{run['seed']}"


def build_jobs(protocol_path, ledger):
    protocol = F.read_json(protocol_path)
    V.check_protocol(protocol)
    relative = F.relative(protocol_path)
    source = M.source_hash(ROOT)
    jobs = []
    for run in protocol["pilot_matrix"]:
        hours = V.cap_hours(protocol, run, "t4")
        timeout = M.train_timeout(hours)
        reservation = B.reservation(job_id(run), purpose="training", run_key=F.run_key(run), gpu="T4",
                                    timeout_seconds=timeout,
                                    price_verified_date=ledger["replication_budget"]["price_verified_date"])
        job = {"schema_version": 2, "job_id": job_id(run), "mode": "train", "gpu": "T4", "timeout_seconds": timeout,
               "reservation": reservation, "protocol_path": relative, "protocol_sha256": F.sha256(protocol_path),
               "source_sha256": source,
               "inputs": {relative: F.sha256(protocol_path)} | protocol["data"][V.data_key(run)]["files"],
               "runs": [run | {"resources": {"max_hours": hours}}]}
        M.validate_job(job)
        jobs.append(job)
    return jobs


def admission(ledger, jobs):
    """Whether the cumulative ledger would reserve every job, without changing it."""
    for job in jobs:
        try:
            ledger, _ = B.reserve(ledger, job["job_id"], purpose="training", run_key=job["reservation"]["run_key"],
                                  gpu=job["gpu"], timeout_seconds=job["timeout_seconds"])
        except ValueError as exc:
            return f"refused at {job['job_id']}: {exc}"
    return "admitted"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="results/final/protocol-v2.json")
    parser.add_argument("--ledger", default="results/phase7/modal_usage.json")
    parser.add_argument("--out", default="results/phase7/pbmc-v2/jobs")
    args = parser.parse_args(argv)
    try:
        ledger = F.read_json(ROOT / args.ledger)
        jobs = build_jobs(ROOT / args.protocol, ledger)
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            (out / f"{job['job_id']}.json").write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
            print(f"{job['job_id']}: T4 + 2 CPU + 8 GiB, max_hours {job['runs'][0]['resources']['max_hours']}, "
                  f"timeout {job['timeout_seconds']} s, at most ${job['reservation']['reserved_usd']:.2f}")
        total = sum(job["reservation"]["reserved_usd"] for job in jobs)
        print(f"total: {len(jobs)} jobs, at most ${total:.2f}; ledger: {admission(ledger, jobs)}")
    except (ValueError, KeyError, OSError) as exc:
        print(f"Job preparation stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
