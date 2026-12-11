"""Plan, audit, or execute one explicitly bounded PBMC replication run, or a data-v2 run named by --run."""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

from ml4fg import final_eval as F, final_runs as R, final_v2 as V


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--check-manifest", action="store_true")
    modes.add_argument("--check-budget", action="store_true")
    parser.add_argument("--manifest")
    parser.add_argument("--ledger", default="results/phase7/modal_usage.json")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3])
    parser.add_argument("--model", choices=R.PRIMARY)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", metavar="KEY", help="A v2 run by key, e.g. fold1/main_reg/seed0/v2-size30-plain")
    parser.add_argument("--reservation", help="JSON file of the run's reservation: GCP (ml4fg.gcp_budget) or local "
                                              "(final_runs.local_reservation)")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", type=int, metavar="STEPS")
    parser.add_argument("--dir", help="Required scratch directory for synthetic smoke (CPU or MPS)")
    args = parser.parse_args(argv)
    try:
        protocol = F.read_json(args.protocol)
        path = Path(args.manifest) if args.manifest else R.manifest_path(protocol)
        if args.dry_run:
            manifest = R.write_manifest(protocol, path)
            print(json.dumps({"manifest": str(path), "runs": len(manifest["runs"]),
                              "run_keys": [F.run_key(r) for r in manifest["runs"]],
                              "statuses": {status: sum(r["status"] == status for r in manifest["runs"])
                                           for status in sorted({r["status"] for r in manifest["runs"]})}}, indent=2))
            return 0
        if args.check_manifest:
            audit = R.check_manifest(protocol, F.read_json(path))
            print(json.dumps(audit, indent=2))
            return 0 if audit["selected_complete"] else 2
        if args.check_budget:
            from ml4fg.final_budget import CAPS, accounting
            ledger = F.read_json(args.ledger)
            audit = accounting(ledger)
            verified = ledger["replication_budget"]["price_verified_date"]
            if date.fromisoformat(verified) != date.today():
                raise ValueError("Budget check requires a current price verification date")
            ready = audit["remaining_usd"] >= audit["future_inference_reserve_usd"] + 3 and all(
                audit["by_purpose_usd"][p] < cap for p, cap in CAPS.items() if p in ("training", "pilot"))
            print(json.dumps(audit | {"price_verified_date": verified,
                                     "status": "within_budget" if ready else "insufficient_headroom"}, indent=2))
            return 0 if ready else 2
        if args.run is not None:
            if args.fold is not None or args.model is not None or not R.v2(protocol):
                parser.error("--run names a v2 run by key, without --fold or --model")
            specs = [r for r in V.declared_runs(protocol) if F.run_key(r) == args.run]
            if len(specs) != 1:
                raise ValueError(f"Run is not declared in the v2 protocol: {args.run}")
            spec = specs[0]
        elif args.fold is None or args.model is None:
            parser.error("Training/smoke requires --run, or --fold and --model")
        else:
            spec = {"fold": args.fold, "model": args.model, "seed": args.seed}
        if args.smoke is not None:
            if not args.dir:
                parser.error("--smoke requires --dir outside production outputs")
            if args.reservation:
                parser.error("--reservation is only for production training")
            run = spec
        else:
            if args.dir:
                parser.error("--dir is only available for synthetic smoke")
            manifest = F.read_json(path)
            if manifest["protocol_sha256"] != R.protocol_digest(protocol):
                raise ValueError("Manifest protocol hash mismatch")
            matches = [r for r in manifest["runs"] if F.run_key(r) == F.run_key(spec)]
            if len(matches) != 1:
                raise ValueError("Exactly one registered run is required")
            run = matches[0]
            if args.reservation:
                reservation = F.read_json(args.reservation)
                run["resources"] = {"reservation": reservation, "max_hours": reservation["max_hours"]}
        result = R.run_one(protocol, run | {"resume": args.resume}, device=args.device,
                           max_hours=args.max_hours, smoke=args.smoke, scratch_dir=args.dir)
        if args.smoke is None:
            run |= {k: result[k] for k in ("status", "checkpoint_path", "checkpoint_sha256", "report_path",
                                          "report_sha256", "stopped_by", "training_loop_hours")}
            if args.reservation:
                run["resources"]["reservation"]["status"] = "used"
            R.atomic_json(path, manifest)
        print(json.dumps({k: result[k] for k in ("status", "report_path", "checkpoint_path", "stopped_by")}, indent=2))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"Replication stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
