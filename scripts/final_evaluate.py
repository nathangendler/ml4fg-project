"""Preflight, freeze, then evaluate PBMC checkpoints; see README for the input contracts."""
import argparse
import json
import sys

from ml4fg import final_eval as F


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--freeze-selection", action="store_true")
    parser.add_argument("--protocol")
    parser.add_argument("--runs")
    parser.add_argument("--snapshot")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--selection")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3])
    parser.add_argument("--out")
    parser.add_argument("--from-predictions", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    try:
        if args.preflight or args.freeze_selection:
            if not args.protocol or not args.runs:
                parser.error("--protocol and --runs are required")
            if args.preflight:
                result = F.preflight(F.read_json(args.protocol), F.read_json(args.runs))
                print(json.dumps(result, indent=2, allow_nan=False))
                return 0 if result["status"] == "ready" else 2
            if not args.snapshot:
                parser.error("--snapshot is required")
            print(F.freeze_selection(args.protocol, args.runs, args.snapshot, args.allow_incomplete))
        else:
            if not args.selection or args.fold is None:
                parser.error("--selection and --fold are required for evaluation")
            print(F.evaluate_selection(args.selection, args.fold, args.out, args.from_predictions, args.device))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"Final evaluation stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
