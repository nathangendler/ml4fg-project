"""Preflight, freeze, then evaluate PBMC checkpoints; see README for the input contracts."""
import argparse
import json
import sys

from ml4fg import final_eval as F, final_v2 as V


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
    parser.add_argument("--size", type=int, choices=V.SIZES, help="Metacell size of a v2 selection")
    parser.add_argument("--summary", action="store_true", help="Write a v2 selection's held-out headline SUMMARY.md")
    parser.add_argument("--out")
    parser.add_argument("--from-predictions", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    try:
        if args.preflight or args.freeze_selection:
            if not args.protocol or not args.runs:
                parser.error("--protocol and --runs are required")
            v2 = F.read_json(args.protocol).get("schema_version") == V.SCHEMA
            if args.preflight:
                result = (V if v2 else F).preflight(F.read_json(args.protocol), F.read_json(args.runs))
                print(json.dumps(result, indent=2, allow_nan=False))
                return 0 if result["status"] == "ready" else 2
            if not args.snapshot:
                parser.error("--snapshot is required")
            print((V if v2 else F).freeze_selection(args.protocol, args.runs, args.snapshot, args.allow_incomplete))
        elif args.selection and F.read_json(args.selection).get("schema_version") == V.SCHEMA:
            if args.summary:
                print(V.write_summary(args.selection))
            elif args.size is None or args.fold is None:
                parser.error("--size and --fold are required for v2 evaluation")
            else:
                print(V.evaluate(args.selection, args.size, args.fold, args.from_predictions, args.device))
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
