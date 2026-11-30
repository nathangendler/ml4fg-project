"""Compare frozen PBMC predictions with the registered paired bootstrap."""
import argparse
import json
import sys

from ml4fg.final_compare import compare, write_comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="100 replicates for timing only")
    parser.add_argument("--output", help="Separate scratch JSON, required only for --diagnostic")
    args = parser.parse_args(argv)
    if args.diagnostic != bool(args.output):
        parser.error("--diagnostic and a separate --output must be supplied together")
    try:
        report, timings = compare(args.protocol, args.selection, allow_incomplete=args.allow_incomplete,
                                  diagnostic=args.diagnostic, progress=lambda text: print(text, flush=True))
        path = write_comparisons(report, args.selection, diagnostic_output=args.output)
        print(json.dumps({"output": str(path), "timings": timings,
                          "projected_10000_replicate_seconds": sum(item["seconds"] for item in timings)
                             * 10000 / report["parameters"]["n_boot"]}, indent=2))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"Final comparison stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
