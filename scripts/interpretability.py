"""Freeze and execute the controlled TF interpretation workflow."""

import argparse
import json
import sys

from ml4fg.interpretation import spec, workflow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Freeze identity-selected inputs before examining model effects"
    )
    prepare.add_argument("--selection", required=True)
    prepare.add_argument("--analysis-id", required=True)
    prepare.add_argument("--grid", choices=("test", "val"), default="test")
    prepare.add_argument("--n-regions", type=int, default=256)
    prepare.add_argument("--unit-limit", type=int, help="Validation sanity only")
    for name in ("validate", "scan", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--spec", required=True)
        if name == "run":
            command.add_argument("--fold", type=int, choices=(1, 2, 3))
            command.add_argument("--device", default="cpu")
        if name == "report":
            command.add_argument(
                "--from-tables",
                action="store_true",
                help="Regenerate figures without inference or bootstrap",
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = spec.prepare(
                args.selection,
                args.analysis_id,
                grid=args.grid,
                n_regions=args.n_regions,
                unit_limit=args.unit_limit,
            )
        elif args.command == "validate":
            result = {
                "status": "pass",
                "analysis_id": spec.validate(args.spec)["analysis_id"],
                "sha256": spec.F.sha256(spec.F.resolve(args.spec)),
            }
        elif args.command == "scan":
            result = workflow.scan(args.spec)
        elif args.command == "run":
            result = workflow.run(args.spec, number=args.fold, device=args.device)
        else:
            from ml4fg.interpretation.report import report

            result = report(args.spec, from_tables=args.from_tables)
        print(json.dumps(result, default=str, indent=2))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"Interpretation stopped: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
