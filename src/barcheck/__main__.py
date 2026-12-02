"""Check a bar file from the command line: ``barcheck file.csv --tick 0.25``."""

import argparse
import json
import sys
from collections.abc import Sequence

from barcheck import check, read_csv


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report. Returns 1 if the file has an error, 2 if it can't be read, else 0."""
    parser = argparse.ArgumentParser(prog="barcheck", description="Can you trust this price file?")
    parser.add_argument("file")
    parser.add_argument("--tick", type=float, help="price step, e.g. 0.25 (inferred if left out)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        report = check(read_csv(args.file), tick=args.tick)
    except (OSError, ValueError) as e:
        print(f"barcheck: {e}", file=sys.stderr)
        return 2
    try:
        print(json.dumps(report.as_dict(), indent=1) if args.json else report)
    except BrokenPipeError:  # the reader stopped early, as `barcheck f.csv | head` does
        sys.stderr.close()
    return int(any(f.severity == "error" for f in report.findings))


if __name__ == "__main__":
    sys.exit(main())
