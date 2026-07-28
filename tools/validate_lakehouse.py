"""CLI: validate the lakehouse tables against their declared expectations.

Exits non-zero on any violation so it can gate a pipeline run or a scheduled
job. See src/fraud_aml/lakehouse/expectations.py for the expectation sets.

Usage:
    python tools/validate_lakehouse.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from fraud_aml.lakehouse import tables as lake  # noqa: E402
from fraud_aml.lakehouse.expectations import validate_lakehouse  # noqa: E402


def main() -> int:
    """Runs every expectation and prints a report.

    Returns:
        int: 0 if the lakehouse is clean, 1 if any expectation failed.
    """
    # Reason: expectations are skipped on empty tables, so a bare "OK" on an
    # empty lakehouse would read as a guarantee about data that isn't there.
    # Print what was actually inspected.
    counts = {
        "bronze": len(lake.read_bronze()),
        "silver": len(lake.read_silver()),
        "gold": len(lake.read_gold()),
        "aml_flags": len(lake.read_aml_flags()),
    }
    for table, n_rows in counts.items():
        print(f"  {table:<10} {n_rows:>8,} rows" + ("  (empty -- nothing checked)" if not n_rows else ""))
    print()

    violations = validate_lakehouse()

    if not violations:
        checked = [t for t, n in counts.items() if n]
        if not checked:
            print("lakehouse is empty -- no expectations were evaluated")
            return 0
        print(f"lakehouse OK -- no expectation violations across: {', '.join(checked)}")
        return 0

    print(f"{len(violations)} expectation violation(s):\n", file=sys.stderr)
    for violation in violations:
        print(f"  - {violation}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
