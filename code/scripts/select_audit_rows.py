#!/usr/bin/env python3
"""Select an exact, auditable subset for a follow-up candidate-set audit."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--where-field", required=True)
    parser.add_argument("--where-value", required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if row.get(args.where_field) == args.where_value]
    if not selected:
        raise ValueError("selection is empty")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected)
    print({"rows": len(selected), "output": str(args.output)})


if __name__ == "__main__":
    main()
