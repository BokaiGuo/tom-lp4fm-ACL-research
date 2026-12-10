#!/usr/bin/env python3
"""Build a 720-row replay manifest with diagnostic rows first.

The replay runner validates the complete frozen row set.  This helper keeps
that contract while making a small, explicitly selected subset run first so a
CPU/offload replay can stop after the diagnostic rows.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--priority", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with args.priority.open(encoding="utf-8", newline="") as handle:
        priority = list(csv.DictReader(handle))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError("input must contain 720 unique frozen rows")
    priority_ids = [row["stimulus_id"] for row in priority]
    if not priority_ids or len(set(priority_ids)) != len(priority_ids):
        raise ValueError("priority rows must have unique stimulus IDs")
    by_id = {row["stimulus_id"]: row for row in rows}
    missing = [stimulus_id for stimulus_id in priority_ids if stimulus_id not in by_id]
    if missing:
        raise ValueError(f"priority rows missing from input: {missing}")
    priority_set = set(priority_ids)
    ordered = [by_id[stimulus_id] for stimulus_id in priority_ids]
    ordered.extend(row for row in rows if row["stimulus_id"] not in priority_set)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(ordered)
    print({"rows": len(ordered), "priority_rows": len(priority_ids), "output": str(args.output)})


if __name__ == "__main__":
    main()
