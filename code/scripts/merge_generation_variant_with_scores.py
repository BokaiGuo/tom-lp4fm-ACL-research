#!/usr/bin/env python3
"""Attach a paired generation variant to a fixed score profile.

This keeps complete-sequence score columns from the profile and replaces only
generation-prefixed columns from a same-row generation replay.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["stimulus_id"]: row for row in rows}
    if len(rows) != 720 or len(indexed) != 720:
        raise ValueError(f"{path}: expected 720 unique rows")
    return indexed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-profile", required=True, type=Path)
    parser.add_argument("--generation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    scores, generations = read(args.score_profile), read(args.generation)
    if set(scores) != set(generations):
        raise ValueError("score and generation stimulus IDs differ")
    rows = []
    for key in sorted(scores):
        row = dict(scores[key])
        row.update({name: value for name, value in generations[key].items() if name.startswith("generation_")})
        rows.append(row)
    fields = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output": str(args.output), "rows": len(rows), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
