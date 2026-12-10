#!/usr/bin/env python3
"""Merge frozen score rows with generation rows by stimulus_id."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["stimulus_id"]: row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--generations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    score_path, generation_path = Path(args.scores), Path(args.generations)
    scores, generations = read(score_path), read(generation_path)
    if len(scores) != 720 or len(generations) != 720 or set(scores) != set(generations):
        raise ValueError("score and generation inputs must have the same 720 stimulus IDs")
    rows = []
    for stimulus_id in sorted(scores):
        row = dict(scores[stimulus_id])
        row.update({key: value for key, value in generations[stimulus_id].items() if key not in row or not row[key]})
        rows.append(row)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    print({"rows": len(rows), "output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
