#!/usr/bin/env python3
"""Compare two deterministic generation policies on the same frozen rows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError(f"{path}: expected 720 unique rows")
    return {row["stimulus_id"]: row for row in rows}


def summarize(rows: dict[str, dict[str, str]]) -> dict[str, object]:
    mapped = [row for row in rows.values() if row["generation_mapping_status"] == "mapped_unique"]
    source_counts: dict[str, int] = {}
    for row in mapped:
        kind = row["generation_mapped_source_kind"]
        source_counts[kind] = source_counts.get(kind, 0) + 1
    return {
        "rows": len(rows),
        "mapped": len(mapped),
        "mapping_rate": len(mapped) / len(rows),
        "source_counts": source_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--greedy", required=True)
    parser.add_argument("--beam", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    greedy_path, beam_path = Path(args.greedy), Path(args.beam)
    greedy, beam = read(greedy_path), read(beam_path)
    if set(greedy) != set(beam):
        raise ValueError("decoding outputs do not contain the same stimulus IDs")
    changed = [
        stimulus_id
        for stimulus_id in sorted(greedy)
        if greedy[stimulus_id]["generation_mapped_source_kind"]
        != beam[stimulus_id]["generation_mapped_source_kind"]
        or greedy[stimulus_id]["generation_mapping_status"]
        != beam[stimulus_id]["generation_mapping_status"]
    ]
    output = {
        "decision": "decoding_policy_sensitivity_complete",
        "greedy": {
            "path": str(greedy_path),
            "sha256": hashlib.sha256(greedy_path.read_bytes()).hexdigest(),
            "summary": summarize(greedy),
        },
        "beam": {
            "path": str(beam_path),
            "sha256": hashlib.sha256(beam_path.read_bytes()).hexdigest(),
            "summary": summarize(beam),
        },
        "paired_source_decision_changes": len(changed),
        "changed_stimulus_ids": changed,
        "interpretation": (
            "Beam and greedy produce the same mapped source on every row"
            if not changed
            else "Decoding policy changes mapped source decisions; inspect changed rows"
        ),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
