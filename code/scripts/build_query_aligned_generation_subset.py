#!/usr/bin/env python3
"""Freeze a 20-world query-aligned Stage69 generation subset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--prompt-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jsonl-output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with Path(args.prompt_manifest).open(encoding="utf-8") as handle:
        prompt_rows = {
            json.loads(line)["stimulus_id"]: json.loads(line)
            for line in handle
            if line.strip()
        }
    selected = [
        row
        for row in rows
        if "stage58-crossed-00020" <= row["crossed_item_id"] <= "stage58-crossed-00039"
        and row["lexical_rotation_id"] == "0"
    ]
    if len(selected) != 720 or len({row["stimulus_id"] for row in selected}) != 720:
        raise ValueError("query-aligned subset must contain 720 unique rows")
    if {row["instruction_target_kind"] for row in selected} != {"queried_belief"}:
        raise ValueError("subset is not query aligned")
    for row in selected:
        manifest_row = prompt_rows.get(row["stimulus_id"])
        if manifest_row is None or not manifest_row.get("prompt"):
            raise ValueError(f"missing frozen prompt for {row['stimulus_id']}")
        row["prompt"] = manifest_row["prompt"]
    fields = list(selected[0])
    if "prompt" not in fields:
        fields.append("prompt")
    counts = {}
    for row in selected:
        key = (row["pressure_type"], row["linguistic_axis"], row["linguistic_arm"], row["context_target_tokens"])
        counts[str(key)] = counts.get(str(key), 0) + 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    jsonl_output = Path(args.jsonl_output)
    jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(prompt_rows[row["stimulus_id"]], sort_keys=True) + "\n")
    decision = {
        "decision": "query_aligned_generation_subset_ready",
        "input": str(source),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output": str(output),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "jsonl_output": str(jsonl_output),
        "jsonl_output_sha256": hashlib.sha256(jsonl_output.read_bytes()).hexdigest(),
        "rows": len(selected),
        "crossed_worlds": sorted({row["crossed_item_id"] for row in selected}),
        "lexical_rotation_id": "0",
        "instruction_target_kind": "queried_belief",
        "stratum_counts": counts,
    }
    destination = Path(args.decision)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
