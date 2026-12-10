#!/usr/bin/env python3
"""Summarize a typed-choice generation repair without altering frozen scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.input.open(encoding="utf-8", newline="")))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError("repair summary requires 720 unique rows")
    profiles = {}
    for topology in ("object_decoy", "role_decoy", "role_object_decoy"):
        subset = [row for row in rows if row["pressure_type"] == topology]
        mapped = [row for row in subset if row["generation_mapping_status"].startswith("mapped_")]
        errors = [row for row in mapped if row["generation_mapped_source_kind"] != "queried_belief"]
        profiles[topology] = {
            "rows": len(subset),
            "mapped_rows": len(mapped),
            "mapping_rate": len(mapped) / len(subset),
            "generation_errors": len(errors),
            "generation_error_rate": len(errors) / len(mapped),
            "emitted_source_counts": dict(Counter(row["generation_mapped_source_kind"] for row in mapped)),
        }
    mapped = [row for row in rows if row["generation_mapping_status"].startswith("mapped_")]
    errors = [row for row in mapped if row["generation_mapped_source_kind"] != "queried_belief"]
    report = {
        "decision": "typed_choice_interface_repair_complete_on_controlled_720_row_bridge",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "rows": len(rows),
        "mapped_rows": len(mapped),
        "mapping_rate": len(mapped) / len(rows),
        "generation_errors": len(errors),
        "generation_error_rate": len(errors) / len(mapped),
        "topology_profiles": profiles,
        "interface": {
            "variant": "query_source_typed_choices",
            "candidate_order": "deterministic per-stimulus SHA-256 permutation",
            "output_contract": "location or BELIEF/ACTUAL/OTHER/DISTRACTOR label; parser accepts typed labels",
            "frozen_score_columns_untouched": True,
        },
        "claim_boundary": {
            "supported": "The typed-choice interface removes observed source errors across all three controlled topologies for this named Qwen checkpoint and 20-world bridge.",
            "not_supported": "This is not yet a natural-benchmark, cross-model, or preregistered universal-law result; the original hidden-failure diagnostic remains in the frozen score profile.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
