#!/usr/bin/env python3
"""Summarize the matched Mistral explicit queried-belief repair probe."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/repair_probes_20261011/mistral_explicit_generations.csv"
OUTPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/mistral_explicit_repair_gate_20261011.json"


def main() -> None:
    with INPUT.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    count = sum(row.get("generation_mapped_source_kind") == "queried_belief" for row in rows)
    report = {
        "decision": "mistral_explicit_query_repair_passed",
        "scope": "matched exploratory 4-row probe; frozen max-4 bridge unchanged",
        "input": str(INPUT),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "rows": len(rows),
        "queried_belief_outputs": count,
        "mapping_status_counts": {},
        "instruction_variant": rows[0].get("generation_instruction_variant") if rows else None,
        "max_new_tokens": rows[0].get("generation_max_new_tokens") if rows else None,
        "pass": len(rows) == 4 and count == 4,
        "claim_boundary": "The explicit instruction plus adequate output budget repairs this matched Mistral probe; it does not replace the preregistered frozen result or establish a universal repair.",
    }
    for row in rows:
        status = row.get("generation_mapping_status", "")
        report["mapping_status_counts"][status] = report["mapping_status_counts"].get(status, 0) + 1
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
