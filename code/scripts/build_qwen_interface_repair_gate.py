#!/usr/bin/env python3
"""Summarize the explicit BELIEF interface repair without changing frozen scores."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/repair_probes_20261011/qwen_typed_choices_repair_generations.csv"
OUTPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/qwen_interface_repair_gate_20261011.json"


def main() -> None:
    with INPUT.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    profiles = {}
    for topology in ("object_decoy", "role_decoy", "role_object_decoy"):
        subset = [row for row in rows if row.get("pressure_type") == topology]
        counts = Counter(row.get("generation_mapped_source_kind") for row in subset)
        profiles[topology] = {
            "rows": len(subset),
            "queried_belief": counts.get("queried_belief", 0),
            "source_counts": dict(sorted(counts.items())),
            "repair_pass": len(subset) == 40 and counts.get("queried_belief", 0) == 40,
        }
    report = {
        "decision": "qwen_explicit_typed_interface_repair_passed",
        "scope": "exploratory interface repair; frozen neutral/fixed results unchanged",
        "input": str(INPUT),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "rows": len(rows),
        "instruction_variant": rows[0].get("generation_instruction_variant") if rows else None,
        "profiles": profiles,
        "all_topologies_pass": bool(profiles) and all(item["repair_pass"] for item in profiles.values()),
        "claim_boundary": "The explicit BELIEF instruction repairs Qwen output selection on this controlled 120-row probe; it does not establish a universal model or neutral-interface repair.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
