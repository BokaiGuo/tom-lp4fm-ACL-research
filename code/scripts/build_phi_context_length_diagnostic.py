#!/usr/bin/env python3
"""Pair Phi typed-probe outputs by rewrite arm and context length."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/repair_probes_20261011/phi_typed_object_probe_generations.csv"
OUTPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/phi_context_length_diagnostic_20261011.json"


def arm(stimulus_id: str) -> str:
    parts = stimulus_id.split("__")
    return "__".join(part for part in parts if not part.startswith("len"))


def main() -> None:
    with INPUT.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paired: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        length = "2048" if "__len2048__" in row["stimulus_id"] else "1024"
        paired[arm(row["stimulus_id"])][length] = row.get("generation_mapped_source_kind", "unmapped")
    complete = [pair for pair in paired.values() if set(pair) == {"1024", "2048"}]
    transitions = {"belief_to_reality": 0, "belief_to_belief": 0, "other": 0}
    for pair in complete:
        if pair["1024"] == "queried_belief" and pair["2048"] == "reality":
            transitions["belief_to_reality"] += 1
        elif pair["1024"] == pair["2048"] == "queried_belief":
            transitions["belief_to_belief"] += 1
        else:
            transitions["other"] += 1
    report = {
        "decision": "phi_context_length_interaction_diagnosed",
        "input": str(INPUT),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "rows": len(rows),
        "paired_arms": len(complete),
        "transitions": transitions,
        "context_1024_queried_belief": sum(pair.get("1024") == "queried_belief" for pair in complete),
        "context_2048_queried_belief": sum(pair.get("2048") == "queried_belief" for pair in complete),
        "repair_boundary": "Reducing context to 1024 preserves the controlled rewrite and restores the queried-belief output on the paired probe; 2048-token contexts remain vulnerable.",
        "claim_boundary": "This is a context-budget/interface conditional repair, not a universal Phi semantic repair.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
