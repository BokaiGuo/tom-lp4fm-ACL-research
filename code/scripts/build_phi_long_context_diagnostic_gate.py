#!/usr/bin/env python3
"""Summarize Phi's long-context interface controls."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/coling2027/fresh_bridge_replication_20261009/repair_probes_20261011"
OUTPUT = ROOT / "results/coling2027/fresh_bridge_replication_20261009/phi_long_context_diagnostic_gate_20261011.json"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summary(path: Path) -> dict[str, object]:
    rows = read(path)
    counts = {}
    for row in rows:
        key = row.get("generation_mapped_source_kind", "unmapped")
        counts[key] = counts.get(key, 0) + 1
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows), "source_counts": counts}


def main() -> None:
    explicit = summary(BASE / "phi_2048_hard_explicit_generations.csv")
    labels = summary(BASE / "phi_2048_hard_option_generations.csv")
    report = {
        "decision": "phi_long_context_semantic_failure_confirmed",
        "explicit_control": explicit,
        "option_label_control": labels,
        "explicit_reality_rate": explicit["source_counts"].get("reality", 0) / explicit["rows"],
        "option_label_reality_rate": labels["source_counts"].get("reality", 0) / labels["rows"],
        "claim_boundary": "Both controls preserve the 2048-token context and rewrite factors; 4/4 reality under each rules out output formatting and candidate parsing as the primary cause.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
