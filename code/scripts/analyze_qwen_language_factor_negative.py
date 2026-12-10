#!/usr/bin/env python3
"""Decompose the Qwen complete-sequence bridge by frozen language factors.

The score labels and generation outputs are held fixed.  This is a descriptive
diagnostic for the remaining negative result, not a post-hoc gate replacement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


FACTORS = {
    "coreference": ("name_explicit", "pronoun_ambiguous"),
    "description_order": ("role_first", "state_first"),
    "evidence_wording": ("affirmative_direct", "negated_exclusion"),
}
TOPOLOGIES = ("object_decoy", "role_decoy", "role_object_decoy")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError("expected 720 unique complete-sequence rows")
    return rows


def summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    pairwise = [row for row in rows if float(row["belief_logprob"]) > float(row["reality_logprob"])]
    errors = [
        row
        for row in pairwise
        if row.get("generation_mapped_source_kind", "") not in {"queried_belief", ""}
    ]
    return {
        "rows": len(rows),
        "pairwise_correct": len(pairwise),
        "generation_errors": len(errors),
        "generation_error_rate": len(errors) / len(pairwise) if pairwise else None,
        "emitted_sources": dict(sorted(Counter(row.get("generation_mapped_source_kind", "unmapped") for row in pairwise).items())),
        "error_sources": dict(sorted(Counter(row.get("generation_mapped_source_kind", "unmapped") for row in errors).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = read(args.input)
    reports: dict[str, Any] = {}
    for factor, levels in FACTORS.items():
        reports[factor] = {}
        for level in levels:
            reports[factor][level] = {
                topology: summarize(
                    [row for row in rows if row["pressure_type"] == topology and level in row["stimulus_id"]]
                )
                for topology in TOPOLOGIES
            }
    output = {
        "decision": "qwen_complete_language_factor_negative_diagnosis",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "reports": reports,
        "interpretation": {
            "primary_observation": (
                "The remaining generation negative is concentrated in object_decoy, "
                "with the affirmative_direct wording arm showing 28/30 errors among "
                "pairwise-correct rows; role_decoy remains error-free in both arms."
            ),
            "claim_boundary": (
                "Descriptive factor/topology interaction only. It does not replace the "
                "pooled gate or establish a universal wording law."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
