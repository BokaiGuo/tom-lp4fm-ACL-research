#!/usr/bin/env python3
"""Compare paired generation-interface variants without changing frozen labels.

The score columns are held fixed within a model.  Only generation outputs are
compared, so the report diagnoses whether a negative bridge direction is tied
to the answer-format suffix or to the candidate-set score itself.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["stimulus_id"]: row for row in rows}
    if len(rows) != 720 or len(indexed) != 720:
        raise ValueError(f"{path}: expected 720 unique rows")
    return indexed


def annotate(row: dict[str, str]) -> tuple[bool, bool]:
    score = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    pairwise = score["queried_belief"] > score["reality"]
    hidden = pairwise and max(score, key=score.get) != "queried_belief"
    return pairwise, hidden


def is_mapping_valid(row: dict[str, str]) -> bool:
    return (
        row.get("generation_mapping_status") == "mapped_unique"
        and bool(row.get("generation_mapped_source_kind"))
    )


def mapped_generation_error(row: dict[str, str]) -> bool | None:
    if not is_mapping_valid(row):
        return None
    return row["generation_mapped_source_kind"] != "queried_belief"


def outcome(row: dict[str, str]) -> str:
    if not is_mapping_valid(row):
        return "unmapped"
    return row["generation_mapped_source_kind"]


def rates(rows: dict[str, dict[str, str]]) -> dict[str, Any]:
    pair_hidden = []
    pair_visible = []
    for row in rows.values():
        pairwise, hidden = annotate(row)
        if not pairwise:
            continue
        is_error = mapped_generation_error(row)
        if is_error is None:
            continue
        (pair_hidden if hidden else pair_visible).append(is_error)

    def mean(values: list[bool]) -> float | None:
        return sum(values) / len(values) if values else None

    hidden_rate, visible_rate = mean(pair_hidden), mean(pair_visible)
    return {
        "mapped": sum(is_mapping_valid(row) for row in rows.values()),
        "mapping_rate": sum(is_mapping_valid(row) for row in rows.values()) / len(rows),
        "pairwise_correct": sum(annotate(row)[0] for row in rows.values()),
        "hidden_failures": sum(annotate(row)[1] for row in rows.values()),
        "generation_error_given_hidden": hidden_rate,
        "generation_error_given_no_hidden": visible_rate,
        "risk_difference": hidden_rate - visible_rate
        if hidden_rate is not None and visible_rate is not None
        else None,
    }


def parse_spec(raw: str) -> tuple[str, Path, Path]:
    parts = raw.split("|")
    if len(parts) != 3 or not all(parts):
        raise ValueError("--spec must be LABEL|BASE_CSV|VARIANT_CSV")
    return parts[0], Path(parts[1]), Path(parts[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="LABEL|baseline generation CSV|variant generation CSV (repeatable)",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    reports = []
    for raw in args.spec:
        label, base_path, variant_path = parse_spec(raw)
        base, variant = read(base_path), read(variant_path)
        if set(base) != set(variant):
            raise ValueError(f"{label}: baseline and variant stimulus IDs differ")
        transitions = Counter((outcome(base[k]), outcome(variant[k])) for k in sorted(base))
        changed = sum(a != b for a, b in transitions)
        base_rates, variant_rates = rates(base), rates(variant)
        reports.append(
            {
                "label": label,
                "n_rows": len(base),
                "baseline": {
                    "path": str(base_path),
                    "sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
                    "rates": base_rates,
                },
                "variant": {
                    "path": str(variant_path),
                    "sha256": hashlib.sha256(variant_path.read_bytes()).hexdigest(),
                    "rates": variant_rates,
                },
                "paired_source_decision_changes": changed,
                "paired_source_decision_change_rate": changed / len(base),
                "transitions": {
                    f"{left}->{right}": count
                    for (left, right), count in sorted(transitions.items())
                },
                "risk_difference_delta": (
                    variant_rates["risk_difference"] - base_rates["risk_difference"]
                    if variant_rates["risk_difference"] is not None
                    and base_rates["risk_difference"] is not None
                    else None
                ),
            }
        )
    output = {
        "decision": "paired_generation_interface_variant_diagnosis",
        "interpretation": (
            "The score rows and hidden-failure labels are held fixed within each "
            "model; changes therefore diagnose the generation interface, not a "
            "new candidate-set score."
        ),
        "models": reports,
        "claim_boundary": (
            "Descriptive interface sensitivity only; do not replace a frozen gate "
            "or infer a universal generation law from a favourable variant."
        ),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
