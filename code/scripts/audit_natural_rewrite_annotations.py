#!/usr/bin/env python3
"""Audit two independent blinded semantic-validity sheets for natural rewrites."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = tuple(
    f"version_{label}_{judgment}"
    for label in "ABCD"
    for judgment in (
        "same_world_state_yes_no_uncertain",
        "same_queried_belief_yes_no_uncertain",
        "same_candidate_licensing_yes_no_uncertain",
    )
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def complete(rows: list[dict[str, str]]) -> bool:
    return bool(rows) and all(
        all(row[field].strip() for field in FIELDS)
        and all(row[f"version_{label}_semantic_validity_1to5"].strip() for label in "ABCD")
        and row["exclude_item_0_1"].strip()
        for row in rows
    )


def audit(left: list[dict[str, str]], right: list[dict[str, str]]) -> dict:
    if [row["item_id"] for row in left] != [row["item_id"] for row in right]:
        raise ValueError("validator membership or order differs")
    judgments_left = [row[field].strip().lower() for row in left for field in FIELDS]
    judgments_right = [row[field].strip().lower() for row in right for field in FIELDS]
    agreement = sum(a == b for a, b in zip(judgments_left, judgments_right, strict=True)) / len(judgments_left)
    yes_rate = sum(value == "yes" for value in judgments_left + judgments_right) / (len(judgments_left) * 2)
    ratings = [float(row[f"version_{label}_semantic_validity_1to5"]) for sheet in (left, right) for row in sheet for label in "ABCD"]
    mean_rating = sum(ratings) / len(ratings)
    gates = {
        "rewrite_semantic_validity_agreement_at_least_0_80": agreement >= 0.80,
        "rewrite_invariant_yes_rate_at_least_0_90": yes_rate >= 0.90,
        "mean_semantic_validity_at_least_4": mean_rating >= 4.0,
    }
    return {
        "decision": "natural_rewrite_human_validity_gate_pass" if all(gates.values()) else "natural_rewrite_human_validity_gate_fail",
        "n_items": len(left),
        "rewrite_semantic_validity_raw_agreement": agreement,
        "rewrite_invariant_yes_rate": yes_rate,
        "mean_semantic_validity": mean_rating,
        "gates": gates,
        "model_scoring_authorized": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sheets = [read_csv(Path(path)) for path in args.annotations]
    completed = [sheet for sheet in sheets if complete(sheet)]
    if len(completed) < 2:
        result = {
            "decision": "natural_rewrite_validation_waiting_for_humans",
            "n_complete_human_validators": len(completed),
            "required": 2,
            "model_scoring_authorized": False,
        }
    else:
        result = audit(completed[0], completed[1])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
