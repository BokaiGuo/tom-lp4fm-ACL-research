#!/usr/bin/env python3
"""Audit two or more frozen human natural-candidate validation sheets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


LABELS = ("A", "B", "C", "D")
STIMULUS_FIELDS = ("item_id", "dataset", "cluster_id", "context", "question",
                   *(f"candidate_{label}" for label in LABELS))
REQUIRED_GATES = frozenset({
    "provenance_cohen_kappa_at_least_0_80",
    "insertion_raw_agreement_at_least_0_80",
    "insertion_yes_rate_at_least_0_90",
    "exactly_one_belief_yes_rate_at_least_0_90",
    "generic_validity_yes_rate_at_least_0_90",
    "matching_raw_agreement_at_least_0_80",
    "matching_yes_rate_at_least_0_90",
    "mean_candidate_plausibility_at_least_4",
    "answer_form_compatible_rate_at_least_0_90",
})


def gates_pass(gates, required):
    return isinstance(gates, dict) and required <= gates.keys() and all(
        value is True for value in gates.values()
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete_gate(decision):
    return (isinstance(decision, dict)
            and decision.get("decision") == "natural_candidate_human_validity_gate_pass"
            and gates_pass(decision.get("gates"), REQUIRED_GATES))


def match_stimuli(actual, expected):
    if not expected or [tuple(row[field] for field in STIMULUS_FIELDS) for row in actual] != [
        tuple(row[field] for field in STIMULUS_FIELDS) for row in expected
    ]:
        raise ValueError("Stimulus fields differ from frozen validation sheet")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cohen_kappa(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        return math.nan
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    labels = set(left) | set(right)
    expected = sum(
        (left.count(label) / len(left)) * (right.count(label) / len(right))
        for label in labels
    )
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else math.nan


def completed(sheet: list[dict[str, str]]) -> bool:
    return bool(sheet) and all(
        row["insertion_preserves_original_question_yes_no_uncertain"].strip()
        and row["exactly_one_queried_belief_answer_yes_no_uncertain"].strip()
        and row["generic_is_plausible_but_not_source_typed_yes_no_uncertain"].strip()
        and row[
            "source_generic_length_frequency_mention_matched_yes_no_uncertain"
        ].strip()
        and row["exclude_item_0_1"].strip()
        and all(
            row[f"candidate_{label}_provenance_queried_belief_reality_other_source_generic_invalid_uncertain"].strip()
            and row[f"candidate_{label}_semantic_plausibility_1to5"].strip()
            and row[f"candidate_{label}_answer_form_compatible_yes_no_uncertain"].strip()
            for label in LABELS
        )
        for row in sheet
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", nargs="+", required=True)
    parser.add_argument("--hidden-key", required=True)
    parser.add_argument("--template", help="Original, unfilled blinded validation sheet")
    parser.add_argument("--validation-pack-decision")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    paths = [Path(p).stat() for p in args.annotations]
    if len({(p.st_dev, p.st_ino) for p in paths}) != len(paths):
        raise ValueError("Repeated annotation file cannot count as independent annotators")
    sheet_paths = [Path(path) for path in args.annotations]
    sheets = [read_csv(path) for path in sheet_paths]
    frozen = [(path, sheet) for path, sheet in zip(sheet_paths, sheets, strict=True)
              if completed(sheet)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(frozen) < 2:
        decision = {
            "decision": "natural_candidate_validation_waiting_for_humans",
            "n_submitted_sheets": len(sheets),
            "n_complete_human_annotators": len(frozen),
            "required": 2,
            "allowed_now": "Report the construction and validation packs as prepared only.",
            "forbidden_now": "Do not score models or claim natural candidate validity.",
        }
        output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(decision, indent=2))
        return

    if len(frozen) != 2:
        raise ValueError("Supply the two designated completed validator sheets")
    if not args.template or not args.validation_pack_decision:
        raise ValueError("The frozen blinded validation template and its pack decision are required")
    template_path = Path(args.template)
    hidden_path = Path(args.hidden_key)
    pack_path = Path(args.validation_pack_decision)
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    if (pack.get("decision") != "natural_candidate_blinded_validation_pack_ready"
        or pack.get("validation_template_sha256") != sha256(template_path)
        or pack.get("hidden_key_sha256") != sha256(hidden_path)):
        raise ValueError("Template or hidden key differs from the frozen validation pack")
    template = read_csv(template_path)
    (first_path, first), (second_path, second) = frozen
    match_stimuli(first, template)
    match_stimuli(second, template)
    if len({row["item_id"] for row in first}) != len(first):
        raise ValueError("duplicate annotation item")
    if [row["item_id"] for row in first] != [row["item_id"] for row in second]:
        raise ValueError("annotator item order or membership differs")
    provenance_left, provenance_right = [], []
    plausibility, compatibility = [], []
    for left_row, right_row in zip(first, second, strict=True):
        for label in LABELS:
            field = f"candidate_{label}_provenance_queried_belief_reality_other_source_generic_invalid_uncertain"
            valid_roles = {"queried_belief", "reality", "other_source", "generic",
                           "generic_plausible", "invalid", "uncertain"}
            if any(row[field].strip() not in valid_roles for row in (left_row, right_row)):
                raise ValueError(f"{left_row['item_id']}: invalid provenance label")
            provenance_left.append(left_row[field].strip())
            provenance_right.append(right_row[field].strip())
            plausibility.extend(
                (
                    float(left_row[f"candidate_{label}_semantic_plausibility_1to5"]),
                    float(right_row[f"candidate_{label}_semantic_plausibility_1to5"]),
                )
            )
            comp = f"candidate_{label}_answer_form_compatible_yes_no_uncertain"
            compatibility.extend((left_row[comp].strip(), right_row[comp].strip()))
    if any(not math.isfinite(value) or not 1 <= value <= 5 for value in plausibility):
        raise ValueError("Candidate plausibility must be in [1, 5]")
    insertion_left = [
        row["insertion_preserves_original_question_yes_no_uncertain"].strip()
        for row in first
    ]
    insertion_right = [
        row["insertion_preserves_original_question_yes_no_uncertain"].strip()
        for row in second
    ]
    exactly_one = [
        row["exactly_one_queried_belief_answer_yes_no_uncertain"].strip()
        for sheet in (first, second)
        for row in sheet
    ]
    generic_validity = [
        row["generic_is_plausible_but_not_source_typed_yes_no_uncertain"].strip()
        for sheet in (first, second)
        for row in sheet
    ]
    matching_left = [
        row[
            "source_generic_length_frequency_mention_matched_yes_no_uncertain"
        ].strip()
        for row in first
    ]
    matching_right = [
        row[
            "source_generic_length_frequency_mention_matched_yes_no_uncertain"
        ].strip()
        for row in second
    ]
    judgments = (insertion_left + insertion_right + exactly_one + generic_validity
                 + matching_left + matching_right + compatibility)
    if any(value not in {"yes", "no", "uncertain"} for value in judgments):
        raise ValueError("Invalid yes/no/uncertain judgment")
    if any(row["exclude_item_0_1"].strip() not in {"0", "1"} for row in first + second):
        raise ValueError("Invalid exclusion judgment")
    provenance_kappa = cohen_kappa(provenance_left, provenance_right)
    insertion_agreement = sum(
        a == b for a, b in zip(insertion_left, insertion_right, strict=True)
    ) / len(insertion_left)
    matching_agreement = sum(
        a == b for a, b in zip(matching_left, matching_right, strict=True)
    ) / len(matching_left)
    insertion_yes_rate = sum(
        value == "yes" for value in insertion_left + insertion_right
    ) / (2 * len(insertion_left))
    exactly_one_yes_rate = sum(value == "yes" for value in exactly_one) / len(exactly_one)
    generic_validity_yes_rate = sum(
        value == "yes" for value in generic_validity
    ) / len(generic_validity)
    matching_yes_rate = sum(
        value == "yes" for value in matching_left + matching_right
    ) / (2 * len(matching_left))
    mean_plausibility = sum(plausibility) / len(plausibility)
    compatibility_rate = sum(value == "yes" for value in compatibility) / len(compatibility)
    gates = {
        "provenance_cohen_kappa_at_least_0_80": provenance_kappa >= 0.80,
        "insertion_raw_agreement_at_least_0_80": insertion_agreement >= 0.80,
        "insertion_yes_rate_at_least_0_90": insertion_yes_rate >= 0.90,
        "exactly_one_belief_yes_rate_at_least_0_90": exactly_one_yes_rate >= 0.90,
        "generic_validity_yes_rate_at_least_0_90": generic_validity_yes_rate >= 0.90,
        "matching_raw_agreement_at_least_0_80": matching_agreement >= 0.80,
        "matching_yes_rate_at_least_0_90": matching_yes_rate >= 0.90,
        "mean_candidate_plausibility_at_least_4": mean_plausibility >= 4.0,
        "answer_form_compatible_rate_at_least_0_90": compatibility_rate >= 0.90,
    }
    key_rows = read_csv(hidden_path)
    key = {row["item_id"]: row for row in key_rows}
    if len(key) != len(key_rows):
        raise ValueError("duplicate hidden key item")
    if set(key) != {row["item_id"] for row in first}:
        raise ValueError("hidden key membership mismatch")
    for row in key_rows:
        if {row[f"candidate_{label}_role"] for label in LABELS} != {
            "queried_belief", "reality", "other_source", "generic_plausible"
        }:
            raise ValueError("Invalid hidden-key role assignment")
    decision = {
        "decision": (
            "natural_candidate_human_validity_gate_pass"
            if all(gates.values())
            else "natural_candidate_human_validity_gate_fail"
        ),
        "n_complete_human_annotators": len(frozen),
        "n_items": len(first),
        "validator_sha256": [sha256(first_path), sha256(second_path)],
        "validation_template_sha256": sha256(template_path),
        "hidden_key_sha256": sha256(hidden_path),
        "validation_pack_decision_sha256": sha256(pack_path),
        "provenance_cohen_kappa": provenance_kappa if math.isfinite(provenance_kappa) else None,
        "insertion_validity_raw_agreement": insertion_agreement,
        "insertion_validity_yes_rate": insertion_yes_rate,
        "exactly_one_queried_belief_yes_rate": exactly_one_yes_rate,
        "generic_validity_yes_rate": generic_validity_yes_rate,
        "source_generic_matching_raw_agreement": matching_agreement,
        "source_generic_matching_yes_rate": matching_yes_rate,
        "mean_candidate_plausibility": mean_plausibility,
        "answer_form_compatible_rate": compatibility_rate,
        "gates": gates,
        "allowed_now": (
            "Proceed to adjudication and frozen model-scoring manifest construction."
            if all(gates.values())
            else "Narrow or reconstruct the candidate pool before model scoring."
        ),
        "forbidden_now": "Do not infer human ToM or internal model mechanisms from this stimulus audit.",
    }
    output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
