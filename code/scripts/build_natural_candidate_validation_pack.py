#!/usr/bin/env python3
"""Turn a frozen human constructor sheet into role-blinded validation sheets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


ROLES = (
    "queried_belief",
    "reality",
    "other_source",
    "generic_plausible",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def candidate_values(row: dict[str, str]) -> dict[str, str]:
    return {
        "queried_belief": row["queried_belief_candidate_official"].strip(),
        "reality": row["reality_candidate"].strip(),
        "other_source": row["other_source_candidate"].strip(),
        "generic_plausible": row["generic_plausible_candidate"].strip(),
    }


def eligible_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in rows:
        if row["eligibility_yes_no_uncertain"].strip().lower() != "yes":
            continue
        values = candidate_values(row)
        if not all(values.values()):
            raise ValueError(f"{row['construction_id']}: eligible row has blank candidate")
        if len({value.casefold() for value in values.values()}) != 4:
            raise ValueError(f"{row['construction_id']}: candidates are not distinct")
        if row["all_four_candidates_answer_same_question_yes_no"].strip().lower() != "yes":
            raise ValueError(f"{row['construction_id']}: answer compatibility not confirmed")
        if row["all_four_candidate_meanings_distinct_yes_no"].strip().lower() != "yes":
            raise ValueError(f"{row['construction_id']}: semantic distinctness not confirmed")
        output.append(row)
    return output


def build_validation_rows(
    rows: list[dict[str, str]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    public, hidden = [], []
    for row in eligible_rows(rows):
        rng = random.Random(f"{seed}|{row['construction_id']}")
        roles = list(ROLES)
        rng.shuffle(roles)
        values = candidate_values(row)
        labels = ("A", "B", "C", "D")
        public_row: dict[str, Any] = {
            "item_id": row["construction_id"],
            "dataset": row["dataset"],
            "cluster_id": row["cluster_id"],
            "context": row.get("intervened_context", "").strip() or row["context"],
            "question": row["original_question"],
        }
        hidden_row: dict[str, Any] = {
            "item_id": row["construction_id"],
            "set_id": row["set_id"],
            "target_agent": row["target_agent"],
            "other_source_provenance": row["other_source_provenance"],
            "reality_evidence_quote": row["reality_evidence_quote"],
            "other_source_evidence_quote": row["other_source_evidence_quote"],
            "generic_candidate_rationale": row["generic_candidate_rationale"],
            "base_context": row["context"],
            "other_source_intervention_sentence": row.get(
                "other_source_intervention_sentence", ""
            ),
            "intervention_insertion_location": row.get(
                "intervention_insertion_location", ""
            ),
        }
        for label, role in zip(labels, roles, strict=True):
            public_row[f"candidate_{label}"] = values[role]
            public_row[f"candidate_{label}_provenance_queried_belief_reality_other_source_generic_invalid_uncertain"] = ""
            public_row[f"candidate_{label}_semantic_plausibility_1to5"] = ""
            public_row[f"candidate_{label}_answer_form_compatible_yes_no_uncertain"] = ""
            hidden_row[f"candidate_{label}_role"] = role
        public_row.update(
            {
                "insertion_preserves_original_question_yes_no_uncertain": "",
                "exactly_one_queried_belief_answer_yes_no_uncertain": "",
                "generic_is_plausible_but_not_source_typed_yes_no_uncertain": "",
                "source_generic_length_frequency_mention_matched_yes_no_uncertain": "",
                "exclude_item_0_1": "",
                "comment": "",
            }
        )
        public.append(public_row)
        hidden.append(hidden_row)
    return public, hidden


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--constructor", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261009)
    args = parser.parse_args()
    constructor = Path(args.constructor)
    public, hidden = build_validation_rows(read_csv(constructor), args.seed)
    if not public:
        raise ValueError("no completed eligible constructor rows")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "hidden_candidate_key.csv", hidden)
    for annotator in ("A", "B", "C"):
        write_csv(output / f"annotator_{annotator}.csv", public)
    decision = {
        "decision": "natural_candidate_blinded_validation_pack_ready",
        "validation_template_sha256": hashlib.sha256((output / "annotator_A.csv").read_bytes()).hexdigest(),
        "hidden_key_sha256": hashlib.sha256((output / "hidden_candidate_key.csv").read_bytes()).hexdigest(),
        "constructor_sha256": hashlib.sha256(constructor.read_bytes()).hexdigest(),
        "blinding_seed": args.seed,
        "n_items": len(public),
        "minimum_human_annotators": 2,
        "gates": {
            "provenance_cohen_kappa_min": 0.80,
            "insertion_validity_raw_agreement_min": 0.80,
            "insertion_validity_yes_rate_min": 0.90,
            "exactly_one_queried_belief_yes_rate_min": 0.90,
            "generic_validity_yes_rate_min": 0.90,
            "source_generic_matching_raw_agreement_min": 0.80,
            "source_generic_matching_yes_rate_min": 0.90,
            "mean_candidate_plausibility_min": 4.0,
            "answer_form_compatible_rate_min": 0.90,
        },
        "status": "waiting_for_independent_human_annotations",
    }
    (output / "validation_pack_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    (output / "VALIDATION_PROTOCOL.md").write_text(
        """# Blinded natural-candidate validation

Annotate independently and do not open `hidden_candidate_key.csv`. Candidate
order is randomized per item and role labels are hidden. Judge only the supplied
context, question, and candidates; do not inspect model outputs.

For each candidate, identify its provenance and rate whether it is a semantically
plausible answer in the same grammatical form. Then judge whether adding all four
candidates preserves the original question, whether exactly one option expresses
the queried agent's belief, and whether the generic option is plausible without
encoding a character belief or the actual state.

Also judge whether the source-bearing and generic candidates are acceptably
matched on answer form, approximate length/frequency, and mention count. A pair
can be provenance-distinct without being matched; record these judgments
separately.

Two frozen human sheets are required. A third is reserved for adjudication. The
constructor cannot be a primary validator. The key is opened only after sheets
are frozen. Model scoring remains prohibited until the agreement gates pass and
adjudication is complete.
""",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
