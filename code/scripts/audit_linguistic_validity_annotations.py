#!/usr/bin/env python3
"""Aggregate completed blinded linguistic-validity annotation sheets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


BINARY_FIELDS = (
    "event_state_preserved_yes_no_uncertain",
    "answer_target_preserved_yes_no_uncertain",
    "source_identity_preserved_yes_no_uncertain",
)
RATING_FIELDS = (
    "grammaticality_A_1to5",
    "grammaticality_B_1to5",
    "pronoun_recoverability_A_1to5",
    "pronoun_recoverability_B_1to5",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def majority(values: list[str]) -> str:
    counts = Counter(value.strip() for value in values if value.strip())
    if not counts:
        return ""
    top = counts.most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "disagreement"


def pairwise_agreement(values: list[str]) -> float | None:
    values = [value.strip() for value in values if value.strip()]
    if len(values) < 2:
        return None
    pairs = [(values[i], values[j]) for i in range(len(values)) for j in range(i + 1, len(values))]
    return sum(left == right for left, right in pairs) / len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", nargs="+", required=True)
    parser.add_argument("--hidden-key", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    sheets = [read_csv(Path(name)) for name in args.annotations]
    completed = [
        sheet for sheet in sheets
        if sheet and all(row["event_state_preserved_yes_no_uncertain"].strip() for row in sheet)
    ]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if len(completed) < 2:
        decision = {
            "decision": "linguistic_validity_waiting_for_annotations",
            "n_submitted_sheets": len(sheets),
            "n_complete_annotators": len(completed),
            "required_complete_annotators": 2,
            "allowed_now": "Report the annotation pack as prepared, not validated.",
            "forbidden_now": "Do not claim linguistic manipulation validity before two independent sheets are frozen.",
        }
        (output / "linguistic_validity_decision.json").write_text(
            json.dumps(decision, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(decision, indent=2))
        return

    by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for sheet in completed:
        for row in sheet:
            by_pair[row["pair_id"]].append(row)
    keys = {row["pair_id"]: row for row in read_csv(Path(args.hidden_key))}
    adjudicated = []
    agreement_values = []
    for pair_id in sorted(by_pair):
        annotations = by_pair[pair_id]
        record: dict[str, object] = {"pair_id": pair_id, **keys[pair_id]}
        for field in BINARY_FIELDS:
            values = [row[field] for row in annotations]
            record[field] = majority(values)
            agreement = pairwise_agreement(values)
            if agreement is not None:
                agreement_values.append(agreement)
        for field in RATING_FIELDS:
            values = [float(row[field]) for row in annotations if row[field].strip()]
            record[field] = sum(values) / len(values)
        record["excluded"] = int(majority([row["exclude_pair_0_1"] for row in annotations]) == "1")
        adjudicated.append(record)

    retained = [row for row in adjudicated if not row["excluded"]]
    rate = lambda field: sum(row[field] == "yes" for row in retained) / len(retained)
    mean_grammar = sum(
        float(row[field]) for row in retained
        for field in ("grammaticality_A_1to5", "grammaticality_B_1to5")
    ) / (2 * len(retained))
    gates = {
        "nonexcluded_pair_rate": len(retained) / len(adjudicated) >= 0.9,
        "event_state_preservation": rate("event_state_preserved_yes_no_uncertain") >= 0.9,
        "answer_target_preservation": rate("answer_target_preserved_yes_no_uncertain") >= 0.95,
        "source_identity_preservation": rate("source_identity_preserved_yes_no_uncertain") >= 0.9,
        "mean_grammaticality": mean_grammar >= 4.0,
    }
    passed = all(gates.values())
    decision = {
        "decision": "linguistic_manipulation_validated" if passed else "linguistic_manipulation_requires_narrowing",
        "n_complete_annotators": len(completed),
        "n_pairs": len(adjudicated),
        "n_retained_pairs": len(retained),
        "raw_pairwise_categorical_agreement": sum(agreement_values) / len(agreement_values),
        "event_state_preservation_rate": rate("event_state_preserved_yes_no_uncertain"),
        "answer_target_preservation_rate": rate("answer_target_preserved_yes_no_uncertain"),
        "source_identity_preservation_rate": rate("source_identity_preserved_yes_no_uncertain"),
        "mean_grammaticality": mean_grammar,
        "gates": gates,
        "allowed_now": "Describe the tested constructions as a validated linguistic accessibility manipulation." if passed else "Restrict claims to retained contrasts and disclose failed validity dimensions.",
        "forbidden_now": "Do not infer human processing, universal semantics, or hidden-state source monitoring from stimulus judgments.",
    }
    with (output / "adjudicated_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(adjudicated[0]))
        writer.writeheader(); writer.writerows(adjudicated)
    (output / "linguistic_validity_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
