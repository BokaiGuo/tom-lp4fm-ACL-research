#!/usr/bin/env python3
"""Build and finalize third-human adjudication for natural candidate sets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
    from .audit_natural_candidate_annotations import complete_gate, match_stimuli
else:
    from audit_natural_candidate_annotations import complete_gate, match_stimuli


LABELS = ("A", "B", "C", "D")
ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
ADJUDICATION_GATES = frozenset({
    "at_least_150_fantom_conversations",
    "at_least_150_opentom_stories",
    "all_retained_items_have_one_to_one_roles",
})
PROVENANCE_FIELD = "candidate_{}_provenance_queried_belief_reality_other_source_generic_invalid_uncertain"
FINAL_FIELD = "candidate_{}_final_role_queried_belief_reality_other_source_generic_plausible_exclude"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write empty adjudication artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_pack(first: list[dict[str, str]], second: list[dict[str, str]]) -> list[dict[str, Any]]:
    match_stimuli(first, second)
    output: list[dict[str, Any]] = []
    for left, right in zip(first, second, strict=True):
        row: dict[str, Any] = {
            "item_id": left["item_id"], "dataset": left["dataset"],
            "cluster_id": left["cluster_id"], "context": left["context"],
            "question": left["question"],
        }
        for label in LABELS:
            row[f"candidate_{label}"] = left[f"candidate_{label}"]
            row[f"validator_A_candidate_{label}_role"] = left[PROVENANCE_FIELD.format(label)]
            row[f"validator_B_candidate_{label}_role"] = right[PROVENANCE_FIELD.format(label)]
            row[FINAL_FIELD.format(label)] = ""
        row.update({
            "validator_A_insertion_validity": left["insertion_preserves_original_question_yes_no_uncertain"],
            "validator_B_insertion_validity": right["insertion_preserves_original_question_yes_no_uncertain"],
            "retain_item_yes_no": "",
            "final_insertion_preserves_question_yes_no": "",
            "final_exactly_one_queried_belief_yes_no": "",
            "final_generic_plausible_not_source_typed_yes_no": "",
            "final_source_generic_matched_yes_no": "",
            "adjudicator_comment": "",
        })
        output.append(row)
    return output


def finalize(rows: list[dict[str, str]], hidden: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    hidden_by_item = {row["item_id"]: row for row in hidden}
    if len(hidden_by_item) != len(hidden) or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate adjudication or hidden-key item")
    if set(hidden_by_item) != {row["item_id"] for row in rows}:
        raise ValueError("adjudication membership differs from hidden key")
    retained: list[dict[str, Any]] = []
    exclusions = 0
    for row in rows:
        retain = row["retain_item_yes_no"].strip().casefold()
        if retain not in {"yes", "no"}:
            raise ValueError(f"{row['item_id']}: retain decision is incomplete")
        if retain == "no":
            exclusions += 1
            continue
        validity_fields = (
            "final_insertion_preserves_question_yes_no",
            "final_exactly_one_queried_belief_yes_no",
            "final_generic_plausible_not_source_typed_yes_no",
            "final_source_generic_matched_yes_no",
        )
        if any(row[field].strip().casefold() != "yes" for field in validity_fields):
            raise ValueError(f"{row['item_id']}: retained item fails a final validity judgment")
        roles = {label: row[FINAL_FIELD.format(label)].strip().casefold() for label in LABELS}
        if set(roles.values()) != set(ROLES):
            raise ValueError(f"{row['item_id']}: final roles must be a one-to-one four-role mapping")
        key = hidden_by_item[row["item_id"]]
        output: dict[str, Any] = {
            "item_id": row["item_id"], "dataset": row["dataset"],
            "cluster_id": row["cluster_id"], "context": row["context"],
            "question": row["question"],
            "other_source_provenance": key.get("other_source_provenance", ""),
            "reality_evidence_quote": key.get("reality_evidence_quote", ""),
            "other_source_evidence_quote": key.get("other_source_evidence_quote", ""),
            "generic_candidate_rationale": key.get("generic_candidate_rationale", ""),
        }
        for role in ROLES:
            label = next(label for label, assigned in roles.items() if assigned == role)
            output[role] = row[f"candidate_{label}"].strip()
            output[f"{role}_aliases_json"] = "[]"
        retained.append(output)
    counts = {
        dataset: len({row["cluster_id"] for row in retained if row["dataset"] == dataset})
        for dataset in ("FANToM-v1", "OpenToM")
    }
    gates = {
        "at_least_150_fantom_conversations": counts["FANToM-v1"] >= 150,
        "at_least_150_opentom_stories": counts["OpenToM"] >= 150,
        "all_retained_items_have_one_to_one_roles": bool(retained),
    }
    return retained, {
        "decision": "natural_candidate_adjudication_pass" if all(gates.values()) else "natural_candidate_adjudication_fail_or_shortfall",
        "n_retained": len(retained), "n_excluded": exclusions,
        "n_retained_independent_clusters": counts,
        "gates": gates,
        "model_scoring_authorized": all(gates.values()),
        "adjudicator_is_third_human_required": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validator", action="append")
    parser.add_argument("--completed-adjudication")
    parser.add_argument("--hidden-key", required=True)
    parser.add_argument("--human-gate", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    gate_path = Path(args.human_gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not complete_gate(gate):
        raise PermissionError("two-validator human-validity gate has not passed")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hidden_path = Path(args.hidden_key)
    if not args.validator or len(args.validator) != 2:
        raise ValueError("The two audited validator sheets are required")
    validator_paths = [Path(path) for path in args.validator]
    if gate.get("validator_sha256") != [sha256(path) for path in validator_paths]:
        raise ValueError("Validator sheets differ from the human gate record")
    if gate.get("hidden_key_sha256") != sha256(hidden_path):
        raise ValueError("Hidden key differs from the human gate record")
    pack = build_pack(read_csv(validator_paths[0]), read_csv(validator_paths[1]))
    if args.completed_adjudication:
        completed_path = Path(args.completed_adjudication)
        completed = read_csv(completed_path)
        match_stimuli(completed, pack)
        for row, original in zip(completed, pack, strict=True):
            if any(row[field] != value for field, value in original.items()
                   if field.startswith("validator_")):
                raise ValueError("Adjudication changed a frozen validator judgment")
        candidates, decision = finalize(completed, read_csv(hidden_path))
        candidate_path = output / "adjudicated_candidates.csv"
        if candidates:
            write_csv(candidate_path, candidates)
        decision.update({
            "completed_adjudication_sha256": sha256(completed_path),
            "hidden_key_sha256": sha256(hidden_path),
            "human_gate_sha256": sha256(gate_path),
            "adjudicated_candidates_sha256": sha256(candidate_path) if candidates else None,
        })
        decision_path = output / "adjudication_decision.json"
    else:
        pack_path = output / "third_human_adjudication.csv"
        write_csv(pack_path, pack)
        decision = {
            "decision": "natural_candidate_third_human_adjudication_pack_ready",
            "n_items": len(pack),
            "validator_sha256": [sha256(path) for path in validator_paths],
            "hidden_key_sha256": sha256(hidden_path),
            "human_gate_sha256": sha256(gate_path),
            "status": "waiting_for_genuine_third_human_adjudicator",
            "model_scoring_authorized": False,
        }
        decision_path = output / "adjudication_pack_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
