#!/usr/bin/env python3
"""Build the nested natural candidate-set scoring manifest after human gates pass."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

if __package__:
    from .audit_natural_candidate_annotations import complete_gate, gates_pass
    from .adjudicate_natural_candidate_annotations import ADJUDICATION_GATES
else:
    from audit_natural_candidate_annotations import complete_gate, gates_pass
    from adjudicate_natural_candidate_annotations import ADJUDICATION_GATES


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
INTERFACES = {
    "pairwise": ("queried_belief", "reality"),
    "provenance_augmented": ("queried_belief", "reality", "other_source"),
    "generic_augmented": ("queried_belief", "reality", "generic_plausible"),
    "full_audit": ROLES,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def human_gate_passed(path: Path) -> bool:
    decision = json.loads(path.read_text(encoding="utf-8"))
    return complete_gate(decision)


def adjudication_passed(path: Path, candidate_path: Path, human_gate_path: Path) -> bool:
    decision = json.loads(path.read_text(encoding="utf-8"))
    return (
        decision.get("decision") == "natural_candidate_adjudication_pass"
        and decision.get("model_scoring_authorized") is True
        and decision.get("adjudicated_candidates_sha256") == sha256(candidate_path)
        and decision.get("human_gate_sha256") == sha256(human_gate_path)
        and gates_pass(decision.get("gates"), ADJUDICATION_GATES)
    )


def build_rows(candidates: list[dict[str, str]]) -> list[dict[str, Any]]:
    required = {"item_id", "dataset", "cluster_id", "context", "question", *ROLES}
    if not candidates or required - set(candidates[0]):
        raise ValueError(f"adjudicated key missing fields: {sorted(required - set(candidates[0]) if candidates else required)}")
    output = []
    seen: set[tuple[str, str]] = set()
    for row in candidates:
        item_key = (row["dataset"], row["item_id"])
        if item_key in seen:
            raise ValueError(f"duplicate adjudicated item: {item_key}")
        seen.add(item_key)
        answers = {role: row[role].strip() for role in ROLES}
        if not all(answers.values()) or len({value.casefold() for value in answers.values()}) != 4:
            raise ValueError(f"{row['item_id']}: blank or non-distinct candidates")
        prompt = (
            row["context"].rstrip()
            + "\nQuestion: " + row["question"].strip()
            + "\nGive only a short answer.\nAnswer:"
        )
        for interface, roles in INTERFACES.items():
            output.append({
                "score_id": f"{row['dataset']}::{row['item_id']}::{interface}",
                "item_id": row["item_id"],
                "dataset": row["dataset"],
                "cluster_id": row["cluster_id"],
                "interface": interface,
                "candidate_roles_json": json.dumps(roles),
                "candidate_answers_json": json.dumps({role: answers[role] for role in roles}, sort_keys=True),
                "prompt": prompt,
                "calibration_prompt": "Give only a short answer.\nAnswer:",
                "primary_score": "summed_autoregressive_logprob_including_newline_terminator",
                "robustness_scores": "mean_token_logprob_and_contextual_calibration",
                "evidence_tier": "human_validated_unscored",
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudicated-candidates", required=True)
    parser.add_argument("--human-gate", required=True)
    parser.add_argument("--adjudication-decision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    candidate_path = Path(args.adjudicated_candidates)
    gate_path = Path(args.human_gate)
    if not human_gate_passed(gate_path):
        raise PermissionError("human candidate-validity gate has not passed; model scoring manifest is locked")
    adjudication_path = Path(args.adjudication_decision)
    if not adjudication_passed(adjudication_path, candidate_path, gate_path):
        raise PermissionError("third-human candidate adjudication has not passed")
    rows = build_rows(read_csv(candidate_path))
    for row in rows:
        row["candidate_key_sha256"] = sha256(candidate_path)
        row["human_gate_sha256"] = sha256(gate_path)
        row["adjudication_decision_sha256"] = sha256(adjudication_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    datasets = sorted({row["dataset"] for row in rows})
    decision = {
        "decision": "natural_candidate_scoring_manifest_frozen",
        "n_rows": len(rows),
        "n_items": len(rows) // len(INTERFACES),
        "datasets": datasets,
        "interfaces": INTERFACES,
        "candidate_key_sha256": sha256(candidate_path),
        "human_gate_sha256": sha256(gate_path),
        "adjudication_decision_sha256": sha256(adjudication_path),
        "manifest_sha256": sha256(output),
        "candidate_visibility": "not_shown_in_prompt_scored_as_continuations",
        "independent_unit": "conversation_or_story_cluster_id",
    }
    path = Path(args.decision)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
