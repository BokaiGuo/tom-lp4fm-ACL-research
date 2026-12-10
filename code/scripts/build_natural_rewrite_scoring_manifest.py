#!/usr/bin/env python3
"""Unlock the natural 2x2 rewrite scoring manifest only after human validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

try:
    from scripts.build_natural_rewrite_validation_pack import CELLS, completed_authoring
except ModuleNotFoundError:  # direct `python scripts/...` execution
    from build_natural_rewrite_validation_pack import CELLS, completed_authoring


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_rows(authoring: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in completed_authoring(authoring):
        candidates = json.loads(row["candidates_json"])
        if set(candidates) != {"queried_belief", "reality", "other_source", "generic_plausible"}:
            raise ValueError(f"{row['item_id']}: malformed frozen candidates")
        for cell in CELLS:
            order, reference = (
                ("belief_first", "explicit_name") if cell == "belief_first_explicit" else
                ("belief_first", "controlled_pronoun") if cell == "belief_first_pronoun" else
                ("event_first", "explicit_name") if cell == "event_first_explicit" else
                ("event_first", "controlled_pronoun")
            )
            prompt = row[f"{cell}_context"].rstrip() + "\nQuestion: " + row["question"].strip() + "\nGive only a short answer.\nAnswer:"
            output.append({
                "score_id": f"{row['dataset']}::{row['item_id']}::{cell}",
                "item_id": row["item_id"], "dataset": row["dataset"], "cluster_id": row["cluster_id"],
                "interface": cell, "description_order": order, "reference_form": reference,
                "candidate_roles_json": json.dumps(tuple(candidates)),
                "candidate_answers_json": json.dumps(candidates, sort_keys=True),
                "prompt": prompt,
                "calibration_prompt": "Give only a short answer.\nAnswer:",
                "evidence_tier": "human_validated_unscored",
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--completed-authoring", required=True)
    parser.add_argument("--rewrite-human-gate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--minimum-clusters", type=int, default=120)
    args = parser.parse_args()
    gate_path = Path(args.rewrite_human_gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("decision") != "natural_rewrite_human_validity_gate_pass" or not gate.get("model_scoring_authorized"):
        raise PermissionError("natural rewrite human-validity gate is not passed")
    source = Path(args.completed_authoring)
    rows = build_rows(read_csv(source))
    if len({row["cluster_id"] for row in rows}) < args.minimum_clusters:
        raise ValueError("fewer than the frozen minimum independent rewrite clusters")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "natural_rewrite_scoring_manifest_frozen",
        "n_rows": len(rows), "n_clusters": len({row["cluster_id"] for row in rows}),
        "rows_per_cluster": 4, "manifest_sha256": sha256(output),
        "authoring_sha256": sha256(source), "human_gate_sha256": sha256(gate_path),
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
