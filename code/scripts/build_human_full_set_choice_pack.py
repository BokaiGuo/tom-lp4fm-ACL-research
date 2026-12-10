#!/usr/bin/env python3
"""Build counterbalanced human full-set choice sheets after semantic validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
LABELS = ("A", "B", "C", "D")
DATASETS = ("FANToM-v1", "OpenToM")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gate_passed(path: Path) -> bool:
    record = json.loads(path.read_text(encoding="utf-8"))
    return (
        record.get("decision") == "natural_candidate_human_validity_gate_pass"
        and all(record.get("gates", {}).values())
    )


def sample_items(rows: list[dict[str, str]], target_per_dataset: int, seed: int) -> list[dict[str, str]]:
    required = {"item_id", "dataset", "cluster_id", "context", "question", *ROLES}
    if not rows or required - set(rows[0]):
        raise ValueError(f"adjudicated key missing fields: {sorted(required - set(rows[0]) if rows else required)}")
    selected: list[dict[str, str]] = []
    for dataset in DATASETS:
        by_cluster: dict[str, dict[str, str]] = {}
        for row in rows:
            if row["dataset"] == dataset:
                by_cluster.setdefault(row["cluster_id"], row)
        clusters = sorted(by_cluster)
        random.Random(f"{seed}|{dataset}").shuffle(clusters)
        if len(clusters) < target_per_dataset:
            raise ValueError(
                f"{dataset}: only {len(clusters)} validated clusters; need {target_per_dataset}"
            )
        selected.extend(by_cluster[cluster] for cluster in clusters[:target_per_dataset])
    return selected


def build_sheets(
    rows: list[dict[str, str]], respondents: tuple[str, ...], seed: int
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    sheets = {respondent: [] for respondent in respondents}
    hidden: list[dict[str, Any]] = []
    for row in rows:
        candidates = {role: row[role].strip() for role in ROLES}
        if not all(candidates.values()) or len({value.casefold() for value in candidates.values()}) != 4:
            raise ValueError(f"{row['dataset']}/{row['item_id']}: candidates blank or non-distinct")
        for respondent_index, respondent in enumerate(respondents):
            roles = list(ROLES)
            random.Random(f"{seed}|{row['dataset']}|{row['item_id']}|{respondent}").shuffle(roles)
            public: dict[str, Any] = {
                "respondent_id": respondent,
                "item_id": row["item_id"],
                "dataset": row["dataset"],
                "cluster_id": row["cluster_id"],
                "context": row["context"],
                "question": row["question"],
            }
            key: dict[str, Any] = {
                "respondent_id": respondent,
                "item_id": row["item_id"],
                "dataset": row["dataset"],
                "cluster_id": row["cluster_id"],
                "respondent_index": respondent_index,
            }
            for label, role in zip(LABELS, roles, strict=True):
                public[f"candidate_{label}"] = candidates[role]
                key[f"candidate_{label}_role"] = role
            public.update({
                "selected_candidate_A_B_C_D_or_abstain": "",
                "question_well_formed_1to5": "",
                "comment": "",
            })
            sheets[respondent].append(public)
            hidden.append(key)
    return sheets, hidden


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudicated-candidates", required=True)
    parser.add_argument("--human-validity-gate", required=True)
    parser.add_argument("--adjudication-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-per-dataset", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    candidate_path = Path(args.adjudicated_candidates)
    gate_path = Path(args.human_validity_gate)
    if not gate_passed(gate_path):
        raise PermissionError("candidate semantic-validity gate has not passed")
    adjudication_path = Path(args.adjudication_decision)
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
    if (
        adjudication.get("decision") != "natural_candidate_adjudication_pass"
        or adjudication.get("model_scoring_authorized") is not True
        or adjudication.get("adjudicated_candidates_sha256") != sha256(candidate_path)
    ):
        raise PermissionError("third-human adjudication has not passed for this candidate key")
    selected = sample_items(read_csv(candidate_path), args.target_per_dataset, args.seed)
    respondents = ("A", "B", "C")
    sheets, hidden = build_sheets(selected, respondents, args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for respondent, rows in sheets.items():
        write_csv(output / f"human_choice_respondent_{respondent}.csv", rows)
    write_csv(output / "hidden_human_choice_key.csv", hidden)
    decision = {
        "decision": "human_full_set_choice_pack_ready",
        "n_items_per_dataset": {
            dataset: sum(row["dataset"] == dataset for row in selected)
            for dataset in DATASETS
        },
        "n_independent_respondents_per_item": len(respondents),
        "candidate_order": "independently_seeded_per_item_and_respondent",
        "independent_inference_unit": "conversation_or_story_cluster_id",
        "candidate_key": {"path": str(candidate_path), "sha256": sha256(candidate_path)},
        "human_validity_gate": {"path": str(gate_path), "sha256": sha256(gate_path)},
        "adjudication_decision": {"path": str(adjudication_path), "sha256": sha256(adjudication_path)},
        "hidden_key_sha256": sha256(output / "hidden_human_choice_key.csv"),
        "status": "waiting_for_genuine_independent_human_choices",
        "model_outputs_visible": False,
    }
    (output / "human_choice_pack_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
