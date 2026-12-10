#!/usr/bin/env python3
"""Create authoring and blinded validation packs for the natural 2x2 rewrite study."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


CELLS = (
    "belief_first_explicit",
    "belief_first_pronoun",
    "event_first_explicit",
    "event_first_pronoun",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty rewrite pack")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_authoring_rows(adjudicated: list[dict[str, str]], seed: int, target_clusters: int = 120) -> list[dict[str, Any]]:
    required = {"item_id", "dataset", "cluster_id", "context", "question", "queried_belief", "reality", "other_source", "generic_plausible"}
    if not adjudicated or required - set(adjudicated[0]):
        raise ValueError(f"adjudicated candidate key missing fields: {sorted(required - set(adjudicated[0]) if adjudicated else required)}")
    by_cluster: dict[str, dict[str, str]] = {}
    for row in adjudicated:
        key = f"{row['dataset']}::{row['cluster_id']}"
        by_cluster.setdefault(key, row)
    keys = sorted(by_cluster)
    random.Random(seed).shuffle(keys)
    selected = keys[:target_clusters]
    output = []
    for key in selected:
        row = by_cluster[key]
        candidates = {role: row[role] for role in ("queried_belief", "reality", "other_source", "generic_plausible")}
        output.append({
            "item_id": row["item_id"],
            "dataset": row["dataset"],
            "cluster_id": row["cluster_id"],
            "base_context": row["context"],
            "question": row["question"],
            "candidates_json": json.dumps(candidates, sort_keys=True),
            "belief_first_explicit_context": "",
            "belief_first_pronoun_context": "",
            "event_first_explicit_context": "",
            "event_first_pronoun_context": "",
            "world_state_inventory": "",
            "proposition_inventory": "",
            "queried_agent_unchanged_yes_no": "",
            "candidate_strings_unchanged_yes_no": "",
            "author_comment": "",
        })
    return output


def completed_authoring(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in rows:
        if not all(row[f"{cell}_context"].strip() for cell in CELLS):
            continue
        if row["queried_agent_unchanged_yes_no"].strip().lower() != "yes":
            continue
        if row["candidate_strings_unchanged_yes_no"].strip().lower() != "yes":
            continue
        if not row["world_state_inventory"].strip() or not row["proposition_inventory"].strip():
            continue
        output.append(row)
    return output


def build_blind_validation(rows: list[dict[str, str]], seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    public, hidden = [], []
    for row in completed_authoring(rows):
        cells = list(CELLS)
        random.Random(f"{seed}|{row['item_id']}").shuffle(cells)
        labels = ("A", "B", "C", "D")
        pub: dict[str, Any] = {
            "item_id": row["item_id"], "dataset": row["dataset"], "cluster_id": row["cluster_id"],
            "question": row["question"], "candidates_json": row["candidates_json"],
        }
        key: dict[str, Any] = {"item_id": row["item_id"], "base_context": row["base_context"]}
        for label, cell in zip(labels, cells, strict=True):
            pub[f"version_{label}_context"] = row[f"{cell}_context"]
            pub[f"version_{label}_same_world_state_yes_no_uncertain"] = ""
            pub[f"version_{label}_same_queried_belief_yes_no_uncertain"] = ""
            pub[f"version_{label}_same_candidate_licensing_yes_no_uncertain"] = ""
            pub[f"version_{label}_semantic_validity_1to5"] = ""
            key[f"version_{label}_cell"] = cell
        pub["exclude_item_0_1"] = ""
        pub["comment"] = ""
        public.append(pub)
        hidden.append(key)
    return public, hidden


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjudicated-candidates")
    parser.add_argument("--completed-authoring")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--adjudication-decision")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--target-clusters", type=int, default=120)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.adjudicated_candidates:
        source = Path(args.adjudicated_candidates)
        if not args.adjudication_decision:
            raise ValueError("--adjudication-decision is required with --adjudicated-candidates")
        adjudication_path = Path(args.adjudication_decision)
        adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
        if (
            adjudication.get("decision") != "natural_candidate_adjudication_pass"
            or adjudication.get("model_scoring_authorized") is not True
            or adjudication.get("adjudicated_candidates_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()
        ):
            raise PermissionError("third-human candidate adjudication has not passed")
        rows = build_authoring_rows(read_csv(source), args.seed, args.target_clusters)
        write_csv(output / "rewrite_authoring.csv", rows)
        decision = {
            "decision": "natural_rewrite_authoring_pack_ready",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "adjudication_decision_sha256": hashlib.sha256(adjudication_path.read_bytes()).hexdigest(),
            "n_independent_clusters": len(rows),
            "status": "waiting_for_human_rewrite_author",
        }
    elif args.completed_authoring:
        source = Path(args.completed_authoring)
        public, hidden = build_blind_validation(read_csv(source), args.seed)
        if len(public) < args.target_clusters:
            raise ValueError(f"only {len(public)} completed clusters; need {args.target_clusters}")
        write_csv(output / "hidden_rewrite_key.csv", hidden)
        for annotator in ("A", "B", "C"):
            write_csv(output / f"rewrite_validator_{annotator}.csv", public)
        decision = {
            "decision": "natural_rewrite_blind_validation_pack_ready",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "n_independent_clusters": len(public),
            "minimum_human_validators": 2,
            "semantic_validity_raw_agreement_min": 0.80,
            "semantic_validity_yes_rate_min": 0.90,
            "status": "waiting_for_independent_human_validation",
        }
    else:
        raise ValueError("provide either --adjudicated-candidates or --completed-authoring")
    (output / "rewrite_pack_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
