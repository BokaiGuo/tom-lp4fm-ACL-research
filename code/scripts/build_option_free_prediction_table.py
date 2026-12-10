#!/usr/bin/env python3
"""Assemble the frozen cross-dataset predictor table from scored audit artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def score_features(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    full = [row for row in rows if row["interface"] == "full_audit"]
    pairwise = {(row["dataset"], row["item_id"]): row for row in rows if row["interface"] == "pairwise"}
    output = {}
    for row in full:
        key = (row["dataset"], row["item_id"])
        pair = pairwise[key]
        full_scores = json.loads(row["primary_sequence_logprobs_json"])
        pair_scores = json.loads(pair["primary_sequence_logprobs_json"])
        token_details = json.loads(row["raw_candidate_token_details_json"])
        omitted = {role: full_scores[role] for role in ROLES if role != "queried_belief"}
        runner = max(omitted, key=omitted.get)
        pair_correct = pair_scores["queried_belief"] > pair_scores["reality"]
        winner = max(full_scores, key=full_scores.get)
        output[key] = {
            "cluster_id": row["cluster_id"],
            "pairwise_correct": int(pair_correct),
            "hidden_failure": int(pair_correct and winner != "queried_belief"),
            "audit_vulnerability": omitted[runner] - full_scores["queried_belief"],
            "pairwise_margin": pair_scores["queried_belief"] - pair_scores["reality"],
            "runner_up_provenance": runner,
            "answer_token_length": int(token_details[runner]["token_count_with_terminator"]),
        }
    return output


def rewrite_sensitivity(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        scores = json.loads(row["primary_sequence_logprobs_json"])
        vulnerability = max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"]
        grouped[(row["dataset"], row["item_id"])].append(vulnerability)
    if any(len(values) != 4 for values in grouped.values()):
        raise ValueError("rewrite score table must have four cells per item")
    return {key: max(values) - min(values) for key, values in grouped.items()}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-score", action="append", required=True, help="MODEL_ID=PATH")
    parser.add_argument("--rewrite-score", action="append", default=[], help="MODEL_ID=PATH")
    parser.add_argument("--mapped-generations", required=True)
    parser.add_argument("--candidate-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    model_scores, inputs = {}, {}
    for spec in args.model_score:
        model, raw_path = spec.split("=", 1)
        path = Path(raw_path)
        model_scores[model] = score_features(read_csv(path))
        inputs[f"model_score::{model}"] = {"path": str(path), "sha256": sha256(path)}
    rewrites: dict[str, dict[tuple[str, str], float]] = {}
    for spec in args.rewrite_score:
        model, raw_path = spec.split("=", 1)
        path = Path(raw_path)
        rewrites[model] = rewrite_sensitivity(read_csv(path))
        inputs[f"rewrite_score::{model}"] = {"path": str(path), "sha256": sha256(path)}
    generation_path = Path(args.mapped_generations)
    generation_rows = read_csv(generation_path)
    if generation_rows and "decoding_id" in generation_rows[0]:
        generation_rows = [row for row in generation_rows if row["decoding_id"] == "greedy"]
    generations = {
        (row["model_id"], row["dataset"], row["item_id"]): row
        for row in generation_rows
    }
    candidate_path = Path(args.candidate_key)
    candidates = {(row["dataset"], row["item_id"]): row for row in read_csv(candidate_path)}
    output = []
    for model, features_by_item in model_scores.items():
        for (dataset, item_id), features in sorted(features_by_item.items()):
            generation = generations[(model, dataset, item_id)]
            candidate = candidates[(dataset, item_id)]
            runner_text = candidate[features["runner_up_provenance"]]
            context = candidate["context"].casefold()
            output.append({
                "item_id": item_id,
                "dataset": dataset,
                "model_id": model,
                "cluster_id": features["cluster_id"],
                **features,
                "rewrite_sensitivity": rewrites.get(model, {}).get((dataset, item_id), 0.0),
                "candidate_frequency": context.count(runner_text.casefold()),
                "generation_mapped": int(
                    generation.get("generation_mapped", "")
                    or generation["generation_role"] not in {"unresolved", "unresolvable"}
                ),
                "generation_role": generation["generation_role"],
            })
    output_path = Path(args.output)
    write_csv(output_path, output)
    decision = {
        "decision": "cross_dataset_option_free_prediction_table_frozen",
        "n_rows": len(output),
        "n_models": len(model_scores),
        "n_datasets": len({row["dataset"] for row in output}),
        "input_hashes": inputs,
        "mapped_generations_sha256": sha256(generation_path),
        "candidate_key_sha256": sha256(candidate_path),
        "output_sha256": sha256(output_path),
        "rewrite_sensitivity_definition": "max_minus_min_full_set_vulnerability_across_four_human_validated_rewrites",
        "candidate_frequency_definition": "casefolded_exact_runner_candidate_occurrences_in_context",
        "answer_length_definition": "runner_candidate_model_tokens_including_newline_terminator",
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
