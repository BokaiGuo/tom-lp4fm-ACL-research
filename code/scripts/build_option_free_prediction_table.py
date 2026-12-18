#!/usr/bin/env python3
"""Assemble the frozen cross-dataset predictor table from scored audit artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
REWRITE_CELLS = {
    (order, form)
    for order in ("belief_first", "event_first")
    for form in ("explicit_name", "controlled_pronoun")
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def score_features(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    full = [row for row in rows if row["interface"] == "full_audit"]
    pairwise = {(row["dataset"], row["item_id"]): row for row in rows if row["interface"] == "pairwise"}
    full_keys = {(row["dataset"], row["item_id"]) for row in full}
    if (len(full_keys) != len(full) or len(pairwise) != sum(
        row["interface"] == "pairwise" for row in rows
    ) or full_keys != pairwise.keys()):
        raise ValueError("Expected one paired full and pairwise score per item")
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
        if (set(full_scores) != set(ROLES) or set(pair_scores) != set(ROLES[:2])
            or not all(math.isfinite(value) for value in (*full_scores.values(), *pair_scores.values()))
            or pair["cluster_id"] != row["cluster_id"]):
            raise ValueError(f"Invalid paired score for {key}")
        output[key] = {
            "cluster_id": row["cluster_id"],
            "pairwise_correct": int(pair_correct),
            "hidden_failure": int(pair_correct and full_scores["queried_belief"] <= omitted[runner]),
            "audit_vulnerability": omitted[runner] - full_scores["queried_belief"],
            "pairwise_margin": pair_scores["queried_belief"] - pair_scores["reality"],
            "runner_up_provenance": runner,
            "answer_token_length": int(token_details[runner]["token_count_with_terminator"]),
        }
    return output


def rewrite_sensitivity(rows: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(dict)
    for row in rows:
        scores = json.loads(row["primary_sequence_logprobs_json"])
        vulnerability = max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"]
        key = (row["dataset"], row["item_id"])
        cell = (row["description_order"], row["reference_form"])
        if cell in grouped[key] or not math.isfinite(vulnerability):
            raise ValueError(f"Duplicate or invalid rewrite score for {key}/{cell}")
        grouped[key][cell] = vulnerability
    if any(values.keys() != REWRITE_CELLS for values in grouped.values()):
        raise ValueError("rewrite score table must have the four frozen cells per item")
    return {key: max(values.values()) - min(values.values()) for key, values in grouped.items()}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-score", action="append", required=True, help="MODEL_ID=PATH")
    parser.add_argument("--rewrite-score", action="append", required=True, help="MODEL_ID=PATH")
    parser.add_argument("--mapped-generations", required=True)
    parser.add_argument("--candidate-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    model_scores, inputs = {}, {}
    for spec in args.model_score:
        model, raw_path = spec.split("=", 1)
        if model in model_scores:
            raise ValueError(f"Duplicate score input for {model}")
        path = Path(raw_path)
        model_scores[model] = score_features(read_csv(path))
        inputs[f"model_score::{model}"] = {"path": str(path), "sha256": sha256(path)}
    rewrites: dict[str, dict[tuple[str, str], float]] = {}
    for spec in args.rewrite_score:
        model, raw_path = spec.split("=", 1)
        if model in rewrites:
            raise ValueError(f"Duplicate rewrite input for {model}")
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
    candidate_rows = read_csv(candidate_path)
    candidates = {(row["dataset"], row["item_id"]): row for row in candidate_rows}
    expected = {(model, *item) for model in model_scores for item in candidates}
    if (not expected or len(candidates) != len(candidate_rows)
        or len(generations) != len(generation_rows) or generations.keys() != expected
        or rewrites.keys() != model_scores.keys()):
        raise ValueError("Candidate, model and greedy-generation keys do not match")
    output = []
    for model, features_by_item in model_scores.items():
        if features_by_item.keys() != candidates.keys() or rewrites[model].keys() != candidates.keys():
            raise ValueError(f"Score or rewrite rows do not cover all adjudicated candidates for {model}")
        for (dataset, item_id), features in sorted(features_by_item.items()):
            generation = generations[(model, dataset, item_id)]
            candidate = candidates[(dataset, item_id)]
            if features["cluster_id"] != candidate["cluster_id"] or (
                "cluster_id" in generation and generation["cluster_id"] != candidate["cluster_id"]
            ):
                raise ValueError(f"Cluster ID mismatch for {model}/{dataset}/{item_id}")
            runner_text = candidate[features["runner_up_provenance"]]
            context = candidate["context"].casefold()
            output.append({
                "item_id": item_id,
                "dataset": dataset,
                "model_id": model,
                "cluster_id": features["cluster_id"],
                **features,
                "rewrite_sensitivity": rewrites[model][(dataset, item_id)],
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
