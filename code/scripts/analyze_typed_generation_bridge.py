#!/usr/bin/env python3
"""Analyze output-level hidden capture after binary sequence correctness."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(value for value in values if math.isfinite(value))
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def annotate(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        belief = float(row["belief_logprob"])
        reality = float(row["reality_logprob"])
        other = float(row["other_agent_logprob"])
        obj = float(row["object_distractor_logprob"])
        mapped = row["generation_mapping_status"].startswith("mapped_")
        generated = row["generation_mapped_source_kind"] if mapped else "unmapped"
        binary = belief > reality
        high_margin_binary = belief - reality >= math.log(1.5)
        score_map = {
            "queried_belief": belief,
            "reality": reality,
            "other_agent": other,
            "object_distractor": obj,
        }
        maximum = max(score_map.values())
        winners = [kind for kind, value in score_map.items() if value == maximum]
        sequence_winner = winners[0] if len(winners) == 1 else "tie"
        full_set_correct = belief > max(reality, other, obj)
        output.append(
            {
                "stimulus_id": row["stimulus_id"],
                "crossed_item_id": row["crossed_item_id"],
                "mapped": mapped,
                "generated_source": generated,
                "binary_correct": binary,
                "mapped_binary_correct": bool(mapped and binary),
                "high_margin_binary_correct": high_margin_binary,
                "mapped_high_margin_binary_correct": bool(
                    mapped and high_margin_binary
                ),
                "generated_wrong_given_binary": bool(
                    mapped and binary and generated != "queried_belief"
                ),
                "generated_wrong_given_high_margin": bool(
                    mapped and high_margin_binary and generated != "queried_belief"
                ),
                "hidden_failure": bool(
                    binary and sequence_winner != "queried_belief"
                ),
                "mapped_hidden_failure": bool(
                    mapped and binary and sequence_winner != "queried_belief"
                ),
                "binary_without_hidden_failure": bool(
                    binary and full_set_correct
                ),
                "mapped_binary_without_hidden_failure": bool(
                    mapped and binary and full_set_correct
                ),
                "generation_error": bool(
                    mapped and generated != "queried_belief"
                ),
                "generation_error_with_hidden_failure": bool(
                    mapped
                    and binary
                    and sequence_winner != "queried_belief"
                    and generated != "queried_belief"
                ),
                "generation_error_without_hidden_failure": bool(
                    mapped
                    and binary
                    and sequence_winner == "queried_belief"
                    and generated != "queried_belief"
                ),
                "sequence_winner": sequence_winner,
                "sequence_generation_agree": bool(mapped and generated == sequence_winner),
                "sequence_generation_disagree": bool(
                    mapped and generated != sequence_winner
                ),
                "full_set_correct": full_set_correct,
                "generation_correct": bool(
                    mapped and generated == "queried_belief"
                ),
            }
        )
    return output


def ratio(rows: list[dict[str, Any]], numerator: str, denominator: str) -> float:
    den = sum(bool(row[denominator]) for row in rows)
    return (
        sum(bool(row[numerator]) for row in rows) / den if den else math.nan
    )


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    mapped_n = sum(row["mapped"] for row in rows)
    binary_n = sum(row["binary_correct"] for row in rows)
    high_margin_n = sum(row["high_margin_binary_correct"] for row in rows)
    wrong = sum(row["generated_wrong_given_binary"] for row in rows)
    hidden_error = ratio(
        rows, "generation_error_with_hidden_failure", "mapped_hidden_failure"
    )
    no_hidden_error = ratio(
        rows,
        "generation_error_without_hidden_failure",
        "mapped_binary_without_hidden_failure",
    )
    return {
        "mapping_rate": mapped_n / n,
        "binary_sequence_accuracy": binary_n / n,
        "full_set_sequence_accuracy": sum(
            row["full_set_correct"] for row in rows
        ) / n,
        "generation_accuracy": sum(row["generation_correct"] for row in rows) / n,
        "hidden_failure_joint": sum(row["hidden_failure"] for row in rows) / n,
        "hidden_failure_given_binary": ratio(
            rows, "hidden_failure", "binary_correct"
        ),
        "generated_wrong_joint": wrong / n,
        "generated_wrong_given_binary": ratio(
            rows, "generated_wrong_given_binary", "mapped_binary_correct"
        ),
        "generated_wrong_given_high_margin_binary": ratio(
            rows,
            "generated_wrong_given_high_margin",
            "mapped_high_margin_binary_correct",
        ),
        "sequence_generation_agreement_given_mapped": ratio(
            rows, "sequence_generation_agree", "mapped"
        ),
        "sequence_generation_disagreement_given_mapped": ratio(
            rows, "sequence_generation_disagree", "mapped"
        ),
        "generation_error_given_hidden_failure": hidden_error,
        "generation_error_given_no_hidden_failure": no_hidden_error,
        "audit_generation_risk_difference": hidden_error - no_hidden_error,
    }


def intervals(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, dict[str, float]]:
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_world[row["crossed_item_id"]].append(row)
    worlds = sorted(by_world)
    observed = metrics(rows)
    boot = {key: [] for key in observed}
    rng = random.Random(seed)
    for _ in range(resamples):
        sample = []
        for world in rng.choices(worlds, k=len(worlds)):
            sample.extend(by_world[world])
        values = metrics(sample)
        for key, value in values.items():
            if math.isfinite(value):
                boot[key].append(value)
    return {
        key: {
            "estimate": value,
            "ci_low": percentile(boot[key], 0.025),
            "ci_high": percentile(boot[key], 0.975),
            "n_bootstrap_valid": len(boot[key]),
            "n_worlds": len(worlds),
        }
        for key, value in observed.items()
    }


def analyze_model(
    model: str, path: Path, seed: int, resamples: int
) -> dict[str, Any]:
    source = read_csv(path)
    if len(source) != 720 or len({row["stimulus_id"] for row in source}) != 720:
        raise ValueError(f"{model}: expected 720 unique rows")
    records = annotate(source)
    estimates = intervals(records, seed, resamples)
    mapped_wrong = Counter(
        row["generated_source"]
        for row in records
        if row["generated_wrong_given_binary"]
    )
    gate = (
        estimates["mapping_rate"]["estimate"] >= 0.95
        and estimates["generated_wrong_given_binary"]["ci_low"] > 0.05
        and estimates["generated_wrong_given_high_margin_binary"]["ci_low"] > 0.05
    )
    counts = {
        "pairwise_correct": sum(row["binary_correct"] for row in records),
        "hidden_failure": sum(row["hidden_failure"] for row in records),
        "pairwise_correct_without_hidden_failure": sum(
            row["binary_without_hidden_failure"] for row in records
        ),
        "generation_error_given_pairwise_correct": sum(
            row["generated_wrong_given_binary"] for row in records
        ),
        "generation_error_with_hidden_failure": sum(
            row["generation_error_with_hidden_failure"] for row in records
        ),
        "generation_error_without_hidden_failure": sum(
            row["generation_error_without_hidden_failure"] for row in records
        ),
        "mapped": sum(row["mapped"] for row in records),
    }
    return {
        "model": model,
        "path": str(path),
        "n_rows": len(source),
        "n_worlds": len({row["crossed_item_id"] for row in source}),
        "metrics": estimates,
        "generated_wrong_source_counts_given_binary": dict(mapped_wrong),
        "conditional_counts": counts,
        "output_bridge_gate_pass": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-generations", required=True)
    parser.add_argument(
        "--primary-model-label",
        default="Qwen2.5-7B-Instruct",
        help="Reader-facing label for the required primary generations input.",
    )
    parser.add_argument("--llama-generations")
    parser.add_argument("--mistral-generations")
    parser.add_argument("--phi-generations")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    specs = [(args.primary_model_label, Path(args.qwen_generations))]
    if args.llama_generations:
        specs.append(("Llama-3.2-3B-Instruct", Path(args.llama_generations)))
    if args.mistral_generations:
        specs.append(("Mistral-7B-Instruct-v0.3", Path(args.mistral_generations)))
    if args.phi_generations:
        specs.append(("Phi-3.5-mini-instruct", Path(args.phi_generations)))
    models = [
        analyze_model(model, path, args.seed + index * 1000, args.bootstrap_resamples)
        for index, (model, path) in enumerate(specs)
    ]
    complete_cross_model = len(models) >= 2
    all_profile_gate_pass = complete_cross_model and all(
        model["output_bridge_gate_pass"] for model in models
    )
    three_architecture_complete = len(models) == 3
    three_architecture_gate_pass = three_architecture_complete and all_profile_gate_pass
    four_architecture_complete = len(models) == 4
    four_architecture_gate_pass = four_architecture_complete and all_profile_gate_pass
    report = {
        "decision": (
            "typed_output_hidden_capture_replicated_four_architectures"
            if four_architecture_gate_pass
            else "typed_output_hidden_capture_replicated_three_architectures"
            if three_architecture_gate_pass
            else "typed_output_hidden_capture_replicated_all_supplied_profiles"
            if all_profile_gate_pass
            else "typed_output_hidden_capture_partial_or_model_conditional"
        ),
        "complete_cross_model": complete_cross_model,
        "three_architecture_complete": three_architecture_complete,
        "four_architecture_complete": four_architecture_complete,
        "independent_sampling_unit": "crossed_item_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "models": models,
        "cross_model_gate_pass": all_profile_gate_pass,
        "three_architecture_gate_pass": three_architecture_gate_pass,
        "four_architecture_gate_pass": four_architecture_gate_pass,
        "audit_generation_risk_difference_status": (
            "program_level_estimand_applied_descriptively_to_controlled_bridge; "
            "not_part_of_the_frozen_controlled_bridge_gate"
        ),
        "allowed_now": (
            "Report output-level hidden capture only for named profiles whose gate passes."
        ),
        "forbidden_now": (
            "Do not claim naturalistic dialogue robustness, internal source routing, or "
            "unrestricted model-family generality."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
