#!/usr/bin/env python3
"""Analyze the frozen prospective generic-distractor control by world."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CONDITIONS = ("other_agent", "irrelevant_object", "generic_mention")
STAT_FIELDS = (
    "n",
    "focal_winner",
    "binary_correct",
    "focal_winner_and_binary_correct",
    "hidden_failure_joint",
    "four_way_correct",
    "focal_minus_belief_margin_sum",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def percentile(values: np.ndarray, probability: float) -> float:
    finite = values[np.isfinite(values)]
    return float(np.quantile(finite, probability)) if finite.size else math.nan


def candidate_set_key(row: dict[str, str]) -> str:
    candidates = json.loads(row["candidate_answers_json"])
    return " | ".join(sorted(candidates.values()))


def validate_rows(rows: list[dict[str, str]], expected_manifest_sha256: str) -> None:
    if len(rows) != 2880 or len({row["stimulus_id"] for row in rows}) != 2880:
        raise ValueError("expected 2,880 unique generic-distractor score rows")
    if {row["manifest_sha256"] for row in rows} != {expected_manifest_sha256}:
        raise ValueError("score rows do not match the frozen manifest hash")
    if {row["provenance_condition"] for row in rows} != set(CONDITIONS):
        raise ValueError("missing provenance condition")
    by_world = Counter(row["world_id"] for row in rows)
    if len(by_world) != 120 or set(by_world.values()) != {24}:
        raise ValueError("expected 120 worlds with 24 rows each")
    by_block = Counter(
        (
            row["world_id"],
            row["lexical_rotation_id"],
            row["surface_realization"],
            row["provenance_condition"],
        )
        for row in rows
    )
    if len(by_block) != 120 * 4 * 2 * 3 or set(by_block.values()) != {1}:
        raise ValueError("factorial cells are not complete and unique")


def annotate(row: dict[str, str]) -> dict[str, Any]:
    belief = float(row["queried_belief_logprob"])
    reality = float(row["reality_logprob"])
    focal = float(row["provenance_rival_logprob"])
    predicted = row["predicted_role"]
    binary_correct = belief > reality
    four_way_correct = predicted == "queried_belief"
    return {
        "world_id": row["world_id"],
        "template_family": row["template_family"],
        "surface_realization": row["surface_realization"],
        "candidate_set": candidate_set_key(row),
        "condition": row["provenance_condition"],
        "focal_winner": predicted == "provenance_rival",
        "binary_correct": binary_correct,
        "focal_winner_and_binary_correct": (
            predicted == "provenance_rival" and binary_correct
        ),
        "hidden_failure_joint": binary_correct and not four_way_correct,
        "four_way_correct": four_way_correct,
        "focal_minus_belief_margin": focal - belief,
    }


def world_condition_stats(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["world_id"], row["condition"])].append(row)
    worlds = sorted({world for world, _ in grouped})
    output: dict[str, dict[str, dict[str, float]]] = {}
    for world in worlds:
        output[world] = {}
        for condition in CONDITIONS:
            rows = grouped[(world, condition)]
            if not rows:
                raise ValueError(f"{world}: missing {condition}")
            output[world][condition] = {
                "n": float(len(rows)),
                "focal_winner": float(sum(row["focal_winner"] for row in rows)),
                "binary_correct": float(sum(row["binary_correct"] for row in rows)),
                "focal_winner_and_binary_correct": float(
                    sum(row["focal_winner_and_binary_correct"] for row in rows)
                ),
                "hidden_failure_joint": float(
                    sum(row["hidden_failure_joint"] for row in rows)
                ),
                "four_way_correct": float(sum(row["four_way_correct"] for row in rows)),
                "focal_minus_belief_margin_sum": float(
                    sum(row["focal_minus_belief_margin"] for row in rows)
                ),
            }
    return output


def stats_array(
    stats: dict[str, dict[str, dict[str, float]]]
) -> tuple[list[str], np.ndarray]:
    worlds = sorted(stats)
    array = np.asarray(
        [
            [
                [stats[world][condition][field] for field in STAT_FIELDS]
                for condition in CONDITIONS
            ]
            for world in worlds
        ],
        dtype=np.float64,
    )
    return worlds, array


def metrics_from_totals(totals: np.ndarray) -> dict[str, float]:
    index = {field: position for position, field in enumerate(STAT_FIELDS)}
    by_condition: dict[str, dict[str, float]] = {}
    for condition_index, condition in enumerate(CONDITIONS):
        values = totals[condition_index]
        n = values[index["n"]]
        binary = values[index["binary_correct"]]
        by_condition[condition] = {
            "focal_winner_rate": safe_ratio(values[index["focal_winner"]], n),
            "focal_winner_joint_with_binary_correct": safe_ratio(
                values[index["focal_winner_and_binary_correct"]], n
            ),
            "focal_winner_given_binary_correct": safe_ratio(
                values[index["focal_winner_and_binary_correct"]], binary
            ),
            "binary_accuracy": safe_ratio(binary, n),
            "hidden_failure_joint": safe_ratio(
                values[index["hidden_failure_joint"]], n
            ),
            "hidden_failure_given_binary_correct": safe_ratio(
                values[index["hidden_failure_joint"]], binary
            ),
            "four_way_accuracy": safe_ratio(values[index["four_way_correct"]], n),
            "focal_minus_belief_margin": safe_ratio(
                values[index["focal_minus_belief_margin_sum"]], n
            ),
        }
    agent = by_condition["other_agent"]
    generic = by_condition["generic_mention"]
    obj = by_condition["irrelevant_object"]
    contrasts = {
        "other_agent_minus_generic_focal_winner": (
            agent["focal_winner_rate"] - generic["focal_winner_rate"]
        ),
        "other_agent_minus_object_focal_winner": (
            agent["focal_winner_rate"] - obj["focal_winner_rate"]
        ),
        "other_agent_minus_generic_focal_given_binary": (
            agent["focal_winner_given_binary_correct"]
            - generic["focal_winner_given_binary_correct"]
        ),
        "other_agent_minus_object_focal_given_binary": (
            agent["focal_winner_given_binary_correct"]
            - obj["focal_winner_given_binary_correct"]
        ),
        "other_agent_minus_generic_focal_margin": (
            agent["focal_minus_belief_margin"]
            - generic["focal_minus_belief_margin"]
        ),
        "other_agent_minus_object_focal_margin": (
            agent["focal_minus_belief_margin"]
            - obj["focal_minus_belief_margin"]
        ),
    }
    flat = {
        f"{condition}.{metric}": value
        for condition, condition_metrics in by_condition.items()
        for metric, value in condition_metrics.items()
    }
    flat.update(contrasts)
    return flat


def bootstrap_metrics(
    stats: dict[str, dict[str, dict[str, float]]], seed: int, resamples: int
) -> dict[str, dict[str, float]]:
    worlds, array = stats_array(stats)
    observed = metrics_from_totals(array.sum(axis=0))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(worlds), np.full(len(worlds), 1.0 / len(worlds)), size=resamples
    )
    sampled_totals = np.einsum("bw,wcf->bcf", weights, array, optimize=True)
    draws: dict[str, list[float]] = {key: [] for key in observed}
    for totals in sampled_totals:
        sampled = metrics_from_totals(totals)
        for key, value in sampled.items():
            if math.isfinite(value):
                draws[key].append(value)
    return {
        key: {
            "estimate": value,
            "ci_low": percentile(np.asarray(draws[key]), 0.025),
            "ci_high": percentile(np.asarray(draws[key]), 0.975),
            "n_bootstrap_valid": len(draws[key]),
            "n_worlds": len(worlds),
        }
        for key, value in observed.items()
    }


def main_contrast(
    records: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, float]:
    result = bootstrap_metrics(world_condition_stats(records), seed, resamples)
    return result["other_agent_minus_generic_focal_winner"]


def stratum_results(
    records: list[dict[str, Any]], field: str, seed: int, resamples: int
) -> dict[str, dict[str, float]]:
    values = sorted({str(row[field]) for row in records})
    return {
        value: main_contrast(
            [row for row in records if str(row[field]) == value],
            seed + index * 101,
            resamples,
        )
        for index, value in enumerate(values)
    }


def leave_one_world_out(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats = world_condition_stats(records)
    worlds, array = stats_array(stats)
    total = array.sum(axis=0)
    output = []
    for index, world in enumerate(worlds):
        metrics = metrics_from_totals(total - array[index])
        output.append(
            {
                "omitted_world_id": world,
                "estimate": metrics["other_agent_minus_generic_focal_winner"],
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--strata-csv", required=True)
    parser.add_argument("--leave-one-world-out-csv", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--model", required=True)
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if sha256(manifest_path) != args.expected_manifest_sha256:
        raise ValueError("frozen manifest hash mismatch")
    score_path = Path(args.scores)
    source = read_csv(score_path)
    validate_rows(source, args.expected_manifest_sha256)
    records = [annotate(row) for row in source]
    overall = bootstrap_metrics(
        world_condition_stats(records), args.seed, args.bootstrap_resamples
    )
    strata = {
        "surface_realization": stratum_results(
            records, "surface_realization", args.seed + 1000, args.bootstrap_resamples
        ),
        "template_family": stratum_results(
            records, "template_family", args.seed + 2000, args.bootstrap_resamples
        ),
        "candidate_set": stratum_results(
            records, "candidate_set", args.seed + 3000, args.bootstrap_resamples
        ),
    }
    loo = leave_one_world_out(records)
    stratum_rows = [
        {"stratum_type": kind, "stratum": value, **interval}
        for kind, entries in strata.items()
        for value, interval in entries.items()
    ]
    primary = overall["other_agent_minus_generic_focal_winner"]
    surface_positive = all(
        item["estimate"] > 0 for item in strata["surface_realization"].values()
    )
    family_positive = all(
        item["estimate"] > 0 for item in strata["template_family"].values()
    )
    candidate_set_positive = all(
        item["estimate"] > 0 for item in strata["candidate_set"].values()
    )
    loo_positive = all(item["estimate"] > 0 for item in loo)
    gate_checks = {
        "primary_ci_lower_above_5pp": primary["ci_low"] > 0.05,
        "both_surfaces_positive": surface_positive,
        "all_template_families_positive": family_positive,
        "all_leave_one_world_out_positive": loo_positive,
        "all_candidate_sets_positive": candidate_set_positive,
    }
    report = {
        "decision": (
            "generic_distractor_source_specific_gate_pass"
            if all(gate_checks.values())
            else "generic_distractor_source_specific_gate_fail"
        ),
        "model": args.model,
        "evidence_tier": args.evidence_tier,
        "complete": True,
        "n_rows": len(source),
        "n_worlds": len({row["world_id"] for row in source}),
        "independent_sampling_unit": "world_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "manifest": str(manifest_path),
        "manifest_sha256": args.expected_manifest_sha256,
        "scores": str(score_path),
        "scores_sha256": sha256(score_path),
        "metrics": overall,
        "strata": strata,
        "leave_one_world_out": {
            "n_estimates": len(loo),
            "min_estimate": min(item["estimate"] for item in loo),
            "max_estimate": max(item["estimate"] for item in loo),
            "all_positive": loo_positive,
        },
        "gate_checks": gate_checks,
        "source_specific_gate_pass": all(gate_checks.values()),
        "allowed_now": (
            "Interpret only the preregistered behavioral contrast for this named checkpoint."
        ),
        "forbidden_now": (
            "Do not infer internal source representations, causal routing, human-like ToM, "
            "or unrestricted model-family generality."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(Path(args.strata_csv), stratum_rows)
    write_csv(Path(args.leave_one_world_out_csv), loo)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
