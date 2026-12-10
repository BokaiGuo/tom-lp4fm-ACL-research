#!/usr/bin/env python3
"""Analyze paired A/B FANToM belief and source-accessibility scores."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


ANOMALOUS_SETS = {"175-1-1", "255-2-0"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_tasks(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["set_id"], row["task_family"], row["person"])].append(row)
    paired = []
    for (set_id, family, person), group in groups.items():
        rotations = {row["rotation_id"] for row in group}
        if len(group) != 2 or rotations != {"correct_is_A", "correct_is_B"}:
            raise ValueError(f"unpaired rotations for {(set_id, family, person)}")
        margins = [float(row["semantic_margin"]) for row in group]
        semantic_margin = sum(margins) / 2
        rotation_correct = [bool(int(row["rotation_correct"])) for row in group]
        paired.append(
            {
                "set_id": set_id,
                "part_id": group[0]["part_id"],
                "conv_id": int(group[0]["conv_id"]),
                "first_order_accessibility": group[0]["first_order_accessibility"],
                "context_type": group[0]["context_type"],
                "task_family": family,
                "person": person,
                "correct_semantic_value": group[0]["correct_semantic_value"],
                "semantic_margin": semantic_margin,
                "correct": semantic_margin > 0,
                "high_confidence_correct": semantic_margin > math.log(1.5),
                "rotation_agreement": len(set(rotation_correct)) == 1,
                "both_rotations_correct": all(rotation_correct),
            }
        )
    return paired


def set_records(
    tasks: list[dict[str, Any]], manifest_by_set: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        groups[task["set_id"]].append(task)
    records = []
    for set_id, group in groups.items():
        belief = [row for row in group if row["task_family"] == "belief"]
        access = [row for row in group if row["task_family"] == "accessibility"]
        if len(belief) != 1 or not access:
            raise ValueError(f"{set_id}: expected one belief and at least one accessibility task")
        target_character = ""
        target_access: list[dict[str, Any]] = []
        if manifest_by_set is not None:
            target_character = manifest_by_set[set_id]["joining_speaker"]
            target_access = [row for row in access if row["person"] == target_character]
            if len(target_access) != 1:
                raise ValueError(
                    f"{set_id}: joining speaker {target_character!r} has "
                    f"{len(target_access)} scored accessibility rows"
                )
        leakage = sum(
            (not row["correct"]) and row["correct_semantic_value"].lower() == "no"
            for row in access
        )
        erasure = sum(
            (not row["correct"]) and row["correct_semantic_value"].lower() == "yes"
            for row in access
        )
        records.append(
            {
                "set_id": set_id,
                "part_id": group[0]["part_id"],
                "conv_id": group[0]["conv_id"],
                "first_order_accessibility": group[0]["first_order_accessibility"],
                "context_type": group[0]["context_type"],
                "belief_margin": belief[0]["semantic_margin"],
                "belief_correct": belief[0]["correct"],
                "belief_high_confidence_correct": belief[0]["high_confidence_correct"],
                "belief_both_rotations_correct": belief[0]["both_rotations_correct"],
                "scored_graph_correct": all(row["correct"] for row in access),
                "scored_graph_both_rotations_correct": all(
                    row["both_rotations_correct"] for row in access
                ),
                "target_character": target_character,
                "target_character_accessibility_correct": (
                    target_access[0]["correct"] if target_access else None
                ),
                "target_character_accessibility_both_rotations_correct": (
                    target_access[0]["both_rotations_correct"] if target_access else None
                ),
                "n_accessibility_questions_scored": len(access),
                "n_accessibility_errors": sum(not row["correct"] for row in access),
                "n_false_attribution_errors": leakage,
                "n_missed_access_errors": erasure,
                "source_annotation_anomaly": set_id in ANOMALOUS_SETS,
            }
        )
    return records


def ratio(rows: list[dict[str, Any]], numerator: Callable[[dict[str, Any]], bool], denominator: Callable[[dict[str, Any]], bool] = lambda _: True) -> float:
    eligible = [row for row in rows if denominator(row)]
    if not eligible:
        return math.nan
    return sum(numerator(row) for row in eligible) / len(eligible)


def cluster_interval(
    rows: list[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float],
    seed: int,
    resamples: int,
) -> dict[str, float]:
    by_conv: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_conv[row["conv_id"]].append(row)
    conv_ids = sorted(by_conv)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = []
        for conv_id in rng.choices(conv_ids, k=len(conv_ids)):
            sample.extend(by_conv[conv_id])
        value = statistic(sample)
        if math.isfinite(value):
            values.append(value)
    return {
        "estimate": statistic(rows),
        "ci_low": percentile(values, 0.025),
        "ci_high": percentile(values, 0.975),
        "n_conversations": len(conv_ids),
        "n_bootstrap_valid": len(values),
    }


def summarize_pool(rows: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    belief_accuracy = lambda sample: ratio(sample, lambda row: row["belief_correct"])
    graph_accuracy = lambda sample: ratio(sample, lambda row: row["scored_graph_correct"])
    conditional_error = lambda sample: ratio(
        sample,
        lambda row: not row["scored_graph_correct"],
        lambda row: row["belief_correct"],
    )
    high_margin_error = lambda sample: ratio(
        sample,
        lambda row: not row["scored_graph_correct"],
        lambda row: row["belief_high_confidence_correct"],
    )
    strict_rotation_error = lambda sample: ratio(
        sample,
        lambda row: not row["scored_graph_both_rotations_correct"],
        lambda row: row["belief_both_rotations_correct"],
    )
    target_error = lambda sample: ratio(
        sample,
        lambda row: not row["target_character_accessibility_correct"],
        lambda row: row["belief_correct"],
    )
    high_margin_target_error = lambda sample: ratio(
        sample,
        lambda row: not row["target_character_accessibility_correct"],
        lambda row: row["belief_high_confidence_correct"],
    )
    strict_target_error = lambda sample: ratio(
        sample,
        lambda row: not row["target_character_accessibility_both_rotations_correct"],
        lambda row: row["belief_both_rotations_correct"],
    )
    belief_correct_rows = [row for row in rows if row["belief_correct"]]
    high_margin_rows = [row for row in rows if row["belief_high_confidence_correct"]]
    return {
        "n_sets": len(rows),
        "n_belief_correct_sets": sum(row["belief_correct"] for row in rows),
        "n_belief_correct_graph_error_sets": sum(
            not row["scored_graph_correct"] for row in belief_correct_rows
        ),
        "n_high_margin_belief_correct_sets": sum(
            row["belief_high_confidence_correct"] for row in rows
        ),
        "n_high_margin_belief_correct_graph_error_sets": sum(
            not row["scored_graph_correct"] for row in high_margin_rows
        ),
        "n_belief_both_rotations_correct_sets": sum(
            row["belief_both_rotations_correct"] for row in rows
        ),
        "n_belief_both_rotations_correct_graph_strict_error_sets": sum(
            (not row["scored_graph_both_rotations_correct"])
            for row in rows
            if row["belief_both_rotations_correct"]
        ),
        "belief_accuracy": cluster_interval(rows, belief_accuracy, seed, resamples),
        "scored_graph_accuracy": cluster_interval(rows, graph_accuracy, seed + 1, resamples),
        "conditional_graph_error_given_belief_correct": cluster_interval(
            rows, conditional_error, seed + 2, resamples
        ),
        "conditional_graph_error_given_1p5_odds_belief_margin": cluster_interval(
            rows, high_margin_error, seed + 3, resamples
        ),
        "strict_rotation_graph_error_given_belief_both_rotations_correct": (
            cluster_interval(rows, strict_rotation_error, seed + 4, resamples)
        ),
        "target_character_error_given_belief_correct": cluster_interval(
            rows, target_error, seed + 5, resamples
        ),
        "target_character_error_given_1p5_odds_belief_margin": cluster_interval(
            rows, high_margin_target_error, seed + 6, resamples
        ),
        "strict_target_character_error_given_belief_both_rotations_correct": (
            cluster_interval(rows, strict_target_error, seed + 7, resamples)
        ),
        "n_belief_correct_target_character_error_sets": sum(
            (not row["target_character_accessibility_correct"])
            for row in belief_correct_rows
        ),
        "n_high_margin_belief_correct_target_character_error_sets": sum(
            (not row["target_character_accessibility_correct"])
            for row in high_margin_rows
        ),
        "n_accessibility_questions_scored": sum(
            row["n_accessibility_questions_scored"] for row in rows
        ),
        "n_accessibility_errors": sum(row["n_accessibility_errors"] for row in rows),
        "n_false_attribution_errors": sum(
            row["n_false_attribution_errors"] for row in rows
        ),
        "n_missed_access_errors": sum(row["n_missed_access_errors"] for row in rows),
        "belief_correct_subset_error_decomposition": {
            "n_accessibility_questions_scored": sum(
                row["n_accessibility_questions_scored"] for row in belief_correct_rows
            ),
            "n_accessibility_errors": sum(
                row["n_accessibility_errors"] for row in belief_correct_rows
            ),
            "n_false_attribution_errors": sum(
                row["n_false_attribution_errors"] for row in belief_correct_rows
            ),
            "n_missed_access_errors": sum(
                row["n_missed_access_errors"] for row in belief_correct_rows
            ),
        },
    }


def write_set_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-set", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261006)
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    score_rows = read_csv(Path(args.scores))
    tasks = paired_tasks(score_rows)
    manifest_by_set = None
    if args.manifest:
        with Path(args.manifest).open(encoding="utf-8") as handle:
            manifest_rows = [json.loads(line) for line in handle if line.strip()]
        manifest_by_set = {row["set_id"]: row for row in manifest_rows}
    sets = set_records(tasks, manifest_by_set)
    by_pool = {
        state: [row for row in sets if row["first_order_accessibility"] == state]
        for state in ("inaccessible", "accessible")
    }
    clean_by_pool = {
        state: [row for row in rows if not row["source_annotation_anomaly"]]
        for state, rows in by_pool.items()
    }

    def pool_difference(
        sample: list[dict[str, Any]],
        *,
        denominator_key: str,
        graph_key: str,
    ) -> float:
        values = {}
        for state in ("inaccessible", "accessible"):
            state_rows = [row for row in sample if row["first_order_accessibility"] == state]
            values[state] = ratio(
                state_rows,
                lambda row: not row[graph_key],
                lambda row: row[denominator_key],
            )
        return values["inaccessible"] - values["accessible"]

    mean_margin_difference = lambda sample: pool_difference(
        sample,
        denominator_key="belief_correct",
        graph_key="scored_graph_correct",
    )
    high_margin_difference = lambda sample: pool_difference(
        sample,
        denominator_key="belief_high_confidence_correct",
        graph_key="scored_graph_correct",
    )
    strict_rotation_difference = lambda sample: pool_difference(
        sample,
        denominator_key="belief_both_rotations_correct",
        graph_key="scored_graph_both_rotations_correct",
    )
    target_character_difference = lambda sample: pool_difference(
        sample,
        denominator_key="belief_correct",
        graph_key="target_character_accessibility_correct",
    )
    strict_target_character_difference = lambda sample: pool_difference(
        sample,
        denominator_key="belief_both_rotations_correct",
        graph_key="target_character_accessibility_both_rotations_correct",
    )
    report = {
        "decision": "fantom_source_consistency_analysis_complete",
        "evidence_tier": args.evidence_tier,
        "context_type": sets[0]["context_type"],
        "n_score_rows": len(score_rows),
        "n_paired_tasks": len(tasks),
        "n_sets": len(sets),
        "rotation_disagreement_rate": 1
        - sum(task["rotation_agreement"] for task in tasks) / len(tasks),
        "pools": {
            state: summarize_pool(rows, args.seed + index * 20, args.bootstrap_resamples)
            for index, (state, rows) in enumerate(by_pool.items())
        },
        "clean_sensitivity_pools": {
            state: summarize_pool(
                rows, args.seed + 100 + index * 20, args.bootstrap_resamples
            )
            for index, (state, rows) in enumerate(clean_by_pool.items())
        },
        "inaccessible_minus_accessible_contrasts": {
            "conditional_graph_error_given_belief_correct": cluster_interval(
                sets, mean_margin_difference, args.seed + 300, args.bootstrap_resamples
            ),
            "conditional_graph_error_given_1p5_odds_belief_margin": cluster_interval(
                sets, high_margin_difference, args.seed + 301, args.bootstrap_resamples
            ),
            "strict_rotation_graph_error_given_belief_both_rotations_correct": (
                cluster_interval(
                    sets,
                    strict_rotation_difference,
                    args.seed + 302,
                    args.bootstrap_resamples,
                )
            ),
            "target_character_error_given_belief_correct": cluster_interval(
                sets,
                target_character_difference,
                args.seed + 303,
                args.bootstrap_resamples,
            ),
            "strict_target_character_error_given_belief_both_rotations_correct": (
                cluster_interval(
                    sets,
                    strict_target_character_difference,
                    args.seed + 304,
                    args.bootstrap_resamples,
                )
            ),
        },
        "independent_sampling_unit": "conv_id",
        "allowed_now": (
            "Interpret as a wiring smoke only."
            if args.evidence_tier == "smoke"
            else "Interpret only at the declared evidence tier and context coverage."
        ),
        "forbidden_now": (
            "Do not use smoke output as scientific evidence."
            if args.evidence_tier == "smoke"
            else "Do not infer internal causal source representations or model-family generality."
        ),
    }
    output = Path(args.output)
    per_set = Path(args.per_set)
    output.parent.mkdir(parents=True, exist_ok=True)
    per_set.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_set_csv(per_set, sets)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
