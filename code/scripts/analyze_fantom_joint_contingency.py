#!/usr/bin/env python3
"""Report joint and conditional FANToM correctness without hiding selection."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    from scripts.analyze_fantom_semantic_demand_control import FAMILIES, semantic_records
except ModuleNotFoundError:
    from analyze_fantom_semantic_demand_control import FAMILIES, semantic_records


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(value for value in values if math.isfinite(value))
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def long_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in records:
        for family in FAMILIES:
            stem = family.removesuffix("_claim")
            output.append(
                {
                    "set_id": row["set_id"],
                    "conv_id": row["conv_id"],
                    "first_order_accessibility": row["first_order_accessibility"],
                    "claim_truth": row["claim_truth"],
                    "family": stem,
                    "belief_correct": bool(row["belief_correct"]),
                    "target_correct": bool(row[f"{stem}_correct"]),
                    "source_annotation_anomaly": bool(row["source_annotation_anomaly"]),
                }
            )
    return output


def safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else math.nan


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    counts = Counter(
        (int(row["belief_correct"]), int(row["target_correct"])) for row in rows
    )
    total = len(rows)
    belief_correct = counts[(1, 0)] + counts[(1, 1)]
    belief_wrong = counts[(0, 0)] + counts[(0, 1)]
    target_wrong = counts[(0, 0)] + counts[(1, 0)]
    return {
        "belief_accuracy": safe_ratio(belief_correct, total),
        "target_error_unconditional": safe_ratio(target_wrong, total),
        "joint_belief_correct_target_wrong": safe_ratio(counts[(1, 0)], total),
        "target_error_given_belief_correct": safe_ratio(counts[(1, 0)], belief_correct),
        "target_error_given_belief_wrong": safe_ratio(counts[(0, 0)], belief_wrong),
    }


def cluster_intervals(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, dict[str, float]]:
    by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_conv[str(row["conv_id"])].append(row)
    conv_ids = sorted(by_conv)
    observed = metrics(rows)
    boot: dict[str, list[float]] = {key: [] for key in observed}
    rng = random.Random(seed)
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
        for conv_id in rng.choices(conv_ids, k=len(conv_ids)):
            sample.extend(by_conv[conv_id])
        sampled = metrics(sample)
        for key, value in sampled.items():
            if math.isfinite(value):
                boot[key].append(value)
    return {
        key: {
            "estimate": value,
            "ci_low": percentile(boot[key], 0.025),
            "ci_high": percentile(boot[key], 0.975),
            "n_bootstrap_valid": len(boot[key]),
            "n_conversations": len(conv_ids),
        }
        for key, value in observed.items()
    }


def summarize_group(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counts = Counter(
        (int(row["belief_correct"]), int(row["target_correct"])) for row in rows
    )
    table = [
        {
            "belief_correct": belief,
            "target_correct": target,
            "n": counts[(belief, target)],
            "rate": counts[(belief, target)] / len(rows),
        }
        for belief in (0, 1)
        for target in (0, 1)
    ]
    return (
        {
            "n_probe_pairs": len(rows),
            "n_sets": len({row["set_id"] for row in rows}),
            "n_conversations": len({row["conv_id"] for row in rows}),
            "metrics": cluster_intervals(rows, seed, resamples),
        },
        table,
    )


def analyze(
    belief_rows: list[dict[str, str]],
    semantic_rows: list[dict[str, str]],
    seed: int,
    resamples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = long_records(semantic_records(belief_rows, semantic_rows))
    report: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []
    group_index = 0
    for pool in ("inaccessible", "accessible"):
        report[pool] = {}
        for family in ("fact", "access", "answerability"):
            report[pool][family] = {}
            for truth in ("all", "true", "false"):
                subset = [
                    row
                    for row in records
                    if row["first_order_accessibility"] == pool
                    and row["family"] == family
                    and (truth == "all" or row["claim_truth"] == truth)
                ]
                summary, cells = summarize_group(
                    subset, seed + group_index * 100, resamples
                )
                group_index += 1
                report[pool][family][truth] = summary
                table_rows.extend(
                    {
                        "pool": pool,
                        "family": family,
                        "claim_truth": truth,
                        **cell,
                    }
                    for cell in cells
                )
    return report, table_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--belief-scores", required=True)
    parser.add_argument("--semantic-scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contingency-csv", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    belief_path = Path(args.belief_scores)
    semantic_path = Path(args.semantic_scores)
    belief_rows = read_csv(belief_path)
    semantic_rows = read_csv(semantic_path)
    pools, contingency = analyze(
        belief_rows, semantic_rows, args.seed, args.bootstrap_resamples
    )
    report = {
        "decision": "fantom_joint_contingency_complete",
        "evidence_tier": args.evidence_tier,
        "independent_sampling_unit": "conv_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "n_belief_score_rows": len(belief_rows),
        "n_semantic_score_rows": len(semantic_rows),
        "pools": pools,
        "interpretation": (
            "Conditional mismatch must be read alongside unconditional target error and "
            "joint belief-correct/target-wrong incidence."
        ),
        "forbidden_now": (
            "Do not interpret conditioning on belief correctness as identification of a "
            "serial reasoning stage or causal mechanism."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(Path(args.contingency_csv), contingency)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
