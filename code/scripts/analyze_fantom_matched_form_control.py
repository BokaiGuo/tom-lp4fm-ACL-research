#!/usr/bin/env python3
"""Analyze matched-form FANToM claim-verification scores."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def paired_probes(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["set_id"], row["task_family"], row["claim_truth"])].append(row)
    probes: list[dict[str, Any]] = []
    for (set_id, family, truth), group in groups.items():
        rotations = {row["rotation_id"] for row in group}
        if len(group) != 2 or rotations != {"correct_is_A", "correct_is_B"}:
            raise ValueError(f"unpaired rotations for {(set_id, family, truth)}")
        margins = [float(row["semantic_margin"]) for row in group]
        rotation_correct = [bool(int(row["rotation_correct"])) for row in group]
        probes.append(
            {
                "set_id": set_id,
                "part_id": group[0]["part_id"],
                "conv_id": int(group[0]["conv_id"]),
                "first_order_accessibility": group[0]["first_order_accessibility"],
                "context_type": group[0]["context_type"],
                "task_family": family,
                "claim_truth": truth,
                "semantic_margin": sum(margins) / 2,
                "correct": sum(margins) / 2 > 0,
                "high_confidence_correct": sum(margins) / 2 > math.log(1.5),
                "both_rotations_correct": all(rotation_correct),
            }
        )
    return probes


def matched_records(probes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for probe in probes:
        groups[(probe["set_id"], probe["claim_truth"])].append(probe)
    records: list[dict[str, Any]] = []
    for (set_id, truth), group in groups.items():
        belief = [row for row in group if row["task_family"] == "belief_claim"]
        access = [row for row in group if row["task_family"] == "accessibility_claim"]
        if len(belief) != 1 or len(access) != 1:
            raise ValueError(f"{(set_id, truth)}: expected one probe per family")
        records.append(
            {
                "set_id": set_id,
                "part_id": group[0]["part_id"],
                "conv_id": group[0]["conv_id"],
                "first_order_accessibility": group[0]["first_order_accessibility"],
                "context_type": group[0]["context_type"],
                "claim_truth": truth,
                "belief_margin": belief[0]["semantic_margin"],
                "access_margin": access[0]["semantic_margin"],
                "belief_correct": belief[0]["correct"],
                "access_correct": access[0]["correct"],
                "belief_high_confidence_correct": belief[0]["high_confidence_correct"],
                "belief_both_rotations_correct": belief[0]["both_rotations_correct"],
                "access_both_rotations_correct": access[0]["both_rotations_correct"],
            }
        )
    return records


def ratio(
    rows: list[dict[str, Any]],
    numerator: Callable[[dict[str, Any]], bool],
    denominator: Callable[[dict[str, Any]], bool] = lambda _: True,
) -> float:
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
    values: list[float] = []
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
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


def summarize_probes(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, Any]:
    belief_accuracy = lambda sample: ratio(sample, lambda row: row["belief_correct"])
    access_accuracy = lambda sample: ratio(sample, lambda row: row["access_correct"])
    conditional_error = lambda sample: ratio(
        sample,
        lambda row: not row["access_correct"],
        lambda row: row["belief_correct"],
    )
    high_margin_error = lambda sample: ratio(
        sample,
        lambda row: not row["access_correct"],
        lambda row: row["belief_high_confidence_correct"],
    )
    strict_error = lambda sample: ratio(
        sample,
        lambda row: not row["access_both_rotations_correct"],
        lambda row: row["belief_both_rotations_correct"],
    )
    report = {
        "n_probe_pairs": len(rows),
        "n_belief_correct": sum(row["belief_correct"] for row in rows),
        "n_access_error_given_belief_correct": sum(
            row["belief_correct"] and not row["access_correct"] for row in rows
        ),
        "belief_accuracy": cluster_interval(rows, belief_accuracy, seed, resamples),
        "access_accuracy": cluster_interval(rows, access_accuracy, seed + 1, resamples),
        "access_error_given_belief_correct": cluster_interval(
            rows, conditional_error, seed + 2, resamples
        ),
        "access_error_given_high_margin_belief_correct": cluster_interval(
            rows, high_margin_error, seed + 3, resamples
        ),
        "strict_access_error_given_belief_both_rotations_correct": cluster_interval(
            rows, strict_error, seed + 4, resamples
        ),
    }
    report["by_claim_truth"] = {
        truth: summarize_probes_without_strata(
            [row for row in rows if row["claim_truth"] == truth],
            seed + 20 + index * 10,
            resamples,
        )
        for index, truth in enumerate(("true", "false"))
    }
    return report


def summarize_probes_without_strata(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, Any]:
    conditional_error = lambda sample: ratio(
        sample,
        lambda row: not row["access_correct"],
        lambda row: row["belief_correct"],
    )
    return {
        "n_probe_pairs": len(rows),
        "n_belief_correct": sum(row["belief_correct"] for row in rows),
        "n_access_error_given_belief_correct": sum(
            row["belief_correct"] and not row["access_correct"] for row in rows
        ),
        "access_error_given_belief_correct": cluster_interval(
            rows, conditional_error, seed, resamples
        ),
    }


def summarize_sets(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["set_id"]].append(row)
    sets: list[dict[str, Any]] = []
    for set_id, group in groups.items():
        if len(group) != 2 or {row["claim_truth"] for row in group} != {"true", "false"}:
            raise ValueError(f"{set_id}: expected true and false matched records")
        sets.append(
            {
                "set_id": set_id,
                "conv_id": group[0]["conv_id"],
                "belief_pair_correct": all(row["belief_correct"] for row in group),
                "access_pair_correct": all(row["access_correct"] for row in group),
            }
        )
    conditional_error = lambda sample: ratio(
        sample,
        lambda row: not row["access_pair_correct"],
        lambda row: row["belief_pair_correct"],
    )
    return {
        "n_sets": len(sets),
        "n_belief_pair_correct": sum(row["belief_pair_correct"] for row in sets),
        "n_access_pair_error_given_belief_pair_correct": sum(
            row["belief_pair_correct"] and not row["access_pair_correct"]
            for row in sets
        ),
        "access_pair_error_given_belief_pair_correct": cluster_interval(
            sets, conditional_error, seed, resamples
        ),
    }


def pool_contrasts(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, Any]:
    def difference(
        sample: list[dict[str, Any]], *, strict: bool = False, truth: str | None = None
    ) -> float:
        values: dict[str, float] = {}
        for state in ("inaccessible", "accessible"):
            state_rows = [
                row
                for row in sample
                if row["first_order_accessibility"] == state
                and (truth is None or row["claim_truth"] == truth)
            ]
            if strict:
                values[state] = ratio(
                    state_rows,
                    lambda row: not row["access_both_rotations_correct"],
                    lambda row: row["belief_both_rotations_correct"],
                )
            else:
                values[state] = ratio(
                    state_rows,
                    lambda row: not row["access_correct"],
                    lambda row: row["belief_correct"],
                )
        return values["inaccessible"] - values["accessible"]

    return {
        "access_error_given_belief_correct": cluster_interval(
            rows, difference, seed, resamples
        ),
        "strict_access_error_given_belief_both_rotations_correct": cluster_interval(
            rows, lambda sample: difference(sample, strict=True), seed + 1, resamples
        ),
        "by_claim_truth": {
            truth: cluster_interval(
                rows,
                lambda sample, truth=truth: difference(sample, truth=truth),
                seed + 10 + index,
                resamples,
            )
            for index, truth in enumerate(("true", "false"))
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-probe", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261006)
    parser.add_argument(
        "--evidence-tier", choices=("smoke", "partial", "final"), required=True
    )
    args = parser.parse_args()

    score_rows = read_csv(Path(args.scores))
    probes = paired_probes(score_rows)
    records = matched_records(probes)
    by_pool = {
        state: [row for row in records if row["first_order_accessibility"] == state]
        for state in ("inaccessible", "accessible")
    }
    report = {
        "decision": "fantom_matched_form_analysis_complete",
        "evidence_tier": args.evidence_tier,
        "context_type": records[0]["context_type"],
        "n_score_rows": len(score_rows),
        "n_paired_probes": len(probes),
        "n_matched_probe_pairs": len(records),
        "n_sets": len({row["set_id"] for row in records}),
        "independent_sampling_unit": "conv_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "pools": {
            state: {
                "probe_level": summarize_probes(
                    rows, args.seed + index * 100, args.bootstrap_resamples
                ),
                "set_level": summarize_sets(
                    rows, args.seed + index * 100 + 50, args.bootstrap_resamples
                ),
            }
            for index, (state, rows) in enumerate(by_pool.items())
        },
        "inaccessible_minus_accessible_contrasts": pool_contrasts(
            records, args.seed + 500, args.bootstrap_resamples
        ),
        "allowed_now": "Interpret only at the declared evidence tier.",
        "forbidden_now": (
            "Do not claim a new phenomenon, internal mechanism, or unrestricted "
            "model-family generality."
        ),
    }
    output = Path(args.output)
    per_probe = Path(args.per_probe)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(per_probe, records)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
