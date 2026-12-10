#!/usr/bin/env python3
"""Analyze FANToM semantic-demand controls conditional on frozen belief probes."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    from scripts.analyze_fantom_matched_form_control import paired_probes, percentile, ratio
except ModuleNotFoundError:
    from analyze_fantom_matched_form_control import paired_probes, percentile, ratio


FAMILIES = ("fact_claim", "access_claim", "answerability_claim")
ANOMALOUS_SETS = {"175-1-1", "255-2-0"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def semantic_records(
    belief_rows: list[dict[str, str]], semantic_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    beliefs = [p for p in paired_probes(belief_rows) if p["task_family"] == "belief_claim"]
    semantics = paired_probes(semantic_rows)
    belief_by_key = {(p["set_id"], p["claim_truth"]): p for p in beliefs}
    semantic_by_key = {(p["set_id"], p["claim_truth"], p["task_family"]): p for p in semantics}
    records: list[dict[str, Any]] = []
    for key, belief in sorted(belief_by_key.items()):
        set_id, truth = key
        row: dict[str, Any] = {
            "set_id": set_id,
            "part_id": belief["part_id"],
            "conv_id": belief["conv_id"],
            "first_order_accessibility": belief["first_order_accessibility"],
            "claim_truth": truth,
            "belief_correct": belief["correct"],
            "belief_high_confidence_correct": belief["high_confidence_correct"],
            "belief_both_rotations_correct": belief["both_rotations_correct"],
            "source_annotation_anomaly": set_id in ANOMALOUS_SETS,
        }
        for family in FAMILIES:
            probe = semantic_by_key.get((set_id, truth, family))
            if probe is None:
                raise ValueError(f"missing semantic probe {(set_id, truth, family)}")
            stem = family.removesuffix("_claim")
            row[f"{stem}_correct"] = probe["correct"]
            row[f"{stem}_both_rotations_correct"] = probe["both_rotations_correct"]
            row[f"{stem}_margin"] = probe["semantic_margin"]
        records.append(row)
    expected = len(belief_by_key) * len(FAMILIES)
    if len(semantic_by_key) != expected:
        raise ValueError(f"unexpected semantic probes: {len(semantic_by_key)} != {expected}")
    return records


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


def conditional_error(sample: list[dict[str, Any]], stem: str, truth: str | None = None) -> float:
    subset = [row for row in sample if truth is None or row["claim_truth"] == truth]
    return ratio(
        subset,
        lambda row: not row[f"{stem}_correct"],
        lambda row: row["belief_correct"],
    )


def strict_error(sample: list[dict[str, Any]], stem: str) -> float:
    return ratio(
        sample,
        lambda row: not row[f"{stem}_both_rotations_correct"],
        lambda row: row["belief_both_rotations_correct"],
    )


def summarize_pool(rows: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    families: dict[str, Any] = {}
    for index, stem in enumerate(("fact", "access", "answerability")):
        base = seed + 100 * index
        families[stem] = {
            "n_belief_correct": sum(row["belief_correct"] for row in rows),
            "n_error_given_belief_correct": sum(
                row["belief_correct"] and not row[f"{stem}_correct"] for row in rows
            ),
            "error_given_belief_correct": cluster_interval(
                rows, lambda sample, stem=stem: conditional_error(sample, stem), base, resamples
            ),
            "strict_error_given_belief_both_rotations_correct": cluster_interval(
                rows, lambda sample, stem=stem: strict_error(sample, stem), base + 1, resamples
            ),
            "by_claim_truth": {
                truth: cluster_interval(
                    rows,
                    lambda sample, stem=stem, truth=truth: conditional_error(sample, stem, truth),
                    base + 10 + truth_index,
                    resamples,
                )
                for truth_index, truth in enumerate(("true", "false"))
            },
        }

    def contrast(
        sample: list[dict[str, Any]],
        left: str,
        right: str,
        truth: str | None = None,
    ) -> float:
        return conditional_error(sample, left, truth) - conditional_error(
            sample, right, truth
        )

    contrasts = {
        "access_minus_fact": cluster_interval(
            rows, lambda sample: contrast(sample, "access", "fact"), seed + 400, resamples
        ),
        "answerability_minus_fact": cluster_interval(
            rows,
            lambda sample: contrast(sample, "answerability", "fact"),
            seed + 401,
            resamples,
        ),
        "access_minus_answerability": cluster_interval(
            rows,
            lambda sample: contrast(sample, "access", "answerability"),
            seed + 402,
            resamples,
        ),
    }
    contrasts_by_truth = {
        truth: {
            "access_minus_fact": cluster_interval(
                rows,
                lambda sample, truth=truth: contrast(
                    sample, "access", "fact", truth
                ),
                seed + 410 + truth_index * 10,
                resamples,
            ),
            "answerability_minus_fact": cluster_interval(
                rows,
                lambda sample, truth=truth: contrast(
                    sample, "answerability", "fact", truth
                ),
                seed + 411 + truth_index * 10,
                resamples,
            ),
            "access_minus_answerability": cluster_interval(
                rows,
                lambda sample, truth=truth: contrast(
                    sample, "access", "answerability", truth
                ),
                seed + 412 + truth_index * 10,
                resamples,
            ),
        }
        for truth_index, truth in enumerate(("true", "false"))
    }
    return {
        "n_probe_pairs": len(rows),
        "n_sets": len({row["set_id"] for row in rows}),
        "families": families,
        "paired_contrasts": contrasts,
        "paired_contrasts_by_claim_truth": contrasts_by_truth,
    }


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
    parser.add_argument("--per-probe", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    belief_rows = read_csv(Path(args.belief_scores))
    semantic_rows = read_csv(Path(args.semantic_scores))
    records = semantic_records(belief_rows, semantic_rows)
    by_pool = {
        state: [row for row in records if row["first_order_accessibility"] == state]
        for state in ("inaccessible", "accessible")
    }
    report = {
        "decision": "fantom_semantic_demand_analysis_complete",
        "evidence_tier": args.evidence_tier,
        "n_belief_score_rows": len(belief_rows),
        "n_semantic_score_rows": len(semantic_rows),
        "n_sets": len({row["set_id"] for row in records}),
        "n_matched_probe_pairs": len(records),
        "independent_sampling_unit": "conv_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "pools": {
            state: summarize_pool(rows, args.seed + 1000 * index, args.bootstrap_resamples)
            for index, (state, rows) in enumerate(by_pool.items())
        },
        "clean_sensitivity_pools": {
            state: summarize_pool(
                [row for row in rows if not row["source_annotation_anomaly"]],
                args.seed + 5000 + 1000 * index,
                args.bootstrap_resamples,
            )
            for index, (state, rows) in enumerate(by_pool.items())
        },
        "allowed_now": "Interpret only at the declared evidence tier.",
        "forbidden_now": "Do not infer an internal representation or causal mechanism.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(Path(args.per_probe), records)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
