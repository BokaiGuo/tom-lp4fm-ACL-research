#!/usr/bin/env python3
"""Localize Stage-44/46 failures as language-by-pressure interactions.

This audit is diagnostic rather than confirmatory because the composite
role_object_decoy family comes from an item-disjoint pool. It uses item-cluster
bootstrap and length-stratified contrasts to decide whether a same-item crossed
pressure experiment is scientifically justified.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
    "role_label_vs_name": ("role_label", "name_explicit"),
}
FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)


def read_rows(paths: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def parent_deltas(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["parent_stimulus_id"]].append(row)
    output: list[dict[str, object]] = []
    for parent, group in groups.items():
        base = group[0]
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            if arm_a not in by_arm or arm_b not in by_arm:
                continue
            output.append(
                {
                    "parent_stimulus_id": parent,
                    "item_id": base["item_id"],
                    "pressure_type": base["pressure_type"],
                    "context_target_tokens": int(base["context_target_tokens"]),
                    "linguistic_axis": axis,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "delta": float(by_arm[arm_b]["binding_margin"])
                    - float(by_arm[arm_a]["binding_margin"]),
                    "controller_swap": int(
                        by_arm[arm_a]["typed_argmax"] != by_arm[arm_b]["typed_argmax"]
                    ),
                }
            )
    return output


def clustered_values(rows: list[dict[str, object]]) -> dict[str, np.ndarray]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        clusters[str(row["item_id"])].append(float(row["delta"]))
    return {item: np.asarray(values, dtype=float) for item, values in clusters.items()}


def cluster_bootstrap(rows: list[dict[str, object]], rng: np.random.Generator, n: int = 8000) -> np.ndarray:
    clusters = clustered_values(rows)
    items = list(clusters)
    output = np.empty(n, dtype=float)
    for index in range(n):
        sampled = rng.choice(items, size=len(items), replace=True)
        output[index] = np.concatenate([clusters[item] for item in sampled]).mean()
    return output


def ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def excludes_zero(low: float, high: float) -> bool:
    return low > 0 or high < 0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    deltas = parent_deltas(read_rows(args.scores))
    rng = np.random.default_rng(4701)

    summary: list[dict[str, object]] = []
    boot: dict[tuple[str, str, int | None], np.ndarray] = {}
    for axis in AXES:
        for family in FAMILIES:
            family_rows = [
                row for row in deltas
                if row["linguistic_axis"] == axis and row["pressure_type"] == family
            ]
            values = np.asarray([float(row["delta"]) for row in family_rows])
            family_boot = cluster_bootstrap(family_rows, rng)
            boot[(axis, family, None)] = family_boot
            low, high = ci(family_boot)
            summary.append(
                {
                    "linguistic_axis": axis,
                    "pressure_type": family,
                    "n_items": len({row["item_id"] for row in family_rows}),
                    "n_parent_rows": len(family_rows),
                    "mean_delta": float(values.mean()),
                    "median_delta": float(np.median(values)),
                    "cluster_bootstrap_ci_low": low,
                    "cluster_bootstrap_ci_high": high,
                    "controller_swap_count": sum(int(row["controller_swap"]) for row in family_rows),
                }
            )
            for length in LENGTHS:
                length_rows = [row for row in family_rows if row["context_target_tokens"] == length]
                boot[(axis, family, length)] = cluster_bootstrap(length_rows, rng)

    interactions: list[dict[str, object]] = []
    for axis in AXES:
        role = boot[(axis, "role_decoy", None)]
        obj = boot[(axis, "object_decoy", None)]
        composite = boot[(axis, "role_object_decoy", None)]
        topology = composite - 0.5 * (role + obj)
        role_object = role - obj
        topology_low, topology_high = ci(topology)
        role_object_low, role_object_high = ci(role_object)
        length_interactions: dict[int, float] = {}
        length_cis: dict[int, tuple[float, float]] = {}
        for length in LENGTHS:
            contrast = boot[(axis, "role_object_decoy", length)] - 0.5 * (
                boot[(axis, "role_decoy", length)] + boot[(axis, "object_decoy", length)]
            )
            length_interactions[length] = float(contrast.mean())
            length_cis[length] = ci(contrast)
        same_length_direction = np.sign(length_interactions[1024]) == np.sign(length_interactions[2048])
        interactions.append(
            {
                "linguistic_axis": axis,
                "composite_minus_single_mean": float(topology.mean()),
                "topology_ci_low": topology_low,
                "topology_ci_high": topology_high,
                "topology_interaction_pass": int(excludes_zero(topology_low, topology_high)),
                "role_minus_object": float(role_object.mean()),
                "role_object_ci_low": role_object_low,
                "role_object_ci_high": role_object_high,
                "interaction_1024": length_interactions[1024],
                "interaction_1024_ci_low": length_cis[1024][0],
                "interaction_1024_ci_high": length_cis[1024][1],
                "interaction_2048": length_interactions[2048],
                "interaction_2048_ci_low": length_cis[2048][0],
                "interaction_2048_ci_high": length_cis[2048][1],
                "same_interaction_direction_across_lengths": int(same_length_direction),
            }
        )

    write_csv(output / "stage47_family_axis_summary.csv", summary)
    write_csv(output / "stage47_topology_interaction_matrix.csv", interactions)
    interaction_passes = sum(int(row["topology_interaction_pass"]) for row in interactions)
    length_stable = sum(int(row["same_interaction_direction_across_lengths"]) for row in interactions)
    candidate = interaction_passes >= 2 and length_stable >= 2
    decision = {
        "decision": "stage47_conflict_topology_moderation_candidate" if candidate else "stage47_conflict_topology_moderation_not_supported",
        "topology_interactions_passed": interaction_passes,
        "topology_interactions_total": len(AXES),
        "length_direction_stable_axes": length_stable,
        "critical_confound": "pressure family is confounded with item pool and split; Stage47 is localization evidence, not causal moderation proof",
        "allowed_now": "Motivate a same-item crossed pressure-topology experiment with frozen linguistic arms." if candidate else "Retain axis-specific non-portability without a unified pressure-topology mechanism.",
        "forbidden_now": "Do not claim causal pressure-topology moderation until the same stories are crossed over pressure families.",
    }
    (output / "stage47_language_pressure_interaction_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
