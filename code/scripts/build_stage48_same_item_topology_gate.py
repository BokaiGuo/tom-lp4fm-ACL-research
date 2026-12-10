#!/usr/bin/env python3
"""Confirm the Stage-47 pressure-topology interaction on crossed items."""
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
PREREGISTERED_DIRECTIONS = {
    "description_order": 1,
    "coreference_pronoun_ambiguity": -1,
    "negation_evidential_wording": 1,
}
FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int = 10000) -> np.ndarray:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    return values[indices].mean(axis=1)


def ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    source_decision = json.loads(Path(args.source_decision).read_text(encoding="utf-8"))

    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, int, str, str], float] = {}
    for group in parents.values():
        base = group[0]
        crossed = base["crossed_item_id"]
        family = base["pressure_type"]
        length = int(base["context_target_tokens"])
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            deltas[(crossed, length, family, axis)] = (
                float(by_arm[arm_b]["binding_margin"])
                - float(by_arm[arm_a]["binding_margin"])
            )

    crossed_items = sorted({key[0] for key in deltas})
    rng = np.random.default_rng(4802)
    matrix: list[dict[str, object]] = []
    confirmatory_passes = 0
    for axis in AXES:
        per_item_overall: list[float] = []
        per_length: dict[int, list[float]] = {length: [] for length in LENGTHS}
        role_minus_object: list[float] = []
        for crossed in crossed_items:
            length_values = []
            for length in LENGTHS:
                role = deltas[(crossed, length, "role_decoy", axis)]
                obj = deltas[(crossed, length, "object_decoy", axis)]
                composite = deltas[(crossed, length, "role_object_decoy", axis)]
                interaction = composite - 0.5 * (role + obj)
                per_length[length].append(interaction)
                length_values.append(interaction)
                role_minus_object.append(role - obj)
            per_item_overall.append(float(np.mean(length_values)))
        overall = np.asarray(per_item_overall)
        overall_boot = bootstrap(overall, rng)
        low, high = ci(overall_boot)
        direction = PREREGISTERED_DIRECTIONS.get(axis, 0)
        directional_pass = (low > 0 if direction > 0 else high < 0) if direction else False
        length_means = {length: float(np.mean(per_length[length])) for length in LENGTHS}
        length_direction_stable = (
            np.sign(length_means[1024]) == np.sign(length_means[2048]) == direction
            if direction else np.sign(length_means[1024]) == np.sign(length_means[2048])
        )
        confirmatory = axis in PREREGISTERED_DIRECTIONS and directional_pass and length_direction_stable
        confirmatory_passes += int(confirmatory)
        length_boot = {length: bootstrap(np.asarray(per_length[length]), rng) for length in LENGTHS}
        matrix.append(
            {
                "linguistic_axis": axis,
                "axis_role": "confirmatory" if axis in PREREGISTERED_DIRECTIONS else "exploratory",
                "n_crossed_items": len(crossed_items),
                "mean_composite_minus_single": float(overall.mean()),
                "ci_low": low,
                "ci_high": high,
                "preregistered_direction": direction,
                "directional_ci_pass": int(directional_pass),
                "interaction_1024": length_means[1024],
                "interaction_1024_ci_low": ci(length_boot[1024])[0],
                "interaction_1024_ci_high": ci(length_boot[1024])[1],
                "interaction_2048": length_means[2048],
                "interaction_2048_ci_low": ci(length_boot[2048])[0],
                "interaction_2048_ci_high": ci(length_boot[2048])[1],
                "length_direction_stable": int(length_direction_stable),
                "mean_role_minus_object": float(np.mean(role_minus_object)),
                "confirmatory_axis_pass": int(confirmatory),
            }
        )

    with open(output / "stage48_same_item_topology_matrix.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    complete = len(rows) == 1980 and len(parents) == 180 and len(crossed_items) == 30
    promoted = complete and source_decision["decision"] == "stage48_same_item_crossed_source_ready" and confirmatory_passes == len(PREREGISTERED_DIRECTIONS)
    decision = {
        "decision": "stage48_same_item_conflict_topology_moderation_validated" if promoted else "stage48_same_item_conflict_topology_moderation_not_promoted",
        "n_score_rows": len(rows),
        "n_parent_groups": len(parents),
        "n_crossed_items": len(crossed_items),
        "confirmatory_axes_passed": confirmatory_passes,
        "confirmatory_axes_required": len(PREREGISTERED_DIRECTIONS),
        "preregistered_directions": PREREGISTERED_DIRECTIONS,
        "allowed_now": "Claim that typed conflict topology causally moderates the tested language-form effects within the crossed stimulus construction." if promoted else "Report which preregistered interactions failed and retain conflict topology as a bounded candidate.",
        "forbidden_now": "Do not infer hidden-state mediation, human psycholinguistic universality, or model-family transfer.",
    }
    (output / "stage48_same_item_topology_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
