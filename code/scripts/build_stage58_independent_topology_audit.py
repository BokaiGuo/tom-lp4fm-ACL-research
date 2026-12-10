#!/usr/bin/env python3
"""Audit the preregistered COLING independent typed-topology replication."""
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
}
DIRECTIONS = {
    "description_order": 1,
    "coreference_pronoun_ambiguity": -1,
    "negation_evidential_wording": 1,
}
FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    return values[indices].mean(axis=1)


def sign_flip_p(values: np.ndarray, direction: int, rng: np.random.Generator, n: int) -> float:
    oriented = values * direction
    observed = float(oriented.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, len(values)))
    null_means = (signs * oriented).mean(axis=1)
    return float((np.count_nonzero(null_means >= observed) + 1) / (n + 1))


def holm_adjust(raw: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw, key=raw.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, axis in enumerate(ordered):
        running = max(running, min(1.0, raw[axis] * (total - rank)))
        adjusted[axis] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-items", type=int, default=40)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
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
    for parent_id, group in parents.items():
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
            missing = {arm_a, arm_b} - set(by_arm)
            if missing:
                raise ValueError(f"{parent_id}: missing {axis} arms {sorted(missing)}")
            deltas[(crossed, length, family, axis)] = (
                float(by_arm[arm_b]["binding_margin"])
                - float(by_arm[arm_a]["binding_margin"])
            )

    crossed_items = sorted({key[0] for key in deltas})
    rng = np.random.default_rng(5802)
    axis_values: dict[str, np.ndarray] = {}
    length_values: dict[str, dict[int, np.ndarray]] = {}
    raw_p: dict[str, float] = {}
    for axis in AXES:
        per_item: list[float] = []
        per_length: dict[int, list[float]] = {length: [] for length in LENGTHS}
        for crossed in crossed_items:
            item_values = []
            for length in LENGTHS:
                role = deltas[(crossed, length, "role_decoy", axis)]
                obj = deltas[(crossed, length, "object_decoy", axis)]
                joint = deltas[(crossed, length, "role_object_decoy", axis)]
                interaction = joint - 0.5 * (role + obj)
                per_length[length].append(interaction)
                item_values.append(interaction)
            per_item.append(float(np.mean(item_values)))
        values = np.asarray(per_item)
        axis_values[axis] = values
        length_values[axis] = {k: np.asarray(v) for k, v in per_length.items()}
        raw_p[axis] = sign_flip_p(values, DIRECTIONS[axis], rng, args.permutation_samples)

    adjusted_p = holm_adjust(raw_p)
    matrix: list[dict[str, object]] = []
    passed = 0
    for axis, values in axis_values.items():
        boot = bootstrap(values, rng, args.bootstrap_samples)
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
        direction = DIRECTIONS[axis]
        directional_ci = bool(ci_low > 0) if direction > 0 else bool(ci_high < 0)
        length_means = {length: float(length_values[axis][length].mean()) for length in LENGTHS}
        stable = all(np.sign(length_means[length]) == direction for length in LENGTHS)
        sd = float(values.std(ddof=1))
        dz = float(values.mean() / sd) if sd > 0 else float("inf")
        axis_pass = directional_ci and stable and adjusted_p[axis] <= 0.05
        passed += int(axis_pass)
        row: dict[str, object] = {
            "linguistic_axis": axis,
            "n_independent_worlds": len(values),
            "mean_joint_minus_average_single": float(values.mean()),
            "bootstrap_ci_low": float(ci_low),
            "bootstrap_ci_high": float(ci_high),
            "standardized_effect_dz": dz,
            "directional_sign_flip_p": raw_p[axis],
            "holm_adjusted_p": adjusted_p[axis],
            "preregistered_direction": direction,
            "interaction_1024": length_means[1024],
            "interaction_2048": length_means[2048],
            "length_direction_stable": int(stable),
            "replication_pass": int(axis_pass),
        }
        for length in LENGTHS:
            lb = bootstrap(length_values[axis][length], rng, args.bootstrap_samples)
            lo, hi = np.quantile(lb, [0.025, 0.975])
            row[f"interaction_{length}_ci_low"] = float(lo)
            row[f"interaction_{length}_ci_high"] = float(hi)
        matrix.append(row)

    expected_parents = args.expected_items * len(FAMILIES) * len(LENGTHS)
    expected_rows = expected_parents * 11
    complete = (
        len(rows) == expected_rows
        and len(parents) == expected_parents
        and len(crossed_items) == args.expected_items
        and source_decision.get("decision") == "stage58_same_item_crossed_source_ready"
        and source_decision.get("prior_latent_signature_overlap") == 0
    )
    if complete and passed == 3:
        verdict = "stage58_independent_typed_arbitration_replication_validated"
    elif complete and passed == 2:
        verdict = "stage58_independent_typed_arbitration_replication_partial"
    else:
        verdict = "stage58_independent_typed_arbitration_replication_failed"

    with (output / "stage58_independent_topology_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    decision = {
        "decision": verdict,
        "complete": complete,
        "n_score_rows": len(rows),
        "n_parent_groups": len(parents),
        "n_independent_worlds": len(crossed_items),
        "confirmatory_axes_passed": passed,
        "confirmatory_axes_required": 3,
        "preregistered_directions": DIRECTIONS,
        "multiplicity_control": "Holm correction over three directional sign-flip tests",
        "allowed_now": (
            "Report a three-axis independent typed-topology replication in the tested Qwen2.5-7B-Instruct protocol."
            if verdict.endswith("validated")
            else "Report the per-axis outcome and narrow the central claim to the independently replicated axes."
        ),
        "forbidden_now": "Do not claim human psycholinguistic universality, hidden-state causality, or model-family transfer.",
    }
    (output / "stage58_independent_topology_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
