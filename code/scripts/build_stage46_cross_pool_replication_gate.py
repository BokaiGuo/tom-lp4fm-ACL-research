#!/usr/bin/env python3
"""Pre-registered cross-pool replication gate for Stage-46.

The gate is intentionally stricter than checking whether two held-out effects
are individually significant. It asks whether the complete Stage-44 signature
replicates: two primary axes remain directional while two negative-control axes
remain null under an item-disjoint pressure-family shift.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
    "role_label_vs_name": ("role_label", "name_explicit"),
}
PRIMARY_AXES = ("description_order", "coreference_pronoun_ambiguity")
CONTROL_AXES = ("negation_evidential_wording", "role_label_vs_name")
MIN_EFFECT_RATIO = 0.4
MAX_EFFECT_RATIO = 2.5


def read_rows(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def deltas(rows: list[dict[str, str]], axis: str) -> np.ndarray:
    arm_a, arm_b = AXES[axis]
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["parent_stimulus_id"], []).append(row)
    values: list[float] = []
    for group in groups.values():
        by_arm = {
            row["linguistic_arm"]: row
            for row in group
            if row["linguistic_axis"] == axis
        }
        if arm_a in by_arm and arm_b in by_arm:
            values.append(
                float(by_arm[arm_b]["binding_margin"])
                - float(by_arm[arm_a]["binding_margin"])
            )
    return np.asarray(values, dtype=float)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n: int = 8000) -> np.ndarray:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    return values[indices].mean(axis=1)


def excludes_zero_in_direction(low: float, high: float, direction: float) -> bool:
    return high < 0 if direction < 0 else low > 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage44-scores", required=True)
    parser.add_argument("--stage46-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stage44 = read_rows(args.stage44_scores)
    stage46 = read_rows(args.stage46_scores)
    rng = np.random.default_rng(4601)
    rows: list[dict[str, object]] = []

    for axis in AXES:
        discovery = deltas(stage44, axis)
        replication = deltas(stage46, axis)
        discovery_boot = bootstrap_mean(discovery, rng)
        replication_boot = bootstrap_mean(replication, rng)
        difference_boot = replication_boot - discovery_boot
        discovery_mean = float(discovery.mean())
        replication_mean = float(replication.mean())
        rep_low, rep_high = np.quantile(replication_boot, [0.025, 0.975])
        diff_low, diff_high = np.quantile(difference_boot, [0.025, 0.975])
        ratio = abs(replication_mean) / max(abs(discovery_mean), 1e-12)
        same_sign = bool(np.sign(replication_mean) == np.sign(discovery_mean))
        directional = excludes_zero_in_direction(float(rep_low), float(rep_high), discovery_mean)
        ratio_gate = MIN_EFFECT_RATIO <= ratio <= MAX_EFFECT_RATIO
        primary_pass = axis in PRIMARY_AXES and same_sign and directional and ratio_gate
        control_null = axis in CONTROL_AXES and float(rep_low) <= 0 <= float(rep_high)
        rows.append(
            {
                "linguistic_axis": axis,
                "axis_role": "primary" if axis in PRIMARY_AXES else "negative_control",
                "n_stage44": len(discovery),
                "n_stage46": len(replication),
                "stage44_mean_delta": discovery_mean,
                "stage46_mean_delta": replication_mean,
                "stage46_ci_low": float(rep_low),
                "stage46_ci_high": float(rep_high),
                "absolute_effect_ratio": ratio,
                "same_sign": int(same_sign),
                "directional_ci_pass": int(directional),
                "ratio_gate_pass": int(ratio_gate),
                "control_null_pass": int(control_null),
                "cross_pool_difference_ci_low": float(diff_low),
                "cross_pool_difference_ci_high": float(diff_high),
                "primary_replication_pass": int(primary_pass),
            }
        )

    with open(output / "stage46_cross_pool_replication_matrix.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    primary_passes = sum(int(row["primary_replication_pass"]) for row in rows)
    control_passes = sum(int(row["control_null_pass"]) for row in rows)
    promoted = primary_passes == len(PRIMARY_AXES) and control_passes == len(CONTROL_AXES)
    decision = {
        "decision": "stage46_cross_pool_linguistic_signature_promoted" if promoted else "stage46_cross_pool_linguistic_signature_not_promoted",
        "primary_axes_passed": primary_passes,
        "primary_axes_required": len(PRIMARY_AXES),
        "negative_controls_passed": control_passes,
        "negative_controls_required": len(CONTROL_AXES),
        "effect_ratio_gate": [MIN_EFFECT_RATIO, MAX_EFFECT_RATIO],
        "allowed_now": "Claim an item-disjoint, pressure-family-shift replication of the bounded typed linguistic-binding signature." if promoted else "Report axis-specific held-out results and localize any failed axis or control without prompt refitting.",
        "forbidden_now": "Do not claim human psycholinguistic universality, broad model-family transfer, or hidden-state causal mediation.",
    }
    (output / "stage46_cross_pool_replication_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
