#!/usr/bin/env python3
"""Analyze frozen two-token answer-source robustness."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_stage58_independent_topology_audit import (
    AXES, DIRECTIONS, FAMILIES, LENGTHS, bootstrap, holm_adjust, sign_flip_p,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    manifest = json.loads(Path(args.manifest_decision).read_text(encoding="utf-8"))
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas = {}
    for parent_id, group in parents.items():
        base = group[0]
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {row["linguistic_arm"]: row for row in group
                      if row["linguistic_axis"] == axis}
            if {arm_a, arm_b} - set(by_arm):
                raise ValueError(f"{parent_id}: incomplete {axis}")
            deltas[(base["crossed_item_id"], int(base["context_target_tokens"]),
                    base["pressure_type"], axis)] = (
                float(by_arm[arm_b]["binding_margin"]) - float(by_arm[arm_a]["binding_margin"]))
    worlds = sorted({key[0] for key in deltas})
    rng = np.random.default_rng(5902)
    values_by_axis = {}; values_by_length = {}; raw_p = {}
    for axis in AXES:
        per_world = []; per_length = {length: [] for length in LENGTHS}
        for world in worlds:
            current = []
            for length in LENGTHS:
                role = deltas[(world, length, "role_decoy", axis)]
                obj = deltas[(world, length, "object_decoy", axis)]
                joint = deltas[(world, length, "role_object_decoy", axis)]
                gamma = joint - 0.5 * (role + obj)
                per_length[length].append(gamma); current.append(gamma)
            per_world.append(float(np.mean(current)))
        values_by_axis[axis] = np.asarray(per_world)
        values_by_length[axis] = {k: np.asarray(v) for k, v in per_length.items()}
        raw_p[axis] = sign_flip_p(values_by_axis[axis], DIRECTIONS[axis], rng, args.permutation_samples)
    adjusted = holm_adjust(raw_p)
    matrix = []
    for axis, values in values_by_axis.items():
        draws = bootstrap(values, rng, args.bootstrap_samples)
        low, high = np.quantile(draws, [0.025, 0.975])
        direction = DIRECTIONS[axis]
        means = {length: float(values_by_length[axis][length].mean()) for length in LENGTHS}
        stable = all(np.sign(means[length]) == direction for length in LENGTHS)
        interval_pass = low > 0 if direction > 0 else high < 0
        passed = bool(interval_pass and stable and adjusted[axis] <= 0.05)
        sd = float(values.std(ddof=1))
        record = {
            "linguistic_axis": axis, "n_worlds": len(values),
            "mean_joint_minus_average_single": float(values.mean()),
            "bootstrap_ci_low": float(low), "bootstrap_ci_high": float(high),
            "standardized_effect_dz": float(values.mean() / sd) if sd else float("inf"),
            "directional_sign_flip_p": raw_p[axis], "holm_adjusted_p": adjusted[axis],
            "interaction_1024": means[1024], "interaction_2048": means[2048],
            "length_direction_stable": int(stable), "axis_pass": int(passed),
        }
        matrix.append(record)
    with (out / "multitoken_topology_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0])); writer.writeheader(); writer.writerows(matrix)
    passes = {row["linguistic_axis"]: bool(row["axis_pass"]) for row in matrix}
    complete = (len(rows) == 720 and len(parents) == 120 and len(worlds) == 20
                and manifest.get("decision") == "multitoken_manifest_ready")
    central_pass = passes["description_order"] and passes["negation_evidential_wording"]
    decision = {
        "decision": "multitoken_narrow_claim_robustness_validated" if complete and central_pass else "multitoken_narrow_claim_robustness_failed",
        "complete": complete, "n_score_rows": len(rows), "n_parent_groups": len(parents),
        "n_worlds": len(worlds), "axis_passes": passes,
        "central_axes_required": ["description_order", "negation_evidential_wording"],
        "multiplicity_control": "Holm correction over all three directional sign-flip tests",
        "allowed_now": "Report full-sequence robustness only for axes meeting the frozen criteria.",
        "forbidden_now": "Do not use this 20-world focal-checkpoint test as model-family or natural-language generality evidence.",
    }
    (out / "multitoken_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
