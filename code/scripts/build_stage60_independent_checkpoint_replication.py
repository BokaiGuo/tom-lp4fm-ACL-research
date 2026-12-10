#!/usr/bin/env python3
"""Audit Base geometry and paired checkpoint differences on independent worlds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_stage58_independent_topology_audit import (
    AXES,
    FAMILIES,
    LENGTHS,
    bootstrap,
    holm_adjust,
    sign_flip_p,
)


BASE_DIRECTIONS = {
    "description_order": 1,
    "negation_evidential_wording": -1,
}
PAIRED_DIRECTIONS = {
    "description_order": 1,
    "coreference_pronoun_ambiguity": -1,
    "negation_evidential_wording": 1,
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def world_length_gammas(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int, str], float]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, int, str, str], float] = {}
    for parent_id, group in parents.items():
        base = group[0]
        world = base["crossed_item_id"]
        length = int(base["context_target_tokens"])
        family = base["pressure_type"]
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            missing = {arm_a, arm_b} - set(by_arm)
            if missing:
                raise ValueError(f"{parent_id}: missing {axis} arms {sorted(missing)}")
            deltas[(world, length, family, axis)] = (
                float(by_arm[arm_b]["binding_margin"])
                - float(by_arm[arm_a]["binding_margin"])
            )
    worlds = sorted({key[0] for key in deltas})
    result: dict[tuple[str, int, str], float] = {}
    for world in worlds:
        for length in LENGTHS:
            for axis in AXES:
                role = deltas[(world, length, "role_decoy", axis)]
                obj = deltas[(world, length, "object_decoy", axis)]
                joint = deltas[(world, length, "role_object_decoy", axis)]
                result[(world, length, axis)] = joint - 0.5 * (role + obj)
    return result


def directional_rows(
    values_by_axis: dict[str, np.ndarray],
    length_by_axis: dict[str, dict[int, np.ndarray]],
    directions: dict[str, int],
    rng: np.random.Generator,
    bootstrap_samples: int,
    permutation_samples: int,
    mean_field: str,
) -> list[dict[str, object]]:
    raw = {
        axis: sign_flip_p(values_by_axis[axis], direction, rng, permutation_samples)
        for axis, direction in directions.items()
    }
    adjusted = holm_adjust(raw)
    rows: list[dict[str, object]] = []
    for axis, values in values_by_axis.items():
        boot = bootstrap(values, rng, bootstrap_samples)
        low, high = np.quantile(boot, [0.025, 0.975])
        direction = directions.get(axis, 0)
        length_means = {
            length: float(length_by_axis[axis][length].mean()) for length in LENGTHS
        }
        if direction:
            directional_ci = low > 0 if direction > 0 else high < 0
            stable = all(np.sign(length_means[length]) == direction for length in LENGTHS)
            passed = bool(directional_ci and stable and adjusted[axis] <= 0.05)
        else:
            stable = np.sign(length_means[1024]) == np.sign(length_means[2048])
            passed = False
        sd = float(values.std(ddof=1))
        row: dict[str, object] = {
            "linguistic_axis": axis,
            "axis_role": "confirmatory" if direction else "descriptive",
            "n_independent_worlds": len(values),
            mean_field: float(values.mean()),
            "bootstrap_ci_low": float(low),
            "bootstrap_ci_high": float(high),
            "standardized_effect_dz": float(values.mean() / sd) if sd else float("inf"),
            "frozen_direction": direction,
            "directional_sign_flip_p": raw.get(axis, ""),
            "holm_adjusted_p": adjusted.get(axis, ""),
            "mean_1024": length_means[1024],
            "mean_2048": length_means[2048],
            "length_direction_stable": int(stable),
            "axis_pass": int(passed),
        }
        for length in LENGTHS:
            length_boot = bootstrap(length_by_axis[axis][length], rng, bootstrap_samples)
            length_low, length_high = np.quantile(length_boot, [0.025, 0.975])
            row[f"mean_{length}_ci_low"] = float(length_low)
            row[f"mean_{length}_ci_high"] = float(length_high)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tier(passed: int, total: int) -> str:
    if passed == total:
        return "validated"
    if passed == total - 1:
        return "partial"
    return "failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruct", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-worlds", type=int, default=40)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    instruct_path, base_path = Path(args.instruct), Path(args.base)
    instruct_rows, base_rows = read_rows(instruct_path), read_rows(base_path)
    instruct_ids = {row["stimulus_id"] for row in instruct_rows}
    base_ids = {row["stimulus_id"] for row in base_rows}
    if instruct_ids != base_ids:
        raise ValueError("Instruct and Base stimulus IDs do not align")

    instruct = world_length_gammas(instruct_rows)
    base = world_length_gammas(base_rows)
    if set(instruct) != set(base):
        raise ValueError("Instruct and Base world-length-axis cells do not align")
    worlds = sorted({key[0] for key in base})

    base_values: dict[str, np.ndarray] = {}
    base_lengths: dict[str, dict[int, np.ndarray]] = {}
    paired_values: dict[str, np.ndarray] = {}
    paired_lengths: dict[str, dict[int, np.ndarray]] = {}
    for axis in AXES:
        base_lengths[axis] = {
            length: np.asarray([base[(world, length, axis)] for world in worlds])
            for length in LENGTHS
        }
        paired_lengths[axis] = {
            length: np.asarray(
                [instruct[(world, length, axis)] - base[(world, length, axis)] for world in worlds]
            )
            for length in LENGTHS
        }
        base_values[axis] = np.mean(
            np.stack([base_lengths[axis][length] for length in LENGTHS]), axis=0
        )
        paired_values[axis] = np.mean(
            np.stack([paired_lengths[axis][length] for length in LENGTHS]), axis=0
        )

    rng = np.random.default_rng(6002)
    base_matrix = directional_rows(
        base_values,
        base_lengths,
        BASE_DIRECTIONS,
        rng,
        args.bootstrap_samples,
        args.permutation_samples,
        "mean_joint_minus_average_single",
    )
    paired_matrix = directional_rows(
        paired_values,
        paired_lengths,
        PAIRED_DIRECTIONS,
        rng,
        args.bootstrap_samples,
        args.permutation_samples,
        "mean_gamma_instruct_minus_base",
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    base_path_out = output / "stage60_base_independent_topology_matrix.csv"
    paired_path_out = output / "stage60_paired_checkpoint_contrast.csv"
    write_csv(base_path_out, base_matrix)
    write_csv(paired_path_out, paired_matrix)

    source = json.loads(Path(args.source_decision).read_text(encoding="utf-8"))
    expected_parents = args.expected_worlds * len(FAMILIES) * len(LENGTHS)
    expected_rows = expected_parents * 11
    complete = (
        len(instruct_rows) == expected_rows
        and len(base_rows) == expected_rows
        and len(instruct_ids) == expected_rows
        and len(base_ids) == expected_rows
        and len(worlds) == args.expected_worlds
        and len({row["parent_stimulus_id"] for row in instruct_rows}) == expected_parents
        and len({row["parent_stimulus_id"] for row in base_rows}) == expected_parents
        and source.get("prior_latent_signature_overlap") == 0
    )
    base_passed = sum(
        int(row["axis_pass"])
        for row in base_matrix
        if row["linguistic_axis"] in BASE_DIRECTIONS
    )
    paired_passed = sum(int(row["axis_pass"]) for row in paired_matrix)
    base_tier = tier(base_passed, len(BASE_DIRECTIONS)) if complete else "incomplete"
    paired_tier = tier(paired_passed, len(PAIRED_DIRECTIONS)) if complete else "incomplete"
    decision = {
        "decision": f"stage60_base_{base_tier}_paired_{paired_tier}",
        "complete": complete,
        "n_score_rows_per_checkpoint": len(base_rows),
        "n_parent_groups": len({row["parent_stimulus_id"] for row in base_rows}),
        "n_independent_worlds": len(worlds),
        "base_confirmatory_axes_passed": base_passed,
        "base_confirmatory_axes_required": len(BASE_DIRECTIONS),
        "paired_axes_passed": paired_passed,
        "paired_axes_required": len(PAIRED_DIRECTIONS),
        "base_frozen_directions": BASE_DIRECTIONS,
        "paired_frozen_directions": PAIRED_DIRECTIONS,
        "multiplicity_control": (
            "Holm correction separately over two Base tests and three paired checkpoint tests"
        ),
        "input_sha256": {
            "instruct": file_hash(instruct_path),
            "base": file_hash(base_path),
        },
        "allowed_now": (
            "Report only the independently passed Base axes and paired checkpoint differences."
        ),
        "forbidden_now": (
            "Do not attribute checkpoint differences causally to instruction tuning, claim "
            "model-family transfer, or infer an internal causal source-selection mechanism."
        ),
    }
    (output / "stage60_independent_checkpoint_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
