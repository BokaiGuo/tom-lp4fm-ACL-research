#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np


CANDIDATES = ("queried_belief", "reality", "other_agent", "object_distractor")
HELMERT = np.array(
    [[1.0, -1.0, 0.0, 0.0], [1.0, 1.0, -2.0, 0.0], [1.0, 1.0, 1.0, -3.0]],
    dtype=float,
)
HELMERT /= np.linalg.norm(HELMERT, axis=1, keepdims=True)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def response(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[f"centered_delta_{key}"]) for key in CANDIDATES])


def operator(rows: list[dict[str, str]]) -> np.ndarray:
    indexed = {(row["axis_name"], float(row["dose_fraction_of_native_applied_norm"])): row for row in rows}
    columns = []
    for axis in ("helmert_1", "helmert_2", "helmert_3"):
        estimates = []
        for fraction in (0.25, 0.5):
            positive = indexed[(axis, fraction)]
            negative = indexed[(axis, -fraction)]
            dose = abs(float(positive["absolute_dose"]))
            estimates.append((response(positive) - response(negative)) / (2.0 * dose))
        columns.append(np.mean(estimates, axis=0))
    return HELMERT @ np.column_stack(columns)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(left * right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    seed: int = 4101,
    samples: int = 4000,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for index in range(samples):
        estimates[index] = statistic(values[rng.integers(0, len(values), len(values))])
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit isotropic typed gain across paired checkpoints.")
    parser.add_argument("--response-csvs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-pairs", type=int, default=60)
    parser.add_argument("--bootstrap-samples", type=int, default=4000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for path in args.response_csvs:
        for row in read_csv(path):
            grouped[(row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])].append(row)

    directions = ("base_basis_to_instruct", "instruct_basis_to_base")
    paired_keys = sorted(set(key[1:] for key in grouped if key[0] == directions[0]) & set(key[1:] for key in grouped if key[0] == directions[1]))
    pair_rows: list[dict[str, Any]] = []
    cyclic = np.eye(3)[:, [1, 2, 0]]
    for candidate_cell_id, layer, item_id in paired_keys:
        instruct = operator(grouped[(directions[0], candidate_cell_id, layer, item_id)])
        base = operator(grouped[(directions[1], candidate_cell_id, layer, item_id)])
        alpha = float(np.sum(instruct * base) / np.sum(base * base))
        scaled_residual = float(np.linalg.norm(instruct - alpha * base) / np.linalg.norm(instruct))
        unscaled_residual = float(np.linalg.norm(instruct - base) / np.linalg.norm(instruct))
        identity = np.eye(3)

        def isotropic_residual(matrix: np.ndarray) -> float:
            gain = float(np.trace(matrix) / 3.0)
            return float(np.linalg.norm(matrix - gain * identity) / np.linalg.norm(matrix))

        pair_rows.append(
            {
                "candidate_cell_id": candidate_cell_id,
                "layer": int(layer),
                "item_id": item_id,
                "instruct_over_base_gain": alpha,
                "matched_operator_cosine": cosine(instruct, base),
                "cyclic_mismatched_axis_cosine": cosine(instruct, base @ cyclic),
                "unscaled_relative_residual": unscaled_residual,
                "scaled_relative_residual": scaled_residual,
                "scale_explained_fraction": 1.0 - scaled_residual / max(unscaled_residual, 1e-12),
                "instruct_isotropic_residual": isotropic_residual(instruct),
                "base_isotropic_residual": isotropic_residual(base),
                "instruct_condition_number": float(np.linalg.cond(instruct)),
                "base_condition_number": float(np.linalg.cond(base)),
            }
        )

    metric_names = [name for name in pair_rows[0] if name not in {"candidate_cell_id", "layer", "item_id"}]
    summary_rows: list[dict[str, Any]] = []
    strata = [("all", pair_rows)]
    for (cell, layer), values in sorted(defaultdict(list, {
        key: [row for row in pair_rows if (row["candidate_cell_id"], row["layer"]) == key]
        for key in {(row["candidate_cell_id"], row["layer"]) for row in pair_rows}
    }).items()):
        strata.append((f"{cell}__layer_{layer}", values))
    for stratum, values in strata:
        row: dict[str, Any] = {"stratum": stratum, "n_pairs": len(values)}
        for offset, metric in enumerate(metric_names):
            array = np.array([float(value[metric]) for value in values])
            low, high = bootstrap_ci(array, seed=4101 + offset, samples=args.bootstrap_samples)
            row[f"median_{metric}"] = float(np.median(array))
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        row["isotropic_gain_gate"] = int(
            len(values) >= 20
            and row["matched_operator_cosine_ci_low"] >= 0.95
            and row["scaled_relative_residual_ci_high"] <= 0.20
            and row["instruct_over_base_gain_ci_low"] >= 1.20
            and row["instruct_isotropic_residual_ci_high"] <= 0.20
            and row["base_isotropic_residual_ci_high"] <= 0.25
            and row["median_matched_operator_cosine"] - row["median_cyclic_mismatched_axis_cosine"] >= 0.50
        )
        summary_rows.append(row)

    coverage = len(pair_rows) == args.expected_pairs
    all_gate = summary_rows[0]["isotropic_gain_gate"] == 1
    named_gates = sum(row["isotropic_gain_gate"] for row in summary_rows[1:])
    decision = {
        "decision": "stage41_isotropic_typed_gain_law_validated" if coverage and all_gate else "stage41_isotropic_typed_gain_law_not_promoted",
        "coverage_complete": coverage,
        "n_paired_groups": len(pair_rows),
        "overall_gate": int(all_gate),
        "n_named_gates_passed": int(named_gates),
        "n_named_gates": len(summary_rows) - 1,
        "allowed_now": "Claim a paired, held-out, local typed-interface gain-shape decomposition if the gate passes.",
        "forbidden_now": "Do not infer global hidden-state equivalence, belief control, or non-final policy mediation.",
    }
    write_csv(output_dir / "stage41_isotropic_gain_pairs.csv", pair_rows)
    write_csv(output_dir / "stage41_isotropic_gain_summary.csv", summary_rows)
    (output_dir / "stage41_isotropic_gain_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
