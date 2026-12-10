#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


CANDIDATES = ("queried_belief", "reality", "other_agent", "object_distractor")
HELMERT = np.array(
    [
        [1.0, -1.0, 0.0, 0.0],
        [1.0, 1.0, -2.0, 0.0],
        [1.0, 1.0, 1.0, -3.0],
    ],
    dtype=float,
)
HELMERT /= np.linalg.norm(HELMERT, axis=1, keepdims=True)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denom) if denom else 0.0


def _response(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[f"centered_delta_{key}"]) for key in CANDIDATES])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-40 typed response operators.")
    parser.add_argument("--response-csvs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-groups", type=int, default=120)
    parser.add_argument("--max-even_ratio", type=float, default=0.25)
    parser.add_argument("--min-dose-cosine", type=float, default=0.9)
    parser.add_argument("--min-simplex-random-gain-ratio", type=float, default=1.25)
    parser.add_argument("--min-direction-pass-rate", type=float, default=0.75)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for path in args.response_csvs for row in _read_csv(path)]
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
        grouped[key].append(row)

    group_rows: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        indexed = {(row["axis_name"], float(row["dose_fraction_of_native_applied_norm"])): row for row in values}
        derivatives: dict[tuple[str, float], np.ndarray] = {}
        even_ratios = []
        for axis in ("helmert_1", "helmert_2", "helmert_3", "random_norm_matched"):
            for fraction in (0.25, 0.5):
                positive = _response(indexed[(axis, fraction)])
                negative = _response(indexed[(axis, -fraction)])
                absolute_dose = abs(float(indexed[(axis, fraction)]["absolute_dose"]))
                derivatives[(axis, fraction)] = (positive - negative) / (2.0 * absolute_dose)
                even_ratios.append(
                    float(np.linalg.norm(positive + negative) / max(np.linalg.norm(positive - negative), 1e-12))
                )
        dose_cosines = [
            _cosine(derivatives[(axis, 0.25)], derivatives[(axis, 0.5)])
            for axis in ("helmert_1", "helmert_2", "helmert_3")
        ]
        simplex_derivatives = np.column_stack(
            [derivatives[(f"helmert_{index}", 0.25)] for index in (1, 2, 3)]
        )
        response_operator = HELMERT @ simplex_derivatives
        singular_values = np.linalg.svd(response_operator, compute_uv=False)
        simplex_gain = float(np.mean(np.linalg.norm(simplex_derivatives, axis=0)))
        random_gain = float(np.linalg.norm(derivatives[("random_norm_matched", 0.25)]))
        gain_ratio = simplex_gain / max(random_gain, 1e-12)
        median_even = float(np.median(even_ratios))
        min_cosine = float(min(dose_cosines))
        operator_rank = int(np.sum(singular_values > max(singular_values[0] * 0.05, 1e-6)))
        local_linearity_gate = int(
            median_even <= args.max_even_ratio and min_cosine >= args.min_dose_cosine
        )
        specificity_gate = int(gain_ratio >= args.min_simplex_random_gain_ratio)
        operator_gate = int(local_linearity_gate and specificity_gate and operator_rank >= 2)
        group_rows.append(
            {
                "transport_direction": key[0],
                "candidate_cell_id": key[1],
                "layer": key[2],
                "item_id": key[3],
                "n_rows": len(values),
                "median_even_ratio": median_even,
                "min_symmetric_dose_cosine": min_cosine,
                "simplex_response_gain": simplex_gain,
                "random_response_gain": random_gain,
                "simplex_random_gain_ratio": gain_ratio,
                "operator_singular_value_1": float(singular_values[0]),
                "operator_singular_value_2": float(singular_values[1]),
                "operator_singular_value_3": float(singular_values[2]),
                "operator_rank_5pct": operator_rank,
                "local_linearity_gate": local_linearity_gate,
                "simplex_specificity_gate": specificity_gate,
                "typed_response_operator_gate": operator_gate,
            }
        )

    summary_rows = []
    for direction in sorted({row["transport_direction"] for row in group_rows}):
        selected = [row for row in group_rows if row["transport_direction"] == direction]
        passed = sum(row["typed_response_operator_gate"] for row in selected)
        summary_rows.append(
            {
                "transport_direction": direction,
                "n_groups": len(selected),
                "n_operator_gates_passed": passed,
                "operator_pass_rate": passed / len(selected),
                "median_even_ratio": float(np.median([row["median_even_ratio"] for row in selected])),
                "median_min_symmetric_dose_cosine": float(np.median([row["min_symmetric_dose_cosine"] for row in selected])),
                "median_simplex_random_gain_ratio": float(np.median([row["simplex_random_gain_ratio"] for row in selected])),
                "median_operator_rank_5pct": float(np.median([row["operator_rank_5pct"] for row in selected])),
                "direction_operator_gate": int(passed / len(selected) >= args.min_direction_pass_rate),
            }
        )
    coverage_complete = len(group_rows) == args.expected_groups and all(row["n_rows"] == 16 for row in group_rows)
    n_direction_passes = sum(row["direction_operator_gate"] for row in summary_rows)
    decision = {
        "decision": (
            "stage40_bidirectional_typed_response_operator_validated"
            if coverage_complete and n_direction_passes == 2
            else "stage40_typed_response_operator_not_bidirectionally_validated"
            if coverage_complete
            else "stage40_typed_response_operator_partial_coverage"
        ),
        "coverage_complete": coverage_complete,
        "n_groups": len(group_rows),
        "n_rows": len(rows),
        "n_direction_gates_passed": n_direction_passes,
        "allowed_now": "Use the result to assess whether a multi-axis typed response operator is identifiable beyond scalar covectors.",
        "forbidden_now": "Do not claim active-set causal correction or broad checkpoint equivalence from response-operator estimation alone.",
    }
    if group_rows:
        _write_csv(output_dir / "stage40_typed_response_operator_groups.csv", group_rows)
    if summary_rows:
        _write_csv(output_dir / "stage40_typed_response_operator_summary.csv", summary_rows)
    (output_dir / "stage40_typed_response_operator_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
