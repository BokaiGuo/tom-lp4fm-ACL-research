#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stage41_isotropic_gain_audit import operator, read_csv  # noqa: E402


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap_low(values: np.ndarray, seed: int, samples: int) -> float:
    rng = np.random.default_rng(seed)
    means = [float(np.mean(values[rng.integers(0, len(values), len(values))])) for _ in range(samples)]
    return float(np.quantile(means, 0.025))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leave-one-item-out prediction audit for isotropic typed gain.")
    parser.add_argument("--response-csvs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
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
    instruct_direction = "base_basis_to_instruct"
    base_direction = "instruct_basis_to_base"
    keys = sorted(set(key[1:] for key in grouped if key[0] == instruct_direction) & set(key[1:] for key in grouped if key[0] == base_direction))
    matrices = {(direction,) + key: operator(grouped[(direction,) + key]) for direction in (instruct_direction, base_direction) for key in keys}
    identity = np.eye(3)
    cyclic = identity[:, [1, 2, 0]]
    item_rows: list[dict[str, Any]] = []
    for key in keys:
        cell, layer, item = key
        stratum = [candidate for candidate in keys if candidate[:2] == key[:2]]
        train = [candidate for candidate in stratum if candidate != key]
        instruct_train = [matrices[(instruct_direction,) + candidate] for candidate in train]
        base_train = [matrices[(base_direction,) + candidate] for candidate in train]
        gamma = sum(np.sum(left * right) for left, right in zip(instruct_train, base_train)) / sum(np.sum(right * right) for right in base_train)
        target = matrices[(instruct_direction,) + key]
        base = matrices[(base_direction,) + key]
        shuffled_key = stratum[(stratum.index(key) + 1) % len(stratum)]
        predictions = {
            "isotropic_gain": gamma * np.trace(base) / 3.0 * identity,
            "scaled_base_operator": gamma * base,
            "unscaled_base_operator": base,
            "item_shuffled_scaled_base": gamma * matrices[(base_direction,) + shuffled_key],
            "cyclic_wrong_axis": gamma * base @ cyclic,
            "train_mean_instruct": np.mean(instruct_train, axis=0),
        }
        row: dict[str, Any] = {"candidate_cell_id": cell, "layer": int(layer), "item_id": item, "crossfit_gamma": gamma}
        for name, prediction in predictions.items():
            row[f"{name}_relative_error"] = float(np.linalg.norm(target - prediction) / np.linalg.norm(target))
        item_rows.append(row)

    primary = np.array([row["isotropic_gain_relative_error"] for row in item_rows])
    summary: dict[str, Any] = {"n_heldout_items": len(item_rows), "median_isotropic_gain_relative_error": float(np.median(primary)), "mean_isotropic_gain_relative_error": float(np.mean(primary))}
    controls = ("unscaled_base_operator", "item_shuffled_scaled_base", "cyclic_wrong_axis")
    all_specific = True
    for index, name in enumerate(controls):
        control = np.array([row[f"{name}_relative_error"] for row in item_rows])
        improvement = control - primary
        summary[f"mean_{name}_relative_error"] = float(np.mean(control))
        summary[f"isotropic_gain_over_{name}_improvement"] = float(np.mean(improvement))
        summary[f"isotropic_gain_over_{name}_improvement_ci_low"] = paired_bootstrap_low(improvement, 4201 + index, args.bootstrap_samples)
        all_specific &= summary[f"isotropic_gain_over_{name}_improvement_ci_low"] > 0.0
    mean_baseline = np.array([row["train_mean_instruct_relative_error"] for row in item_rows])
    scaled_base = np.array([row["scaled_base_operator_relative_error"] for row in item_rows])
    summary["mean_train_mean_instruct_relative_error"] = float(np.mean(mean_baseline))
    summary["item_specific_base_operator_beats_train_mean_instruct"] = int(np.mean(scaled_base) < np.mean(mean_baseline))
    predictive_gate = len(item_rows) == 60 and np.median(primary) <= 0.15 and all_specific
    summary["predictive_isotropic_gain_gate"] = int(predictive_gate)
    decision = {
        "decision": "stage42_predictive_isotropic_gain_compression_validated" if predictive_gate else "stage42_predictive_isotropic_gain_compression_not_promoted",
        "n_heldout_items": len(item_rows),
        "predictive_gate": int(predictive_gate),
        "allowed_now": "Claim leave-one-item-out predictive compression by a stratum-level isotropic gain law if validated.",
        "forbidden_now": "Do not claim item-specific Base operators are necessary or that the law extends beyond the covered interface.",
    }
    write_csv(output_dir / "stage42_predictive_gain_items.csv", item_rows)
    write_csv(output_dir / "stage42_predictive_gain_summary.csv", [summary])
    (output_dir / "stage42_predictive_gain_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
