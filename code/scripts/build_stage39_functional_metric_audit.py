#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _rank(x), _rank(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _crossfit_mae(x: np.ndarray, y: np.ndarray, group_ids: list[str], folds: int = 5) -> float:
    fold_ids = np.array(
        [int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) % folds for value in group_ids]
    )
    predictions = np.zeros_like(y)
    for fold in range(folds):
        train = fold_ids != fold
        test = ~train
        design = np.column_stack([np.ones(train.sum()), x[train]])
        beta, *_ = np.linalg.lstsq(design, y[train], rcond=None)
        predictions[test] = beta[0] + beta[1] * x[test]
    return float(np.mean(np.abs(predictions - y)))


def _cluster_bootstrap_ci(
    rows: list[dict[str, Any]], predictor: str, samples: int, seed: int
) -> tuple[float, float, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
    keys = sorted(grouped)
    rng = np.random.default_rng(seed)
    observed = _spearman(
        np.array([row[predictor] for row in rows]),
        np.array([row["absolute_causal_error"] for row in rows]),
    )
    estimates = []
    for _ in range(samples):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        boot = [row for key in sampled for row in grouped[key]]
        estimates.append(
            _spearman(
                np.array([row[predictor] for row in boot]),
                np.array([row["absolute_causal_error"] for row in boot]),
            )
        )
    low, high = np.quantile(estimates, [0.025, 0.975])
    return observed, float(low), float(high)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-39 downstream functional prediction.")
    parser.add_argument("--covector-csvs", nargs="+", required=True)
    parser.add_argument("--causal-items", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--min-correlation-ci-low", type=float, default=0.2)
    parser.add_argument("--min-sign-accuracy", type=float, default=0.7)
    parser.add_argument(
        "--required-residual-space", default="applied_typed_projection"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    covectors = [row for path in args.covector_csvs for row in _read_csv(path)]
    residual_spaces = {row.get("residual_space", "") for row in covectors}
    if residual_spaces != {args.required_residual_space}:
        raise SystemExit(
            f"Stage-39 residual-space mismatch: expected {args.required_residual_space!r}, "
            f"found {sorted(residual_spaces)!r}."
        )
    causal = {
        (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"]): row
        for row in _read_csv(args.causal_items)
    }
    roles: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in covectors:
        key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
        roles[key][row["covector_role"]] = row

    item_rows: list[dict[str, Any]] = []
    for key, role_rows in sorted(roles.items()):
        if set(role_rows) != {"target", "wrong", "random"} or key not in causal:
            continue
        target = role_rows["target"]
        observed = causal[key]
        group_id = "__".join(key)
        for residual in ("raw", "aligned", "shuffled"):
            item_rows.append(
                {
                    "transport_direction": key[0],
                    "candidate_cell_id": key[1],
                    "layer": key[2],
                    "item_id": key[3],
                    "group_id": group_id,
                    "residual": residual,
                    "absolute_causal_error": float(observed[f"{residual}_causal_error"]),
                    "signed_causal_error": float(observed[f"{residual}_causal_signed_error"]),
                    "target_absolute_functional_residual": float(target[f"{residual}_absolute_functional_residual"]),
                    "target_signed_functional_residual": float(target[f"{residual}_functional_residual"]),
                    "wrong_absolute_functional_residual": float(role_rows["wrong"][f"{residual}_absolute_functional_residual"]),
                    "random_absolute_functional_residual": float(role_rows["random"][f"{residual}_absolute_functional_residual"]),
                    "euclidean_residual": float(target[f"{residual}_euclidean_residual"]),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for direction in sorted({row["transport_direction"] for row in item_rows}):
        rows = [row for row in item_rows if row["transport_direction"] == direction]
        predictors = (
            "target_absolute_functional_residual",
            "wrong_absolute_functional_residual",
            "random_absolute_functional_residual",
            "euclidean_residual",
        )
        stats = {}
        y = np.array([row["absolute_causal_error"] for row in rows])
        groups = [row["group_id"] for row in rows]
        for offset, predictor in enumerate(predictors):
            x = np.array([row[predictor] for row in rows])
            corr, low, high = _cluster_bootstrap_ci(
                rows, predictor, args.bootstrap_samples, 3901 + offset
            )
            stats[predictor] = {
                "correlation": corr,
                "ci_low": low,
                "ci_high": high,
                "crossfit_mae": _crossfit_mae(x, y, groups),
            }
        sign_accuracy = float(
            np.mean(
                [
                    np.sign(row["target_signed_functional_residual"])
                    == np.sign(row["signed_causal_error"])
                    for row in rows
                    if row["signed_causal_error"] != 0
                ]
            )
        )
        target = stats["target_absolute_functional_residual"]
        controls = [stats[name] for name in predictors[1:]]
        gate = int(
            target["ci_low"] > args.min_correlation_ci_low
            and target["crossfit_mae"] < min(value["crossfit_mae"] for value in controls)
            and sign_accuracy >= args.min_sign_accuracy
        )
        summary_rows.append(
            {
                "transport_direction": direction,
                "n_groups": len(set(groups)),
                "n_residual_rows": len(rows),
                "target_spearman": target["correlation"],
                "target_spearman_ci_low": target["ci_low"],
                "target_spearman_ci_high": target["ci_high"],
                "target_crossfit_mae": target["crossfit_mae"],
                "wrong_crossfit_mae": stats["wrong_absolute_functional_residual"]["crossfit_mae"],
                "random_crossfit_mae": stats["random_absolute_functional_residual"]["crossfit_mae"],
                "euclidean_crossfit_mae": stats["euclidean_residual"]["crossfit_mae"],
                "effect_sign_accuracy": sign_accuracy,
                "functional_predictor_gate": gate,
            }
        )
    coverage_complete = len(summary_rows) == 2 and all(row["n_groups"] == 60 for row in summary_rows)
    n_passed = sum(row["functional_predictor_gate"] for row in summary_rows)
    decision_name = (
        "stage39_bidirectional_functional_metric_validated"
        if coverage_complete and n_passed == 2
        else "stage39_functional_metric_not_bidirectionally_validated"
        if coverage_complete
        else "stage39_functional_metric_partial_coverage"
    )
    decision = {
        "decision": decision_name,
        "coverage_complete": coverage_complete,
        "n_item_groups": len(roles),
        "n_residual_rows": len(item_rows),
        "n_direction_gates_passed": n_passed,
        "residual_space": args.required_residual_space,
        "allowed_now": (
            "Proceed to the preregistered functional correction intervention."
            if coverage_complete and n_passed == 2
            else "Use the result as a bounded test of the local linear functional hypothesis."
        ),
        "forbidden_now": "Do not claim downstream-functional causal rescue unless Phase B intervention also passes.",
    }
    if item_rows:
        _write_csv(output_dir / "stage39_functional_metric_items.csv", item_rows)
    if summary_rows:
        _write_csv(output_dir / "stage39_functional_metric_summary.csv", summary_rows)
    (output_dir / "stage39_functional_metric_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
