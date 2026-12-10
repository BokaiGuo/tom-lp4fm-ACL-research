#!/usr/bin/env python3
"""Audit scale and variance-shrinkage explanations for Stage-52 residuals.

This is an exploratory reviewer-attack diagnostic. It never emits a
claim-eligible verdict: the current Stage-52 scores were not frozen for this
analysis and the split is intended for diagnosis only.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _effects(rows: list[dict[str, str]]) -> dict[tuple[str, str, int, str], float]:
    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, str, int, str], float] = {}
    for group in parents.values():
        arms = {row["linguistic_arm"]: row for row in group}
        if "affirmative_direct" not in arms or "negated_exclusion" not in arms:
            continue
        base = group[0]
        key = (
            base["crossed_item_id"],
            base["stage52_story_form"],
            int(base["context_target_tokens"]),
            base["pressure_type"],
        )
        deltas[key] = float(arms["negated_exclusion"]["binding_margin"]) - float(
            arms["affirmative_direct"]["binding_margin"]
        )
    return deltas


def _rows_by_predicate(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    delta = _effects(rows)
    items = sorted({item for item, _, _, _ in delta})
    result: dict[str, dict[str, float]] = {}
    for predicate in ("reportative", "factive"):
        values: dict[str, float] = {}
        for item in items:
            try:
                active = np.mean([delta[(item, "active_unembedded", length, "role_decoy")] for length in (1024, 2048)])
                voice = np.mean([delta[(item, "passive_unembedded", length, "role_decoy")] for length in (1024, 2048)])
                local = np.mean([delta[(item, f"local_{predicate}", length, "role_decoy")] for length in (1024, 2048)])
                compound = np.mean([delta[(item, f"passive_local_{predicate}", length, "role_decoy")] for length in (1024, 2048)])
            except KeyError:
                continue
            values[item] = json.dumps({"y": compound, "additive": voice + local - active, "average": 0.5 * (voice + local), "weakest": min(voice, local)})
        result[predicate] = {item: json.loads(value) for item, value in values.items()}
    return result


def _fit_lambda(x: np.ndarray, y: np.ndarray) -> float:
    denom = float(np.dot(x, x))
    return float(np.dot(x, y) / denom) if denom else 0.0


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    centered_y = y - y.mean()
    centered_p = pred - pred.mean()
    corr = float(np.dot(centered_y, centered_p) / (np.linalg.norm(centered_y) * np.linalg.norm(centered_p))) if np.linalg.norm(centered_y) and np.linalg.norm(centered_p) else 0.0
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err * err))), "mean_signed_error": float(np.mean(err)), "rank_corr_proxy": corr}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.scores).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_predicate = _rows_by_predicate(rows)
    report: dict[str, object] = {
        "claim_eligible": False,
        "evidence_class": "real_data_exploratory_scale_shrinkage_audit",
        "scores": str(Path(args.scores)),
        "split_rule": "sorted crossed items; even indices discovery, odd indices heldout",
        "predicates": {},
    }
    for predicate, cells in by_predicate.items():
        items = sorted(cells)
        discovery = np.asarray([i for n, i in enumerate(items) if n % 2 == 0])
        heldout = np.asarray([i for n, i in enumerate(items) if n % 2 == 1])
        if len(discovery) < 2 or len(heldout) < 2:
            continue
        x_d = np.asarray([cells[i]["additive"] for i in discovery], dtype=float)
        y_d = np.asarray([cells[i]["y"] for i in discovery], dtype=float)
        x_t = np.asarray([cells[i]["additive"] for i in heldout], dtype=float)
        y_t = np.asarray([cells[i]["y"] for i in heldout], dtype=float)
        lam = _fit_lambda(x_d, y_d)
        pred = {
            "additive": x_t,
            "lambda_additive": lam * x_t,
            "average": np.asarray([cells[i]["average"] for i in heldout], dtype=float),
            "weakest": np.asarray([cells[i]["weakest"] for i in heldout], dtype=float),
        }
        metrics = {name: _metrics(y_t, value) for name, value in pred.items()}
        best = min(metrics, key=lambda name: metrics[name]["mae"])
        report["predicates"][predicate] = {
            "n_discovery": len(discovery),
            "n_heldout": len(heldout),
            "lambda_fit_on_discovery": lam,
            "heldout_metrics": metrics,
            "heldout_mae_winner": best,
            "interpretation": "MAE superiority is not structural evidence; inspect signed error and calibration after a preregistered cross-fitted test.",
        }
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
