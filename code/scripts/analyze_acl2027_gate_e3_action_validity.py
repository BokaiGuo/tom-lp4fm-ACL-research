#!/usr/bin/env python3
"""Analyze held-out action validity for the ACL 2027 candidate-set audit.

The target checkpoints remain frozen.  This program fits only auxiliary
regularized logistic predictors on discovery rows, chooses regularization on
validation rows, and evaluates immutable predictions on a locked test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


SPLITS = ("discovery", "validation", "locked_test")
BASELINE_FEATURES = ("pairwise_margin", "answer_length", "candidate_frequency")
AUDIT_WINNERS = (
    "reality",
    "other_agent",
    "object_or_location",
    "other_licensed",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def validate_authorization(contract: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    authorization = contract.get("authorization", {})
    if authorization.get("human_validation_gate_pass") is not True:
        raise ValueError("Contract human validation gate is not passed")
    if authorization.get("scoring_authorized") is not True:
        raise ValueError("Contract does not authorize scoring")
    if result.get("human_validation_gate_pass") is not True:
        raise ValueError("Result lacks a passed human validation gate")
    if result.get("scoring_authorized") is not True:
        raise ValueError("Result is not scoring-authorized")
    if result.get("evidence_class") != "human_validated_natural_action_result":
        raise ValueError("Unexpected evidence_class for Gate E3")


def validate_rows(
    contract: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    required = set(contract["required_row_fields"])
    allowed_winners = set(contract["allowed_winner_types"])
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, str, str, str]] = set()
    split_axes: dict[str, dict[str, set[str]]] = {
        axis: {split: set() for split in SPLITS}
        for axis in contract["split_disjointness_axes"]
    }

    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"rows[{index}] missing fields: {sorted(missing)}")
        split = str(row["split"])
        if split not in SPLITS:
            raise ValueError(f"rows[{index}] has unknown split {split!r}")
        mapping = str(row["action_mapping_status"])
        if mapping not in {"mapped", "unmapped"}:
            raise ValueError("action_mapping_status must be mapped or unmapped")
        if str(row["W"]) not in allowed_winners:
            raise ValueError(f"rows[{index}] has unknown W type")
        if mapping == "mapped":
            if row["action_failure"] not in (0, 1, False, True):
                raise ValueError("Mapped action_failure must be binary")
            if row["human_gold_verified"] is not True:
                raise ValueError("Every mapped action must have verified human gold")
        elif row["action_failure"] is not None:
            raise ValueError("Unmapped action_failure must be null")
        for field in ("H",):
            if row[field] not in (0, 1, False, True):
                raise ValueError(f"{field} must be binary")
        for field in BASELINE_FEATURES + ("V",):
            value = float(row[field])
            if not math.isfinite(value):
                raise ValueError(f"rows[{index}].{field} must be finite")
        for field in ("world_semantics_sha256", "action_key_sha256", "prompt_sha256"):
            if not _is_sha256(row[field]):
                raise ValueError(f"rows[{index}].{field} must be a lowercase SHA-256")
        key = (
            str(row["dataset_id"]),
            str(row["model_id"]),
            str(row["endpoint_id"]),
            split,
            str(row["world_id"]),
        )
        if key in seen:
            raise ValueError(f"Duplicate world row: {key}")
        seen.add(key)
        cell = key[:3]
        grouped[cell].append(row)
        for axis in split_axes:
            split_axes[axis][split].add(str(row[axis]))

    for axis, values in split_axes.items():
        for left_index, left in enumerate(SPLITS):
            for right in SPLITS[left_index + 1 :]:
                overlap = values[left] & values[right]
                if overlap:
                    raise ValueError(
                        f"Split leakage on {axis} between {left} and {right}: "
                        f"{sorted(overlap)[:5]}"
                    )
    for cell, cell_rows in grouped.items():
        present = {str(row["split"]) for row in cell_rows}
        if present != set(SPLITS):
            raise ValueError(f"Cell {cell} does not contain all three splits")
        revisions = {str(row["model_revision"]) for row in cell_rows}
        renderers = {str(row["renderer_version"]) for row in cell_rows}
        if len(revisions) != 1 or len(renderers) != 1:
            raise ValueError(f"Cell {cell} changes model revision or renderer")
    return grouped


def _matrix(rows: Sequence[Mapping[str, Any]], augmented: bool) -> np.ndarray:
    values: list[list[float]] = []
    for row in rows:
        features = [float(row[name]) for name in BASELINE_FEATURES]
        if augmented:
            features.extend([float(row["H"]), float(row["V"])])
            features.extend(float(str(row["W"]) == winner) for winner in AUDIT_WINNERS)
        values.append(features)
    return np.asarray(values, dtype=float)


def _labels(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([int(row["action_failure"]) for row in rows], dtype=int)


def _fit_for_c(
    discovery: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    c_value: float,
    augmented: bool,
    seed: int,
) -> tuple[float, StandardScaler, LogisticRegression]:
    x_discovery = _matrix(discovery, augmented)
    y_discovery = _labels(discovery)
    if len(np.unique(y_discovery)) != 2:
        raise ValueError("Discovery split must contain both action outcomes")
    scaler = StandardScaler().fit(x_discovery)
    model = LogisticRegression(
        C=float(c_value),
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    ).fit(scaler.transform(x_discovery), y_discovery)
    probabilities = model.predict_proba(scaler.transform(_matrix(validation, augmented)))[:, 1]
    score = float(log_loss(_labels(validation), probabilities, labels=[0, 1]))
    return score, scaler, model


def _select_model(
    discovery: Sequence[Mapping[str, Any]],
    validation: Sequence[Mapping[str, Any]],
    c_grid: Sequence[float],
    augmented: bool,
    seed: int,
) -> tuple[float, StandardScaler, LogisticRegression, list[dict[str, float]]]:
    if len(np.unique(_labels(validation))) != 2:
        raise ValueError("Validation split must contain both action outcomes")
    candidates = []
    fitted: dict[float, tuple[StandardScaler, LogisticRegression]] = {}
    for c_value in sorted(float(value) for value in c_grid):
        score, scaler, model = _fit_for_c(
            discovery, validation, c_value, augmented, seed
        )
        candidates.append({"C": c_value, "validation_log_loss": score})
        fitted[c_value] = (scaler, model)
    selected = min(candidates, key=lambda item: (item["validation_log_loss"], item["C"]))
    scaler, model = fitted[selected["C"]]
    return selected["C"], scaler, model, candidates


def _point_metrics(
    labels: np.ndarray,
    baseline_prob: np.ndarray,
    augmented_prob: np.ndarray,
    budget_fraction: float,
) -> tuple[float, float]:
    eps = np.finfo(float).eps
    baseline_prob = np.clip(baseline_prob, eps, 1.0 - eps)
    augmented_prob = np.clip(augmented_prob, eps, 1.0 - eps)
    baseline_loss = -(labels * np.log(baseline_prob) + (1 - labels) * np.log(1 - baseline_prob))
    augmented_loss = -(labels * np.log(augmented_prob) + (1 - labels) * np.log(1 - augmented_prob))
    log_loss_improvement = float(np.mean(baseline_loss - augmented_loss))
    failure_count = int(labels.sum())
    if failure_count == 0:
        raise ValueError("Locked test contains no action failures")
    budget = max(1, int(math.ceil(len(labels) * budget_fraction)))
    baseline_order = np.argsort(-baseline_prob, kind="stable")[:budget]
    augmented_order = np.argsort(-augmented_prob, kind="stable")[:budget]
    baseline_recall = float(labels[baseline_order].sum() / failure_count)
    augmented_recall = float(labels[augmented_order].sum() / failure_count)
    return log_loss_improvement, augmented_recall - baseline_recall


def _bootstrap_intervals(
    labels: np.ndarray,
    baseline_prob: np.ndarray,
    augmented_prob: np.ndarray,
    budget_fraction: float,
    seed: int,
    resamples: int,
    confidence: float,
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    log_improvements: list[float] = []
    recall_gains: list[float] = []
    attempts = 0
    max_attempts = max(resamples * 10, 1000)
    while len(log_improvements) < resamples and attempts < max_attempts:
        attempts += 1
        indices = rng.integers(0, len(labels), size=len(labels))
        sample_labels = labels[indices]
        if int(sample_labels.sum()) == 0:
            continue
        improvement, recall_gain = _point_metrics(
            sample_labels,
            baseline_prob[indices],
            augmented_prob[indices],
            budget_fraction,
        )
        log_improvements.append(improvement)
        recall_gains.append(recall_gain)
    if len(log_improvements) != resamples:
        raise ValueError("Could not obtain enough valid world bootstrap samples")
    alpha = 1.0 - confidence
    quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    return (
        [float(value) for value in np.quantile(log_improvements, quantiles)],
        [float(value) for value in np.quantile(recall_gains, quantiles)],
    )


def analyze(contract: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    validate_authorization(contract, result)
    rows = result.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Result rows must be non-empty")
    grouped = validate_rows(contract, rows)
    thresholds = contract["thresholds"]
    c_grid = contract["modeling"]["regularization_grid_C"]
    cell_results: list[dict[str, Any]] = []

    for cell_index, (cell, all_rows) in enumerate(sorted(grouped.items())):
        total_count = len(all_rows)
        mapped_rows = [row for row in all_rows if row["action_mapping_status"] == "mapped"]
        mapping_coverage = len(mapped_rows) / total_count
        by_split = {
            split: [row for row in mapped_rows if row["split"] == split]
            for split in SPLITS
        }
        locked_total = sum(1 for row in all_rows if row["split"] == "locked_test")
        locked_coverage = len(by_split["locked_test"]) / locked_total
        minimum = int(thresholds["minimum_locked_test_worlds_per_cell"])
        if len(by_split["locked_test"]) < minimum:
            raise ValueError(
                f"Cell {cell} has {len(by_split['locked_test'])} mapped locked worlds; "
                f"minimum is {minimum}"
            )
        baseline_c, baseline_scaler, baseline_model, baseline_search = _select_model(
            by_split["discovery"],
            by_split["validation"],
            c_grid,
            False,
            int(thresholds["bootstrap_seed"]) + cell_index * 100,
        )
        augmented_c, augmented_scaler, augmented_model, augmented_search = _select_model(
            by_split["discovery"],
            by_split["validation"],
            c_grid,
            True,
            int(thresholds["bootstrap_seed"]) + cell_index * 100 + 1,
        )
        locked = by_split["locked_test"]
        labels = _labels(locked)
        baseline_prob = baseline_model.predict_proba(
            baseline_scaler.transform(_matrix(locked, False))
        )[:, 1]
        augmented_prob = augmented_model.predict_proba(
            augmented_scaler.transform(_matrix(locked, True))
        )[:, 1]
        point_log, point_recall = _point_metrics(
            labels,
            baseline_prob,
            augmented_prob,
            float(thresholds["review_budget_fraction"]),
        )
        log_interval, recall_interval = _bootstrap_intervals(
            labels,
            baseline_prob,
            augmented_prob,
            float(thresholds["review_budget_fraction"]),
            int(thresholds["bootstrap_seed"]) + cell_index * 1000,
            int(thresholds["bootstrap_resamples"]),
            float(thresholds["confidence_level"]),
        )
        coverage_pass = bool(
            mapping_coverage >= float(thresholds["action_mapping_coverage_min"])
            and locked_coverage >= float(thresholds["action_mapping_coverage_min"])
        )
        prediction_pass = bool(
            point_log >= float(thresholds["incremental_log_loss_improvement_min"])
            and log_interval[0]
            > float(thresholds["incremental_log_loss_ci_low_must_exceed"])
        )
        screening_pass = bool(
            point_recall >= float(thresholds["screening_recall_gain_min"])
            and recall_interval[0]
            > float(thresholds["screening_recall_gain_ci_low_must_exceed"])
        )
        cell_pass = bool(coverage_pass and prediction_pass and screening_pass)
        cell_results.append(
            {
                "dataset_id": cell[0],
                "model_id": cell[1],
                "endpoint_id": cell[2],
                "mapping_coverage": mapping_coverage,
                "locked_test_mapping_coverage": locked_coverage,
                "mapped_counts": {split: len(by_split[split]) for split in SPLITS},
                "selected_C": {
                    "baseline": baseline_c,
                    "audit_augmented": augmented_c,
                },
                "validation_search": {
                    "baseline": baseline_search,
                    "audit_augmented": augmented_search,
                },
                "locked_test": {
                    "incremental_log_loss_improvement": point_log,
                    "incremental_log_loss_improvement_interval": log_interval,
                    "review_budget_fraction": float(thresholds["review_budget_fraction"]),
                    "screening_failure_recall_gain": point_recall,
                    "screening_failure_recall_gain_interval": recall_interval,
                },
                "coverage_pass": coverage_pass,
                "incremental_prediction_pass": prediction_pass,
                "screening_utility_pass": screening_pass,
                "gate_e3_cell_pass": cell_pass,
            }
        )
    all_pass = all(cell["gate_e3_cell_pass"] for cell in cell_results)
    return {
        "artifact_type": "acl2027_gate_e3_action_validity_verdict",
        "evidence_class": "human_validated_action_validity_analysis",
        "claim_eligible": all_pass,
        "target_model_parameters_updated": False,
        "independent_unit": "world",
        "gate_e3_pass": all_pass,
        "cells": cell_results,
        "interpretation": (
            "audit_adds_heldout_action_prediction_and_screening_utility"
            if all_pass
            else "action_validity_gate_failed_or_inconclusive"
        ),
        "forbidden_claim_if_failed": "candidate_set_audit_predicts_independent_action_failure",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    contract = load_json(args.contract)
    result = load_json(args.results)
    if str(result.get("contract_sha256", "")) != sha256(args.contract):
        raise ValueError("Result contract_sha256 does not match contract bytes")
    verdict = analyze(contract, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"gate_e3_pass": verdict["gate_e3_pass"]}, indent=2))


if __name__ == "__main__":
    main()
