#!/usr/bin/env python3
"""Analyze the four-arm ACL 2027 elicitation non-interference experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ARMS = (
    "action_only",
    "belief_report_same_context",
    "belief_report_separate_context",
    "neutral_report_same_context",
)
INVARIANT_FIELDS = (
    "model_revision",
    "world_semantics_sha256",
    "candidate_or_action_key_sha256",
    "renderer_version",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def validate_authorization(contract: Mapping[str, Any], results: Mapping[str, Any]) -> None:
    authorization = contract.get("authorization", {})
    if authorization.get("human_validation_gate_pass") is not True:
        raise ValueError("Contract human validation gate is not passed")
    if authorization.get("scoring_authorized") is not True:
        raise ValueError("Contract does not authorize scoring")
    if results.get("human_validation_gate_pass") is not True:
        raise ValueError("Results lack a passed human validation gate")
    if results.get("scoring_authorized") is not True:
        raise ValueError("Results are not scoring-authorized")
    if results.get("evidence_class") != "human_validated_natural_four_arm_result":
        raise ValueError("Unexpected evidence_class for Gate F")


def validate_rows(
    contract: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> dict[tuple[str, str, str], dict[str, dict[str, Mapping[str, Any]]]]:
    required = set(contract["required_row_fields"])
    grouped: dict[
        tuple[str, str, str], dict[str, dict[str, Mapping[str, Any]]]
    ] = defaultdict(lambda: defaultdict(dict))
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"rows[{index}] missing fields: {sorted(missing)}")
        arm = str(row["arm"])
        if arm not in ARMS:
            raise ValueError(f"rows[{index}] has unknown arm {arm!r}")
        if row["primary_success"] not in (0, 1, False, True):
            raise ValueError("primary_success must be binary")
        if row["human_gold_verified"] is not True:
            raise ValueError("Every row must have independently verified human gold")
        for field in (
            "world_semantics_sha256",
            "candidate_or_action_key_sha256",
            "prompt_sha256",
        ):
            value = str(row[field])
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError(f"rows[{index}].{field} is not a lowercase SHA-256")
        cell = (str(row["dataset_id"]), str(row["model_id"]), str(row["endpoint_id"]))
        world = str(row["world_id"])
        if arm in grouped[cell][world]:
            raise ValueError(f"Duplicate row for {cell}/{world}/{arm}")
        grouped[cell][world][arm] = row

    for cell, worlds in grouped.items():
        for world, arms in worlds.items():
            if set(arms) != set(ARMS):
                raise ValueError(f"Incomplete four-arm cell for {cell}/{world}")
            reference = arms[ARMS[0]]
            for arm, row in arms.items():
                for field in INVARIANT_FIELDS:
                    if row[field] != reference[field]:
                        raise ValueError(
                            f"Invariant {field} changed in {cell}/{world}/{arm}"
                        )
            prompt_hashes = {str(row["prompt_sha256"]) for row in arms.values()}
            if len(prompt_hashes) != len(ARMS):
                raise ValueError(f"Arm-specific prompt hashes collided for {cell}/{world}")
    return grouped


def paired_interval(
    differences: np.ndarray,
    seed: int,
    resamples: int,
    confidence: float,
) -> tuple[float, float]:
    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError("Need at least two paired world differences")
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(differences), size=(resamples, len(differences))
    )
    means = differences[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def comparison(
    worlds: Mapping[str, Mapping[str, Mapping[str, Any]]],
    treatment: str,
    reference: str,
    margin: float,
    seed: int,
    resamples: int,
    confidence: float,
) -> dict[str, Any]:
    differences = np.asarray(
        [
            float(arms[treatment]["primary_success"])
            - float(arms[reference]["primary_success"])
            for _, arms in sorted(worlds.items())
        ]
    )
    low, high = paired_interval(differences, seed, resamples, confidence)
    return {
        "treatment_arm": treatment,
        "reference_arm": reference,
        "n_worlds": len(differences),
        "risk_difference": float(differences.mean()),
        "world_cluster_bootstrap_interval": [low, high],
        "equivalence_margin": margin,
        "equivalent": bool(low > -margin and high < margin),
        "paired_differences": [float(value) for value in differences],
    }


def analyze(
    contract: Mapping[str, Any], results: Mapping[str, Any]
) -> dict[str, Any]:
    validate_authorization(contract, results)
    rows = results.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Results must contain non-empty rows")
    grouped = validate_rows(contract, rows)
    analysis = contract["analysis"]
    primary = contract["primary_comparison"]
    minimum = int(analysis["minimum_world_clusters_per_model_dataset_endpoint"])
    margin = float(primary["equivalence_margin_risk_difference"])
    confidence = float(primary["confidence_level"])
    seed = int(analysis["bootstrap_seed"])
    resamples = int(analysis["bootstrap_resamples"])
    cell_results = []
    for cell_index, (cell, worlds) in enumerate(sorted(grouped.items())):
        if len(worlds) < minimum:
            raise ValueError(
                f"Cell {cell} has {len(worlds)} worlds; minimum is {minimum}"
            )
        main = comparison(
            worlds,
            "belief_report_same_context",
            "action_only",
            margin,
            seed + 10 * cell_index,
            resamples,
            confidence,
        )
        neutral = comparison(
            worlds,
            "neutral_report_same_context",
            "action_only",
            margin,
            seed + 10 * cell_index + 1,
            resamples,
            confidence,
        )
        separated = comparison(
            worlds,
            "belief_report_separate_context",
            "action_only",
            margin,
            seed + 10 * cell_index + 2,
            resamples,
            confidence,
        )
        passed = bool(main["equivalent"] and neutral["equivalent"])
        cell_results.append(
            {
                "dataset_id": cell[0],
                "model_id": cell[1],
                "endpoint_id": cell[2],
                "primary": main,
                "neutral_control": neutral,
                "separated_context": separated,
                "gate_f_cell_pass": passed,
                "interpretation": (
                    "elicitation_non_interference_supported"
                    if passed
                    else "interface_conditional_intervention"
                ),
            }
        )
    all_pass = all(cell["gate_f_cell_pass"] for cell in cell_results)
    return {
        "artifact_type": "acl2027_gate_f_elicitation_verdict",
        "evidence_class": "human_validated_natural_four_arm_analysis",
        "claim_eligible": all_pass,
        "independent_unit": "world",
        "cells": cell_results,
        "gate_f_pass": all_pass,
        "interpretation": (
            "elicitation_non_interference_supported_for_all_named_cells"
            if all_pass
            else "at_least_one_cell_is_interface_conditional"
        ),
        "forbidden_claim_if_failed": "unelicited_belief_use_failure",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    contract = load_json(args.contract)
    results = load_json(args.results)
    expected_hash = str(results.get("contract_sha256", ""))
    if expected_hash != sha256(args.contract):
        raise ValueError("Results contract_sha256 does not match contract bytes")
    print(
        "Estimating paired report-first versus action-only risk differences; "
        "non-equivalence is classified as an interface intervention."
    )
    verdict = analyze(contract, results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"gate_f_pass": verdict["gate_f_pass"]}, indent=2))


if __name__ == "__main__":
    main()
