#!/usr/bin/env python3
"""Prospective world-level power simulation for ACL 2027 Gate C.

The simulation is deliberately based on a minimally important effect and a
separate design alternative, not on the observed maximum from the nine-world
smoke run.  It plans only an inference-time frozen-checkpoint experiment and
does not authorize model scoring.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np


ERROR_VALUES = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])
ERROR_PROBABILITIES = np.asarray([0.025, 0.10, 0.50, 0.30, 0.075])
CORRECT_VALUES = np.asarray([-0.5, 0.0, 0.5])
CORRECT_PROBABILITIES = np.asarray([0.10, 0.80, 0.10])


def validate_distribution(values: np.ndarray, probabilities: np.ndarray) -> None:
    if values.ndim != 1 or probabilities.ndim != 1 or len(values) != len(probabilities):
        raise ValueError("Values and probabilities must be aligned one-dimensional arrays")
    if not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("Probabilities must sum to one")
    if np.any(probabilities < 0):
        raise ValueError("Probabilities must be non-negative")


def lower_bound(samples: np.ndarray, confidence: float) -> np.ndarray:
    """One-sided normal-approximation lower bound for planning simulation."""
    if samples.ndim != 2 or samples.shape[1] < 2:
        raise ValueError("samples must be simulations by at least two worlds")
    z = NormalDist().inv_cdf(confidence)
    return samples.mean(axis=1) - z * samples.std(axis=1, ddof=1) / np.sqrt(
        samples.shape[1]
    )


def simulate(
    candidate_n: Sequence[int],
    simulations: int,
    seed: int,
    target_joint_power: float,
    exact_transfer_mie: float,
    correct_noninferiority_margin: float,
) -> tuple[list[dict[str, Any]], int | None]:
    if simulations < 1000:
        raise ValueError("Use at least 1,000 simulations")
    if not 0 < target_joint_power < 1:
        raise ValueError("target_joint_power must be between zero and one")
    validate_distribution(ERROR_VALUES, ERROR_PROBABILITIES)
    validate_distribution(CORRECT_VALUES, CORRECT_PROBABILITIES)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    selected: int | None = None
    for n_worlds in candidate_n:
        if n_worlds < 2:
            raise ValueError("Every candidate test size must be at least two")
        exact = rng.choice(
            ERROR_VALUES,
            size=(simulations, n_worlds),
            p=ERROR_PROBABILITIES,
        )
        correct = rng.choice(
            CORRECT_VALUES,
            size=(simulations, n_worlds),
            p=CORRECT_PROBABILITIES,
        )
        exact_pass = lower_bound(exact, 0.95) > exact_transfer_mie
        correct_pass = (
            lower_bound(correct, 0.95) > -correct_noninferiority_margin
        )
        joint_power = float(np.mean(exact_pass & correct_pass))
        row = {
            "locked_test_worlds": int(n_worlds),
            "exact_transfer_power": float(np.mean(exact_pass)),
            "correct_noninferiority_power": float(np.mean(correct_pass)),
            "joint_power": joint_power,
        }
        rows.append(row)
        if selected is None and joint_power >= target_joint_power:
            selected = int(n_worlds)
    return rows, selected


def build_plan(
    simulations: int,
    seed: int,
    candidate_n: Sequence[int],
    target_joint_power: float,
) -> dict[str, Any]:
    exact_transfer_mie = 0.05
    correct_noninferiority_margin = 0.05
    rows, selected = simulate(
        candidate_n,
        simulations,
        seed,
        target_joint_power,
        exact_transfer_mie,
        correct_noninferiority_margin,
    )
    if selected is None:
        raise RuntimeError("No candidate test size reaches the target joint power")
    return {
        "artifact_type": "acl2027_gate_c_prospective_power_draft",
        "artifact_status": "locally_frozen_design_draft_not_preregistered",
        "evidence_class": "design_draft_no_execution",
        "claim_eligible": False,
        "scoring_authorized": False,
        "inference_only": True,
        "target_model_parameter_updates": {
            "pretraining": False,
            "continued_pretraining": False,
            "fine_tuning": False,
            "lora": False,
            "weight_editing": False,
        },
        "independent_unit": "world",
        "primary_success_rule": {
            "exact_error_lift": (
                "one-sided 95% lower confidence bound for matched-minus-"
                "mismatched exact-transfer lift exceeds 0.05"
            ),
            "correct_decision_noninferiority": (
                "one-sided 95% lower confidence bound for matched-minus-"
                "control correct-decision agreement exceeds -0.05"
            ),
            "joint_requirement": True,
        },
        "planning_assumptions": {
            "exact_transfer_minimally_important_effect": exact_transfer_mie,
            "exact_transfer_design_alternative_mean": float(
                np.dot(ERROR_VALUES, ERROR_PROBABILITIES)
            ),
            "exact_transfer_design_alternative_sd": float(
                np.sqrt(
                    np.dot(ERROR_VALUES**2, ERROR_PROBABILITIES)
                    - np.dot(ERROR_VALUES, ERROR_PROBABILITIES) ** 2
                )
            ),
            "exact_transfer_world_difference_support": ERROR_VALUES.tolist(),
            "exact_transfer_world_difference_probabilities": (
                ERROR_PROBABILITIES.tolist()
            ),
            "correct_noninferiority_margin": correct_noninferiority_margin,
            "correct_design_alternative_mean": float(
                np.dot(CORRECT_VALUES, CORRECT_PROBABILITIES)
            ),
            "correct_world_difference_support": CORRECT_VALUES.tolist(),
            "correct_world_difference_probabilities": (
                CORRECT_PROBABILITIES.tolist()
            ),
            "rationale": (
                "The 0.05 minimum and 0.15 design alternative are distinct. "
                "The alternative is slightly below the nine-world descriptive "
                "lift (0.1667), while its high-variance discrete distribution "
                "prevents treating that small smoke estimate as known truth."
            ),
        },
        "simulation": {
            "seed": seed,
            "simulations_per_candidate": simulations,
            "one_sided_confidence": 0.95,
            "target_joint_power": target_joint_power,
            "candidate_results": rows,
        },
        "selected_split_sizes": {
            "discovery_worlds": 120,
            "validation_worlds": 60,
            "locked_test_worlds": selected,
            "total_worlds": 120 + 60 + selected,
            "required_disjointness": ["world", "template_family", "lexicon_bank"],
        },
        "analysis_boundary": (
            "This simulation plans sample size only. The final analysis must use "
            "the frozen world-cluster bootstrap/randomization contract and may "
            "not replace genuine fresh-world scoring, Gate-B component freeze, "
            "or external timestamping."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--simulations", type=int, default=20000)
    parser.add_argument(
        "--candidate-worlds",
        type=int,
        nargs="+",
        default=[80, 100, 120, 140, 160, 180, 200],
    )
    parser.add_argument("--target-joint-power", type=float, default=0.80)
    args = parser.parse_args()
    print(
        "Prospectively powering the joint exact-error lift and correct-decision "
        "non-inferiority gate at the world level."
    )
    plan = build_plan(
        args.simulations,
        args.seed,
        args.candidate_worlds,
        args.target_joint_power,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(plan["selected_split_sizes"], indent=2, sort_keys=True))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
