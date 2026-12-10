#!/usr/bin/env python3
"""Fail-closed paired analysis of the ACL 2027 activation-patching smoke run.

Worlds, not directional rows, are the independent sampling units.  This
utility reports cluster-bootstrap intervals and an exact paired randomization
test against the mismatched-world donor control.  Exploratory smoke inputs can
never produce a Gate-C pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


DIRECTIONS = ("correct_to_hidden", "hidden_to_correct")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def keyed(rows: Sequence[Mapping[str, str]]) -> dict[tuple[str, str], Mapping[str, str]]:
    result: dict[tuple[str, str], Mapping[str, str]] = {}
    for row in rows:
        key = (row["world"], row["direction"])
        if key in result:
            raise ValueError(f"Duplicate paired key: {key}")
        result[key] = row
    return result


def validate_inputs(
    final_info: Mapping[str, Any],
    matched: Sequence[Mapping[str, str]],
    control: Sequence[Mapping[str, str]],
    identity: Sequence[Mapping[str, str]],
) -> list[str]:
    if final_info.get("claim_eligible") is not False:
        raise ValueError("Smoke final_info must remain claim_eligible=false")
    if final_info.get("evidence_class") != "real_data_exploratory_paired_patching":
        raise ValueError("Unexpected evidence_class")
    baseline = final_info.get("baseline_replay", {})
    self_patch = final_info.get("heldout_self_patch_identity", {})
    if baseline.get("gate_pass") is not True:
        raise ValueError("Baseline replay gate failed")
    if self_patch.get("gate_pass") is not True:
        raise ValueError("Self-patch identity gate failed")
    if any(int(row["winner_identity"]) != 1 for row in identity):
        raise ValueError("Self-patch changed a winner")
    if any(int(row["within_tolerance"]) != 1 for row in identity):
        raise ValueError("Self-patch exceeded the frozen tolerance")

    matched_by_key = keyed(matched)
    control_by_key = keyed(control)
    if set(matched_by_key) != set(control_by_key):
        raise ValueError("Matched and control rows do not share identical keys")
    worlds = sorted({world for world, _ in matched_by_key})
    expected = {(world, direction) for world in worlds for direction in DIRECTIONS}
    if set(matched_by_key) != expected:
        raise ValueError("Every world must have exactly both intervention directions")
    if len(identity) != 2 * len(worlds):
        raise ValueError("Self-patch coverage must be two recipient prompts per world")
    for row in matched:
        if row.get("split") != "test":
            raise ValueError("Matched rows must come only from the held-out test split")
        if int(row["layer"]) != int(final_info["selected_layer"]):
            raise ValueError("Matched row layer differs from frozen selected layer")
    for row in control:
        if row.get("donor_world") == row.get("world"):
            raise ValueError("Mismatched control donor must come from another world")
    return worlds


def world_differences(
    worlds: Sequence[str],
    matched_by_key: Mapping[tuple[str, str], Mapping[str, str]],
    control_by_key: Mapping[tuple[str, str], Mapping[str, str]],
    metric: str,
) -> np.ndarray:
    return np.asarray(
        [
            np.mean(
                [
                    float(matched_by_key[(world, direction)][metric])
                    - float(control_by_key[(world, direction)][metric])
                    for direction in DIRECTIONS
                ]
            )
            for world in worlds
        ],
        dtype=float,
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    seed: int,
    resamples: int,
    level: float = 0.95,
) -> tuple[float, float]:
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Need at least two world-level values")
    if resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - level
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def exact_sign_flip_p(values: np.ndarray) -> dict[str, float]:
    """Exact paired randomization p-values over world-level sign flips."""
    observed = float(values.mean())
    null = np.asarray(
        [
            float(np.mean(values * np.asarray(signs, dtype=float)))
            for signs in itertools.product((-1, 1), repeat=len(values))
        ]
    )
    eps = 1e-12
    return {
        "greater": float(np.mean(null >= observed - eps)),
        "two_sided": float(np.mean(np.abs(null) >= abs(observed) - eps)),
    }


def metric_summary(
    values: np.ndarray,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    low, high = bootstrap_mean_ci(values, seed, resamples)
    return {
        "matched_minus_mismatched_mean": float(values.mean()),
        "world_cluster_bootstrap_95_ci": [low, high],
        "exact_world_sign_flip_p": exact_sign_flip_p(values),
        "world_differences": [float(value) for value in values],
    }


def build_result(
    final_info_path: Path,
    matched_path: Path,
    control_path: Path,
    identity_path: Path,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    final_info = read_json(final_info_path)
    matched = read_csv(matched_path)
    control = read_csv(control_path)
    identity = read_csv(identity_path)
    worlds = validate_inputs(final_info, matched, control, identity)
    matched_by_key = keyed(matched)
    control_by_key = keyed(control)
    exact = world_differences(
        worlds, matched_by_key, control_by_key, "exact_transfer"
    )
    margin = world_differences(
        worlds, matched_by_key, control_by_key, "oriented_margin_delta"
    )
    exact_summary = metric_summary(exact, seed, resamples)
    margin_summary = metric_summary(margin, seed + 1, resamples)
    return {
        "artifact_type": "acl2027_exploratory_paired_patching_verdict",
        "evidence_class": "real_data_exploratory_paired_patching_analysis",
        "claim_eligible": False,
        "independent_unit": "world",
        "n_worlds": len(worlds),
        "directions": list(DIRECTIONS),
        "bootstrap": {"seed": seed, "resamples": resamples, "level": 0.95},
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in (
                ("final_info", final_info_path),
                ("heldout_matched", matched_path),
                ("mismatched_world_control", control_path),
                ("self_patch_identity", identity_path),
            )
        },
        "implementation_gates": {
            "baseline_replay": True,
            "self_patch_identity": True,
            "paired_control_coverage": True,
        },
        "exact_transfer": exact_summary,
        "oriented_margin": margin_summary,
        "verdict": {
            "directional_exact_transfer_signal": (
                exact_summary["matched_minus_mismatched_mean"] > 0
            ),
            "exact_transfer_ci_excludes_zero": (
                exact_summary["world_cluster_bootstrap_95_ci"][0] > 0
            ),
            "margin_advantage_ci_excludes_zero": (
                margin_summary["world_cluster_bootstrap_95_ci"][0] > 0
            ),
            "gate_c_pass": False,
            "status": "implementation_valid_exploratory_signal_not_powered",
            "reason": (
                "The code-level replay and identity gates pass, but only nine "
                "held-out worlds and one mismatched donor control are available. "
                "The result was not externally preregistered and cannot satisfy "
                "the powered exact-error, non-inferiority, and rewrite-transfer "
                "requirements of Gate C."
            ),
        },
        "claim_boundary": (
            "This artifact verifies corrected intervention semantics and quantifies "
            "an exploratory paired signal. It does not establish a stable basis, "
            "an error-complete mechanism, or a pretraining-origin claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--resamples", type=int, default=20000)
    args = parser.parse_args()
    print(
        "Testing held-out matched activation patches against paired "
        "mismatched-world controls at the world-cluster level."
    )
    result = build_result(
        args.run_dir / "final_info.json",
        args.run_dir / "heldout_bidirectional_patch.csv",
        args.run_dir / "mismatched_world_control.csv",
        args.run_dir / "heldout_self_patch_identity.csv",
        args.seed,
        args.resamples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["verdict"], indent=2, sort_keys=True))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
