#!/usr/bin/env python3
"""Audit multi-token Base geometry and paired Instruct/Base differences."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from build_stage58_independent_topology_audit import AXES, LENGTHS
from build_stage60_independent_checkpoint_replication import (
    directional_rows,
    file_hash,
    read_rows,
    tier,
    world_length_gammas,
    write_csv,
)


BASE_DIRECTIONS = {"description_order": 1}
PAIRED_DIRECTIONS = {
    "description_order": 1,
    "negation_evidential_wording": 1,
}


def validate_rows(rows: list[dict[str, str]]) -> dict[str, int]:
    score_fields = (
        "belief_logprob",
        "reality_logprob",
        "other_agent_logprob",
        "object_distractor_logprob",
        "binding_margin",
    )
    answer_fields = (
        "belief_answer",
        "reality_answer",
        "other_agent_answer",
        "distractor_answer",
    )
    token_fields = (
        "belief_answer_token_count",
        "reality_answer_token_count",
        "other_agent_answer_token_count",
        "distractor_answer_token_count",
    )
    return {
        "nonfinite_rows": sum(
            any(not math.isfinite(float(row[field])) for field in score_fields)
            for row in rows
        ),
        "nonunique_candidate_rows": sum(
            len({row[field] for field in answer_fields}) != 4 for row in rows
        ),
        "non_two_token_rows": sum(
            any(int(row[field]) != 2 for field in token_fields) for row in rows
        ),
        "wrong_score_type_rows": sum(
            row.get("sequence_score_type") != "summed_autoregressive_logprob"
            for row in rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruct", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    instruct_path, base_path = Path(args.instruct), Path(args.base)
    instruct_rows, base_rows = read_rows(instruct_path), read_rows(base_path)
    instruct_ids = {row["stimulus_id"] for row in instruct_rows}
    base_ids = {row["stimulus_id"] for row in base_rows}
    if instruct_ids != base_ids:
        raise ValueError("Instruct and Base multi-token stimulus IDs do not align")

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

    rng = np.random.default_rng(6102)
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
    base_output = output / "stage61_base_multitoken_topology_matrix.csv"
    paired_output = output / "stage61_multitoken_paired_checkpoint_contrast.csv"
    write_csv(base_output, base_matrix)
    write_csv(paired_output, paired_matrix)

    manifest = json.loads(Path(args.manifest_decision).read_text(encoding="utf-8"))
    instruct_validity = validate_rows(instruct_rows)
    base_validity = validate_rows(base_rows)
    complete = (
        len(instruct_rows) == 720
        and len(base_rows) == 720
        and len(instruct_ids) == 720
        and len(base_ids) == 720
        and len(worlds) == 20
        and len({row["parent_stimulus_id"] for row in instruct_rows}) == 120
        and len({row["parent_stimulus_id"] for row in base_rows}) == 120
        and not any(instruct_validity.values())
        and not any(base_validity.values())
        and manifest.get("decision") == "multitoken_manifest_ready"
        and manifest.get("n_failures") == 0
    )
    base_passed = sum(
        int(row["axis_pass"])
        for row in base_matrix
        if row["linguistic_axis"] in BASE_DIRECTIONS
    )
    paired_passed = sum(
        int(row["axis_pass"])
        for row in paired_matrix
        if row["linguistic_axis"] in PAIRED_DIRECTIONS
    )
    base_tier = (
        ("validated" if base_passed == len(BASE_DIRECTIONS) else "failed")
        if complete
        else "incomplete"
    )
    paired_tier = tier(paired_passed, len(PAIRED_DIRECTIONS)) if complete else "incomplete"
    decision = {
        "decision": f"stage61_base_{base_tier}_paired_{paired_tier}",
        "complete": complete,
        "n_rows_per_checkpoint": len(base_rows),
        "n_independent_worlds": len(worlds),
        "base_confirmatory_axes_passed": base_passed,
        "base_confirmatory_axes_required": len(BASE_DIRECTIONS),
        "paired_axes_passed": paired_passed,
        "paired_axes_required": len(PAIRED_DIRECTIONS),
        "base_frozen_directions": BASE_DIRECTIONS,
        "paired_frozen_directions": PAIRED_DIRECTIONS,
        "instruct_validity": instruct_validity,
        "base_validity": base_validity,
        "input_sha256": {
            "instruct": file_hash(instruct_path),
            "base": file_hash(base_path),
        },
        "allowed_now": (
            "Report only the multi-token Base effect and paired checkpoint differences that pass."
        ),
        "forbidden_now": (
            "Do not infer a causal effect of instruction tuning, model-family transfer, or "
            "robustness of axes that were designated descriptive."
        ),
    }
    (output / "stage61_multitoken_checkpoint_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
