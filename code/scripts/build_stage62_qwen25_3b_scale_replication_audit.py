#!/usr/bin/env python3
"""Audit the frozen Qwen2.5-3B scale replication on Stage 58 worlds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from build_stage58_independent_topology_audit import AXES, FAMILIES, LENGTHS, bootstrap
from build_stage60_independent_checkpoint_replication import (
    directional_rows,
    world_length_gammas,
    write_csv,
)


CONFIRMATORY_DIRECTIONS = {
    "description_order": 1,
    "negation_evidential_wording": 1,
}
TOKEN_COUNT_FIELDS = (
    "belief_answer_token_count",
    "reality_answer_token_count",
    "foil_answer_token_count",
    "other_agent_answer_token_count",
    "object_distractor_answer_token_count",
    "instruction_target_answer_token_count",
)
FINITE_FIELDS = (
    "belief_logprob",
    "reality_logprob",
    "foil_logprob",
    "instruction_target_logprob",
    "queried_belief_logprob",
    "other_agent_logprob",
    "object_distractor_logprob",
    "binding_margin",
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-worlds", type=int, default=40)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    score_path = Path(args.scores)
    reference_path = Path(args.reference)
    rows = read_rows(score_path)
    reference_rows = read_rows(reference_path)
    ids = [row["stimulus_id"] for row in rows]
    reference_by_id = {row["stimulus_id"]: row for row in reference_rows}
    id_set = set(ids)
    reference_ids = set(reference_by_id)

    gammas = world_length_gammas(rows)
    reference_gammas = world_length_gammas(reference_rows)
    if set(gammas) != set(reference_gammas):
        raise ValueError("3B and 7B world-length-axis cells do not align")
    worlds = sorted({key[0] for key in gammas})
    values_by_axis: dict[str, np.ndarray] = {}
    lengths_by_axis: dict[str, dict[int, np.ndarray]] = {}
    for axis in AXES:
        lengths_by_axis[axis] = {
            length: np.asarray([gammas[(world, length, axis)] for world in worlds])
            for length in LENGTHS
        }
        values_by_axis[axis] = np.mean(
            np.stack([lengths_by_axis[axis][length] for length in LENGTHS]), axis=0
        )

    rng = np.random.default_rng(6202)
    matrix = directional_rows(
        values_by_axis,
        lengths_by_axis,
        CONFIRMATORY_DIRECTIONS,
        rng,
        args.bootstrap_samples,
        args.permutation_samples,
        "mean_joint_minus_average_single",
    )

    duplicate_ids = len(ids) - len(id_set)
    prompt_hash_mismatches = sum(
        1
        for row in rows
        if row["stimulus_id"] in reference_by_id
        and row["prompt_sha256"] != reference_by_id[row["stimulus_id"]]["prompt_sha256"]
    )
    nonfinite_values = sum(
        1
        for row in rows
        for field in FINITE_FIELDS
        if not math.isfinite(float(row[field]))
    )
    non_single_token_values = sum(
        1
        for row in rows
        for field in TOKEN_COUNT_FIELDS
        if int(row[field]) != 1
    )
    source = json.loads(Path(args.source_decision).read_text(encoding="utf-8"))
    expected_parents = args.expected_worlds * len(FAMILIES) * len(LENGTHS)
    expected_rows = expected_parents * 11
    complete = (
        len(rows) == expected_rows
        and len(reference_rows) == expected_rows
        and duplicate_ids == 0
        and id_set == reference_ids
        and len(worlds) == args.expected_worlds
        and len({row["parent_stimulus_id"] for row in rows}) == expected_parents
        and prompt_hash_mismatches == 0
        and nonfinite_values == 0
        and non_single_token_values == 0
        and source.get("decision") == "stage58_same_item_crossed_source_ready"
        and source.get("prior_latent_signature_overlap") == 0
    )
    passed = sum(
        int(row["axis_pass"])
        for row in matrix
        if row["linguistic_axis"] in CONFIRMATORY_DIRECTIONS
    )
    tier = {2: "validated", 1: "partial", 0: "failed"}[passed]
    if not complete:
        tier = "incomplete"

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    matrix_path = output / "stage62_qwen25_3b_topology_matrix.csv"
    write_csv(matrix_path, matrix)

    # This paired attenuation summary was added after the 3B outcome was known.
    # It is descriptive only and cannot affect the frozen replication tier.
    paired_rng = np.random.default_rng(6203)
    paired_rows: list[dict[str, object]] = []
    for axis in AXES:
        length_values = {
            length: np.asarray(
                [
                    reference_gammas[(world, length, axis)]
                    - gammas[(world, length, axis)]
                    for world in worlds
                ]
            )
            for length in LENGTHS
        }
        values = np.mean(
            np.stack([length_values[length] for length in LENGTHS]), axis=0
        )
        low, high = np.quantile(
            bootstrap(values, paired_rng, args.bootstrap_samples), [0.025, 0.975]
        )
        paired_rows.append(
            {
                "linguistic_axis": axis,
                "analysis_role": "exploratory_descriptive",
                "n_paired_worlds": len(values),
                "mean_gamma_7b_minus_3b": float(values.mean()),
                "bootstrap_ci_low": float(low),
                "bootstrap_ci_high": float(high),
                "mean_1024": float(length_values[1024].mean()),
                "mean_2048": float(length_values[2048].mean()),
            }
        )
    paired_path = output / "stage62_paired_7b_minus_3b_descriptive.csv"
    write_csv(paired_path, paired_rows)
    decision = {
        "decision": f"stage62_qwen25_3b_scale_replication_{tier}",
        "complete": complete,
        "n_score_rows": len(rows),
        "n_unique_stimulus_ids": len(id_set),
        "n_parent_groups": len({row["parent_stimulus_id"] for row in rows}),
        "n_independent_worlds": len(worlds),
        "confirmatory_axes_passed": passed,
        "confirmatory_axes_required": len(CONFIRMATORY_DIRECTIONS),
        "confirmatory_directions": CONFIRMATORY_DIRECTIONS,
        "descriptive_axis": "coreference_pronoun_ambiguity",
        "duplicate_stimulus_ids": duplicate_ids,
        "prompt_hash_mismatches_vs_7b": prompt_hash_mismatches,
        "nonfinite_scored_values": nonfinite_values,
        "non_single_token_candidate_values": non_single_token_values,
        "multiplicity_control": "Holm correction over two directional world sign-flip tests",
        "input_sha256": {
            "qwen25_3b_scores": file_hash(score_path),
            "qwen25_7b_reference": file_hash(reference_path),
            "matrix": file_hash(matrix_path),
            "paired_descriptive": file_hash(paired_path),
        },
        "allowed_now": (
            "Report only the independently passed effects as within-Qwen2.5 scale transport."
        ),
        "forbidden_now": (
            "Do not claim model-family transfer, a causal parameter-count effect, human "
            "psycholinguistic universality, or an internal causal source-selection mechanism."
        ),
    }
    decision_path = output / "stage62_qwen25_3b_scale_replication_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

