#!/usr/bin/env python3
"""Audit Qwen3-0.6B topology geometry on the frozen Stage 58 worlds."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import build_coling_accuracy_source_identifiability as source_core
from build_coling_accuracy_source_identifiability_extension import cluster_rate_intervals
from build_stage58_independent_topology_audit import AXES, FAMILIES, LENGTHS, bootstrap
from build_stage60_independent_checkpoint_replication import (
    directional_rows,
    world_length_gammas,
    write_csv,
)
from build_stage62_qwen25_3b_scale_replication_audit import (
    FINITE_FIELDS,
    TOKEN_COUNT_FIELDS,
    file_hash,
    read_rows,
)


CONFIRMATORY_DIRECTIONS = {"description_order": 1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--qwen25-3b-reference", required=True)
    parser.add_argument("--source-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-worlds", type=int, default=40)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    score_path = Path(args.scores)
    reference_path = Path(args.reference)
    qwen25_3b_path = Path(args.qwen25_3b_reference)
    rows = read_rows(score_path)
    reference_rows = read_rows(reference_path)
    qwen25_3b_rows = read_rows(qwen25_3b_path)
    ids = [row["stimulus_id"] for row in rows]
    id_set = set(ids)
    reference_by_id = {row["stimulus_id"]: row for row in reference_rows}
    reference_ids = set(reference_by_id)
    qwen25_3b_ids = {row["stimulus_id"] for row in qwen25_3b_rows}

    gammas = world_length_gammas(rows)
    reference_gammas = world_length_gammas(reference_rows)
    qwen25_3b_gammas = world_length_gammas(qwen25_3b_rows)
    if set(gammas) != set(reference_gammas) or set(gammas) != set(qwen25_3b_gammas):
        raise ValueError("Qwen3, Qwen2.5-7B, and Qwen2.5-3B topology cells do not align")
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

    rng = np.random.default_rng(6302)
    matrix = directional_rows(
        values_by_axis,
        lengths_by_axis,
        CONFIRMATORY_DIRECTIONS,
        rng,
        args.bootstrap_samples,
        args.permutation_samples,
        "mean_joint_minus_average_single",
    )
    for row in matrix:
        axis = str(row["linguistic_axis"])
        if axis == "negation_evidential_wording":
            row["axis_role"] = "boundary_diagnostic"
            row["frozen_direction"] = 1
            row["length_direction_stable"] = int(
                float(row["mean_1024"]) > 0 and float(row["mean_2048"]) > 0
            )
        elif axis == "coreference_pronoun_ambiguity":
            row["axis_role"] = "descriptive"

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
        and len(qwen25_3b_rows) == expected_rows
        and duplicate_ids == 0
        and id_set == reference_ids
        and id_set == qwen25_3b_ids
        and len(worlds) == args.expected_worlds
        and len({row["parent_stimulus_id"] for row in rows}) == expected_parents
        and prompt_hash_mismatches == 0
        and nonfinite_values == 0
        and non_single_token_values == 0
        and source.get("decision") == "stage58_same_item_crossed_source_ready"
        and source.get("prior_latent_signature_overlap") == 0
    )
    description = next(
        row for row in matrix if row["linguistic_axis"] == "description_order"
    )
    passed = bool(description["axis_pass"])
    tier = "validated" if complete and passed else "failed" if complete else "incomplete"

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    matrix_path = output / "stage63_qwen3_06b_topology_matrix.csv"
    write_csv(matrix_path, matrix)

    # Added after inspecting the Qwen3 outcome. These exact-world contrasts are
    # descriptive only and cannot affect the frozen Stage 63 decision.
    paired_rng = np.random.default_rng(6303)
    paired_rows: list[dict[str, object]] = []
    comparisons = {
        "qwen25_7b_minus_qwen3_06b": reference_gammas,
        "qwen25_3b_minus_qwen3_06b": qwen25_3b_gammas,
    }
    for comparison, comparator in comparisons.items():
        for axis in AXES:
            length_values = {
                length: np.asarray(
                    [
                        comparator[(world, length, axis)]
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
                    "comparison": comparison,
                    "linguistic_axis": axis,
                    "analysis_role": "posthoc_descriptive",
                    "n_paired_worlds": len(values),
                    "mean_gamma_difference": float(values.mean()),
                    "bootstrap_ci_low": float(low),
                    "bootstrap_ci_high": float(high),
                    "mean_1024": float(length_values[1024].mean()),
                    "mean_2048": float(length_values[2048].mean()),
                }
            )
    paired_path = output / "stage63_paired_checkpoint_descriptive.csv"
    write_csv(paired_path, paired_rows)

    source_dataset = "stage63_qwen3_06b"
    source_core.CHECKPOINTS[source_dataset] = "Qwen3-0.6B"
    source_core.SCORING[source_dataset] = "single_token_logprob"
    annotated = [(row, source_core.classify(row)) for row in rows]
    source_summary = source_core.aggregate(source_dataset, annotated, seed=6304)
    source_intervals = cluster_rate_intervals(annotated, seed=6305)
    source_intervals["hidden_wrong_source_ci_low"] = source_summary[
        "cluster_bootstrap_ci_low"
    ]
    source_intervals["hidden_wrong_source_ci_high"] = source_summary[
        "cluster_bootstrap_ci_high"
    ]
    source_summary.update(source_intervals)
    source_summary["analysis_role"] = "posthoc_descriptive"
    source_summary["input_sha256"] = file_hash(score_path)
    source_path = output / "stage63_qwen3_source_identifiability_diagnostic.csv"
    source_core.write_csv(source_path, [source_summary])
    decision = {
        "decision": f"stage63_qwen3_06b_description_order_{tier}",
        "complete": complete,
        "n_score_rows": len(rows),
        "n_unique_stimulus_ids": len(id_set),
        "n_parent_groups": len({row["parent_stimulus_id"] for row in rows}),
        "n_independent_worlds": len(worlds),
        "description_order_pass": passed,
        "confirmatory_direction": CONFIRMATORY_DIRECTIONS,
        "boundary_diagnostic_axis": "negation_evidential_wording",
        "descriptive_axis": "coreference_pronoun_ambiguity",
        "duplicate_stimulus_ids": duplicate_ids,
        "prompt_hash_mismatches_vs_7b": prompt_hash_mismatches,
        "nonfinite_scored_values": nonfinite_values,
        "non_single_token_candidate_values": non_single_token_values,
        "source_diagnostic_valid": (
            int(source_summary["n_nonfinite_rows"]) == 0
            and int(source_summary["n_nonunique_candidate_rows"]) == 0
            and int(source_summary["n_nesting_violations"]) == 0
        ),
        "source_diagnostic": {
            "analysis_role": "posthoc_descriptive",
            "binary_correct_rate": source_summary["binary_correct_rate"],
            "typed_correct_rate": source_summary["typed_correct_rate"],
            "hidden_wrong_source_rate": source_summary["hidden_wrong_source_rate"],
            "hidden_wrong_source_ci_low": source_summary["cluster_bootstrap_ci_low"],
            "hidden_wrong_source_ci_high": source_summary["cluster_bootstrap_ci_high"],
            "tie_excluded_ci_low": source_summary[
                "tie_excluded_cluster_bootstrap_ci_low"
            ],
            "tie_excluded_ci_high": source_summary[
                "tie_excluded_cluster_bootstrap_ci_high"
            ],
        },
        "input_sha256": {
            "qwen3_06b_scores": file_hash(score_path),
            "qwen25_7b_reference": file_hash(reference_path),
            "qwen25_3b_reference": file_hash(qwen25_3b_path),
            "matrix": file_hash(matrix_path),
            "paired_descriptive": file_hash(paired_path),
            "source_diagnostic": file_hash(source_path),
        },
        "allowed_now": (
            "Report description-order transport only if its frozen gate passed; report all "
            "other axes as diagnostics."
        ),
        "forbidden_now": (
            "Do not claim Qwen3-wide or model-family generality, isolate generation from "
            "scale, or infer an internal causal source-selection mechanism."
        ),
    }
    decision_path = output / "stage63_qwen3_06b_generation_boundary_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

