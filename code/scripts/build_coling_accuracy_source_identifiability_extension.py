#!/usr/bin/env python3
"""Extend the frozen accuracy/source audit to Stage 60--62 score files."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import build_coling_accuracy_source_identifiability as core


ADDED_DATASETS = (
    "stage60_independent_base",
    "multitoken_independent_base",
    "stage62_independent_3b_instruct",
)


def cluster_rate_intervals(
    annotated: list[tuple[dict[str, str], dict[str, object]]],
    seed: int,
    n_resamples: int = 10_000,
) -> dict[str, float]:
    by_world: dict[str, list[tuple[dict[str, str], dict[str, object]]]] = {}
    for pair in annotated:
        by_world.setdefault(pair[0]["crossed_item_id"], []).append(pair)
    worlds = sorted(by_world)
    counts = np.asarray(
        [
            [
                len(by_world[world]),
                sum(int(metrics["binary_correct"]) for _, metrics in by_world[world]),
                sum(int(metrics["typed_correct"]) for _, metrics in by_world[world]),
                sum(
                    int(metrics["hidden_wrong_source"])
                    for _, metrics in by_world[world]
                ),
            ]
            for world in worlds
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(worlds), size=(n_resamples, len(worlds)))
    sampled = counts[indices].sum(axis=1)
    total = sampled[:, 0]
    binary = sampled[:, 1] / total
    typed = sampled[:, 2] / total
    hidden = sampled[:, 3] / total
    conditional = np.divide(
        sampled[:, 3],
        sampled[:, 1],
        out=np.full(n_resamples, np.nan),
        where=sampled[:, 1] != 0,
    )

    def bounds(values: np.ndarray) -> tuple[float, float]:
        low, high = np.nanquantile(values, [0.025, 0.975])
        return float(low), float(high)

    binary_low, binary_high = bounds(binary)
    typed_low, typed_high = bounds(typed)
    hidden_low, hidden_high = bounds(hidden)
    conditional_low, conditional_high = bounds(conditional)
    return {
        "binary_correct_ci_low": binary_low,
        "binary_correct_ci_high": binary_high,
        "typed_correct_ci_low": typed_low,
        "typed_correct_ci_high": typed_high,
        "hidden_wrong_source_ci_low": hidden_low,
        "hidden_wrong_source_ci_high": hidden_high,
        "hidden_given_binary_correct_ci_low": conditional_low,
        "hidden_given_binary_correct_ci_high": conditional_high,
    }


def stratum_rows_with_intervals(
    dataset: str,
    annotated: list[tuple[dict[str, str], dict[str, object]]],
    seed: int,
) -> list[dict[str, object]]:
    base_rows = core.stratum_rows(dataset, annotated)
    specifications = {
        "pressure_type": lambda row: row["pressure_type"],
        "context_length": lambda row: row["context_target_tokens"],
        "linguistic_axis": lambda row: row["linguistic_axis"],
    }
    groups: dict[tuple[str, str], list[tuple[dict[str, str], dict[str, object]]]] = {}
    for stratum_type, key_fn in specifications.items():
        for pair in annotated:
            key = (stratum_type, key_fn(pair[0]))
            groups.setdefault(key, []).append(pair)
    output: list[dict[str, object]] = []
    for index, row in enumerate(base_rows):
        key = (str(row["stratum_type"]), str(row["stratum_value"]))
        enriched = dict(row)
        enriched["analysis_role"] = "descriptive"
        enriched.update(cluster_rate_intervals(groups[key], seed + index))
        output.append(enriched)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage48",
        default="runs/stage48_same_item_topology_20260804/stage48_same_item_topology_scores.csv",
    )
    parser.add_argument(
        "--stage58",
        default="runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv",
    )
    parser.add_argument(
        "--stage59-base",
        default="runs/stage59_cross_checkpoint_linguistic_20260930/qwen25_base_stage48_scores.csv",
    )
    parser.add_argument(
        "--multitoken-instruct",
        default="runs/coling2027_multitoken_robustness_20260930/multitoken_sequence_scores.csv",
    )
    parser.add_argument(
        "--stage60-base",
        default="runs/stage60_qwen25_base_independent_topology_20260930/qwen25_base_stage58_scores.csv",
    )
    parser.add_argument(
        "--multitoken-base",
        default="runs/stage61_qwen25_base_multitoken_20260930/qwen25_base_multitoken_scores.csv",
    )
    parser.add_argument(
        "--stage62-3b",
        default="runs/stage62_qwen25_3b_independent_topology_20260930/qwen25_3b_stage58_scores.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="results/coling2027/accuracy_source_identifiability_extension_20260930",
    )
    args = parser.parse_args()

    expected_rows = {
        **core.EXPECTED_ROWS,
        "stage60_independent_base": 2640,
        "multitoken_independent_base": 720,
        "stage62_independent_3b_instruct": 2640,
    }
    core.CHECKPOINTS.update(
        {
            "stage60_independent_base": "Qwen2.5-7B-Base",
            "multitoken_independent_base": "Qwen2.5-7B-Base",
            "stage62_independent_3b_instruct": "Qwen2.5-3B-Instruct",
        }
    )
    core.SCORING.update(
        {
            "stage60_independent_base": "single_token_logprob",
            "multitoken_independent_base": "summed_sequence_logprob",
            "stage62_independent_3b_instruct": "single_token_logprob",
        }
    )
    inputs = {
        "stage48_instruct": Path(args.stage48),
        "stage58_independent_instruct": Path(args.stage58),
        "stage59_base": Path(args.stage59_base),
        "multitoken_independent_instruct": Path(args.multitoken_instruct),
        "stage60_independent_base": Path(args.stage60_base),
        "multitoken_independent_base": Path(args.multitoken_base),
        "stage62_independent_3b_instruct": Path(args.stage62_3b),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    all_confusion: list[dict[str, object]] = []
    all_strata: list[dict[str, object]] = []
    all_examples: list[dict[str, object]] = []
    for index, (dataset, path) in enumerate(inputs.items()):
        rows = core.read_csv(path)
        annotated = [(row, core.classify(row)) for row in rows]
        summary = core.aggregate(dataset, annotated, seed=5901 + index)
        intervals = cluster_rate_intervals(annotated, seed=6901 + index)
        # Keep the hidden-capture interval identical to the frozen audit's
        # cluster bootstrap instead of displaying two seed-dependent versions.
        intervals["hidden_wrong_source_ci_low"] = summary["cluster_bootstrap_ci_low"]
        intervals["hidden_wrong_source_ci_high"] = summary["cluster_bootstrap_ci_high"]
        summary.update(intervals)
        summary["input_sha256"] = core.sha256(path)
        summaries.append(summary)
        all_confusion.extend(core.confusion_rows(dataset, annotated))
        all_strata.extend(
            stratum_rows_with_intervals(dataset, annotated, seed=7901 + index * 100)
        )
        all_examples.extend(core.example_rows(dataset, annotated))

    summary_path = output_dir / "accuracy_source_extended_summary.csv"
    confusion_path = output_dir / "accuracy_source_extended_confusion.csv"
    strata_path = output_dir / "accuracy_source_extended_strata.csv"
    examples_path = output_dir / "hidden_wrong_source_extended_examples.csv"
    core.write_csv(summary_path, summaries)
    core.write_csv(confusion_path, all_confusion)
    core.write_csv(strata_path, all_strata)
    core.write_csv(examples_path, all_examples)

    by_dataset = {str(row["dataset"]): row for row in summaries}
    exact_complete = all(
        int(by_dataset[name]["n_rows"]) == expected
        and int(by_dataset[name]["n_unique_stimulus_ids"]) == expected
        for name, expected in expected_rows.items()
    )
    valid_inputs = all(
        int(row["n_nonfinite_rows"]) == 0
        and int(row["n_nonunique_candidate_rows"]) == 0
        and int(row["n_nesting_violations"]) == 0
        and math.isclose(
            float(row["accuracy_inflation"]),
            float(row["hidden_wrong_source_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for row in summaries
    )
    primary_names = ("stage48_instruct", "stage58_independent_instruct")
    primary_full = {
        name: float(by_dataset[name]["cluster_bootstrap_ci_low"]) > 0
        for name in primary_names
    }
    primary_tie_excluded = {
        name: float(by_dataset[name]["tie_excluded_cluster_bootstrap_ci_low"]) > 0
        for name in primary_names
    }
    primary_validated = (
        exact_complete
        and valid_inputs
        and all(primary_full.values())
        and all(primary_tie_excluded.values())
    )
    added_full = {
        name: float(by_dataset[name]["cluster_bootstrap_ci_low"]) > 0
        for name in ADDED_DATASETS
    }
    added_tie_excluded = {
        name: float(by_dataset[name]["tie_excluded_cluster_bootstrap_ci_low"]) > 0
        for name in ADDED_DATASETS
    }
    extension_validated = (
        exact_complete
        and valid_inputs
        and all(added_full.values())
        and all(added_tie_excluded.values())
    )
    if primary_validated and extension_validated:
        verdict = "binary_accuracy_overstates_typed_source_control_extended_validated"
    elif primary_validated:
        verdict = "binary_accuracy_overstates_typed_source_control_primary_validated_extension_partial"
    else:
        verdict = "binary_accuracy_typed_source_distinction_not_validated"

    decision = {
        "decision": verdict,
        "complete": exact_complete,
        "input_validity_pass": valid_inputs,
        "primary_validated": primary_validated,
        "extension_validated": extension_validated,
        "primary_full_sample_ci_above_zero": primary_full,
        "primary_tie_excluded_ci_above_zero": primary_tie_excluded,
        "added_full_sample_ci_above_zero": added_full,
        "added_tie_excluded_ci_above_zero": added_tie_excluded,
        "estimand": (
            "belief-over-reality correctness minus belief-over-all-typed-competitors correctness"
        ),
        "sampling_unit": "crossed_item_id",
        "bootstrap_resamples": 10000,
        "p_value_policy": (
            "No test against exactly zero: hidden-capture incidence is nonnegative by "
            "definition; report world-cluster bootstrap confidence bounds instead."
        ),
        "allowed_now": (
            "State that binary belief-versus-reality accuracy conceals typed wrong-source "
            "capture across the tested checkpoint, answer-length, and within-Qwen2.5 scale "
            "settings."
            if extension_validated
            else "Retain the frozen primary measurement-gap result and report extension settings individually."
        ),
        "forbidden_now": (
            "Do not infer internal causal source selection, human-like theory of mind, "
            "model-family generality, or natural-language prevalence."
        ),
        "output_sha256": {
            summary_path.name: core.sha256(summary_path),
            confusion_path.name: core.sha256(confusion_path),
            strata_path.name: core.sha256(strata_path),
            examples_path.name: core.sha256(examples_path),
        },
    }
    decision_path = output_dir / "accuracy_source_extension_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()

