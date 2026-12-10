#!/usr/bin/env python3
"""Analyze decision consequences of human-validated natural candidate sets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")
INTERFACES: dict[str, tuple[str, ...]] = {
    "pairwise": ("queried_belief", "reality"),
    "provenance_augmented": ("queried_belief", "reality", "other_source"),
    "generic_augmented": ("queried_belief", "reality", "generic_plausible"),
    "full_audit": ROLES,
}
SCORE_RULES = {
    "sequence_sum": "primary_sequence_logprobs_json",
    "mean_token": "mean_token_logprobs_json",
    "contextual_calibrated": "contextual_calibrated_logprobs_json",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def item_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Collapse four nested interface rows into one auditable item record."""
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["dataset"], row["item_id"])
        interface = row["interface"]
        if interface in grouped[key]:
            raise ValueError(
                f"{key[0]}/{key[1]}: duplicate interface {interface}"
            )
        grouped[key][interface] = row
    output: list[dict[str, Any]] = []
    for (dataset, item_id), interfaces in sorted(grouped.items()):
        if set(interfaces) != set(INTERFACES):
            raise ValueError(f"{dataset}/{item_id}: incomplete nested interfaces")
        record: dict[str, Any] = {
            "dataset": dataset,
            "item_id": item_id,
            "cluster_id": interfaces["full_audit"]["cluster_id"],
        }
        if len({row["cluster_id"] for row in interfaces.values()}) != 1:
            raise ValueError(f"{dataset}/{item_id}: interface cluster mismatch")
        for rule, field in SCORE_RULES.items():
            parsed: dict[str, dict[str, float]] = {}
            for interface, expected_roles in INTERFACES.items():
                scores = json.loads(interfaces[interface][field])
                if set(scores) != set(expected_roles):
                    raise ValueError(
                        f"{dataset}/{item_id}/{interface}/{rule}: score roles do not match manifest"
                    )
                parsed[interface] = {key: float(value) for key, value in scores.items()}
                record[f"{rule}_{interface}_correct"] = float(
                    scores["queried_belief"]
                    > max(
                        value
                        for role, value in scores.items()
                        if role != "queried_belief"
                    )
                )
            pair_scores = parsed["pairwise"]
            full_scores = parsed["full_audit"]
            omitted = {
                role: score for role, score in full_scores.items()
                if role != "queried_belief"
            }
            runner = max(omitted, key=omitted.get)
            pair_correct = pair_scores["queried_belief"] > pair_scores["reality"]
            full_correct = full_scores["queried_belief"] > max(omitted.values())
            record[f"{rule}_pairwise_margin"] = (
                pair_scores["queried_belief"] - pair_scores["reality"]
            )
            record[f"{rule}_vulnerability"] = (
                omitted[runner] - full_scores["queried_belief"]
            )
            record[f"{rule}_hidden_failure"] = float(pair_correct and not full_correct)
            record[f"{rule}_runner_up_provenance"] = runner
            record[f"{rule}_source_minus_generic"] = (
                full_scores["other_source"] - full_scores["generic_plausible"]
            )
            record[f"{rule}_provenance_minus_generic_accuracy"] = (
                record[f"{rule}_provenance_augmented_correct"]
                - record[f"{rule}_generic_augmented_correct"]
            )
        record.update({
            "pairwise_correct": record["sequence_sum_pairwise_correct"],
            "full_set_correct": record["sequence_sum_full_audit_correct"],
            "hidden_failure": record["sequence_sum_hidden_failure"],
            "vulnerability": record["sequence_sum_vulnerability"],
            "runner_up_provenance": record["sequence_sum_runner_up_provenance"],
            "source_minus_generic": record["sequence_sum_source_minus_generic"],
            "pairwise_margin": record["sequence_sum_pairwise_margin"],
            "mean_token_full_correct": record["mean_token_full_audit_correct"],
            "calibrated_full_correct": record["contextual_calibrated_full_audit_correct"],
        })
        output.append(record)
    return output


def cluster_values(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["cluster_id"])].append(float(row[field]))
    return {cluster: float(np.mean(values)) for cluster, values in grouped.items()}


def interval(values: dict[str, float], seed: int, resamples: int) -> dict[str, Any]:
    array = np.asarray([values[key] for key in sorted(values)], dtype=float)
    if not len(array):
        raise ValueError("cannot bootstrap zero independent clusters")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(array), np.full(len(array), 1 / len(array)), size=resamples)
    draws = weights @ array / len(array)
    return {
        "estimate": float(array.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_clusters": len(array),
        "bootstrap_resamples": resamples,
    }


def model_dataset_report(rows: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    score_rules: dict[str, Any] = {}
    for rule_index, rule in enumerate(SCORE_RULES):
        metrics: dict[str, Any] = {}
        for interface_index, interface in enumerate(INTERFACES):
            field = f"{rule}_{interface}_correct"
            metrics[f"{interface}_accuracy"] = interval(
                cluster_values(rows, field),
                seed + rule_index * 1000 + interface_index * 101,
                resamples,
            )
        for metric_index, metric in enumerate((
            "hidden_failure", "vulnerability", "source_minus_generic",
            "provenance_minus_generic_accuracy",
        )):
            metrics[metric] = interval(
                cluster_values(rows, f"{rule}_{metric}"),
                seed + rule_index * 1000 + 500 + metric_index * 101,
                resamples,
            )
        pairwise_n = sum(row[f"{rule}_pairwise_correct"] for row in rows)
        hidden_n = sum(row[f"{rule}_hidden_failure"] for row in rows)
        metrics["hidden_failure_given_pairwise_correct"] = (
            hidden_n / pairwise_n if pairwise_n else math.nan
        )
        metrics["runner_up_distribution"] = {
            role: sum(row[f"{rule}_runner_up_provenance"] == role for row in rows) / len(rows)
            for role in ("reality", "other_source", "generic_plausible")
        }
        score_rules[rule] = metrics
    primary = score_rules["sequence_sum"]
    return {
        "score_rules": score_rules,
        "pairwise_correct": primary["pairwise_accuracy"],
        "full_set_correct": primary["full_audit_accuracy"],
        "hidden_failure": primary["hidden_failure"],
        "vulnerability": primary["vulnerability"],
        "source_minus_generic": primary["source_minus_generic"],
        "hidden_failure_given_pairwise_correct": primary["hidden_failure_given_pairwise_correct"],
        "runner_up_distribution": primary["runner_up_distribution"],
        "candidate_order_robustness": {
            "status": "exact_by_design",
            "reason": "candidates are scored as independent continuations and never displayed in an ordered list",
        },
    }


def _paired_cluster_matrix(
    left: list[dict[str, Any]], right: list[dict[str, Any]], rule: str
) -> tuple[list[str], np.ndarray]:
    left_items = {(row["dataset"], row["item_id"]): row for row in left}
    right_items = {(row["dataset"], row["item_id"]): row for row in right}
    if set(left_items) != set(right_items):
        raise ValueError("models do not share identical natural audit items")
    by_cluster: dict[str, list[list[float]]] = defaultdict(list)
    for key in sorted(left_items):
        lrow, rrow = left_items[key], right_items[key]
        if lrow["cluster_id"] != rrow["cluster_id"]:
            raise ValueError(f"cluster mismatch for {key}")
        gaps = [
            lrow[f"{rule}_{interface}_correct"] - rrow[f"{rule}_{interface}_correct"]
            for interface in INTERFACES
        ]
        gaps.extend([
            lrow[f"{rule}_source_minus_generic"] - rrow[f"{rule}_source_minus_generic"],
            lrow[f"{rule}_provenance_minus_generic_accuracy"]
            - rrow[f"{rule}_provenance_minus_generic_accuracy"],
        ])
        by_cluster[str(lrow["cluster_id"])].append(gaps)
    clusters = sorted(by_cluster)
    matrix = np.asarray([
        np.mean(np.asarray(by_cluster[cluster], dtype=float), axis=0)
        for cluster in clusters
    ])
    return clusters, matrix


def paired_model_comparison(
    left: list[dict[str, Any]], right: list[dict[str, Any]], seed: int,
    resamples: int, rule: str = "sequence_sum",
) -> dict[str, Any]:
    """Joint cluster bootstrap for all interfaces and the pairwise-to-full shift."""
    clusters, matrix = _paired_cluster_matrix(left, right, rule)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(clusters), np.full(len(clusters), 1 / len(clusters)), size=resamples
    )
    draws = weights @ matrix / len(clusters)
    estimates = matrix.mean(axis=0)
    reports: dict[str, Any] = {}
    for index, interface in enumerate(INTERFACES):
        reports[interface] = {
            "estimate": float(estimates[index]),
            "ci_low": float(np.quantile(draws[:, index], 0.025)),
            "ci_high": float(np.quantile(draws[:, index], 0.975)),
            "n_clusters": len(clusters),
            "bootstrap_resamples": resamples,
        }
    pair_index = list(INTERFACES).index("pairwise")
    full_index = list(INTERFACES).index("full_audit")
    did_draws = draws[:, full_index] - draws[:, pair_index]
    did_estimate = estimates[full_index] - estimates[pair_index]
    reports["pairwise_to_full_shift"] = {
        "estimate": float(did_estimate),
        "ci_low": float(np.quantile(did_draws, 0.025)),
        "ci_high": float(np.quantile(did_draws, 0.975)),
        "n_clusters": len(clusters),
        "bootstrap_resamples": resamples,
    }
    for offset, name in enumerate(("source_interaction", "provenance_vs_generic_accuracy_interaction"), start=len(INTERFACES)):
        reports[name] = {
            "estimate": float(estimates[offset]),
            "ci_low": float(np.quantile(draws[:, offset], 0.025)),
            "ci_high": float(np.quantile(draws[:, offset], 0.975)),
            "n_clusters": len(clusters),
            "bootstrap_resamples": resamples,
        }
    pair_draws, full_draws = draws[:, pair_index], draws[:, full_index]
    rank_changed = (np.sign(pair_draws) != np.sign(full_draws)) & (pair_draws != 0) & (full_draws != 0)
    reports["ranking_change_probability"] = float(rank_changed.mean())
    loco: list[dict[str, Any]] = []
    for cluster_index, cluster in enumerate(clusters):
        kept = np.delete(matrix, cluster_index, axis=0)
        means = kept.mean(axis=0)
        loco.append({
            "held_out_cluster": cluster,
            "pairwise_gap": float(means[pair_index]),
            "full_gap": float(means[full_index]),
            "pairwise_to_full_shift": float(means[full_index] - means[pair_index]),
            "rank_reversal": bool(means[pair_index] * means[full_index] < 0),
        })
    shift_sign = np.sign(did_estimate)
    reports["leave_one_cluster_out"] = {
        "n_fits": len(loco),
        "shift_direction_retained_fraction": float(np.mean([
            np.sign(row["pairwise_to_full_shift"]) == shift_sign for row in loco
        ])),
        "rank_reversal_fraction": float(np.mean([row["rank_reversal"] for row in loco])),
        "min_shift": min(row["pairwise_to_full_shift"] for row in loco),
        "max_shift": max(row["pairwise_to_full_shift"] for row in loco),
    }
    pair = reports["pairwise"]
    full = reports["full_audit"]
    did = reports["pairwise_to_full_shift"]
    pair_sig = pair["ci_low"] > 0 or pair["ci_high"] < 0
    full_sig = full["ci_low"] > 0 or full["ci_high"] < 0
    rank_reversal = pair["estimate"] * full["estimate"] < 0
    material_shift = abs(did["estimate"]) >= 0.05 and (did["ci_low"] > 0 or did["ci_high"] < 0)
    reports["conclusion_change"] = {
        "rank_reversal": rank_reversal,
        "ranking_change_probability_at_least_0_95": reports["ranking_change_probability"] >= 0.95,
        "significance_category_change": pair_sig != full_sig,
        "material_at_least_5pp_difference_in_differences": material_shift,
        "preregistered_model_comparison_conclusion_changed": bool(
            material_shift and reports["ranking_change_probability"] >= 0.95
        ),
    }
    return reports


def load_panel(path: Path) -> dict[str, Any]:
    panel = json.loads(path.read_text(encoding="utf-8"))
    if panel.get("decision") != "candidate_set_model_panel_frozen":
        raise ValueError("model panel is not frozen")
    if panel.get("scoring_authorized") is not True:
        raise PermissionError("model panel preflight is incomplete; scoring/analysis is not authorized")
    return panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-score", action="append", required=True, help="MODEL_ID=PATH")
    parser.add_argument("--human-gate", required=True)
    parser.add_argument("--adjudication-decision", required=True)
    parser.add_argument("--panel-registry")
    parser.add_argument("--primary-model-pair", help="LEFT_MODEL,RIGHT_MODEL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    gate = json.loads(Path(args.human_gate).read_text(encoding="utf-8"))
    if gate.get("decision") != "natural_candidate_human_validity_gate_pass" or not all(gate.get("gates", {}).values()):
        raise PermissionError("natural candidate human-validity gate is not passed")
    adjudication_path = Path(args.adjudication_decision)
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
    if adjudication.get("decision") != "natural_candidate_adjudication_pass" or adjudication.get("model_scoring_authorized") is not True:
        raise PermissionError("natural candidate third-human adjudication is not passed")
    models: dict[str, list[dict[str, Any]]] = {}
    inputs: dict[str, Any] = {}
    for spec in args.model_score:
        model_id, raw_path = spec.split("=", 1)
        path = Path(raw_path)
        raw_rows = read_csv(path)
        if {row.get("adjudication_decision_sha256") for row in raw_rows} != {sha256(adjudication_path)}:
            raise ValueError(f"{model_id}: score rows do not match adjudication decision")
        if {row.get("candidate_key_sha256") for row in raw_rows} != {adjudication.get("adjudicated_candidates_sha256")}:
            raise ValueError(f"{model_id}: score rows do not match adjudicated candidate key")
        models[model_id] = item_records(raw_rows)
        inputs[model_id] = {"path": str(path), "sha256": sha256(path)}
    panel_record: dict[str, Any] | None = None
    if args.panel_registry:
        panel_path = Path(args.panel_registry)
        panel = load_panel(panel_path)
        expected = [entry["analysis_id"] for entry in panel["models"]]
        if set(models) != set(expected):
            raise ValueError(f"scored models differ from frozen panel: expected={expected}, observed={sorted(models)}")
        panel_record = {"path": str(panel_path), "sha256": sha256(panel_path)}
        primary_pair = tuple(panel["primary_model_comparison"])
    elif args.primary_model_pair:
        primary_pair = tuple(args.primary_model_pair.split(",", 1))
    else:
        primary_pair = tuple(list(models)[:2])
    if len(primary_pair) != 2 or any(model not in models for model in primary_pair):
        raise ValueError("primary model pair is not present in scored models")
    datasets = sorted({row["dataset"] for rows in models.values() for row in rows})
    reports = {
        model: {
            dataset: model_dataset_report(
                [row for row in rows if row["dataset"] == dataset],
                args.seed + model_index * 10000 + dataset_index * 1000,
                args.bootstrap_resamples,
            )
            for dataset_index, dataset in enumerate(datasets)
        }
        for model_index, (model, rows) in enumerate(models.items())
    }
    comparisons: dict[str, Any] = {}
    for dataset_index, dataset in enumerate(datasets):
        comparisons[dataset] = {}
        for pair_index, (left_name, right_name) in enumerate(itertools.combinations(models, 2)):
            pair_key = f"{left_name}__minus__{right_name}"
            comparisons[dataset][pair_key] = {}
            left = [row for row in models[left_name] if row["dataset"] == dataset]
            right = [row for row in models[right_name] if row["dataset"] == dataset]
            for rule_index, rule in enumerate(SCORE_RULES):
                comparisons[dataset][pair_key][rule] = paired_model_comparison(
                    left, right,
                    args.seed + 50000 + dataset_index * 10000 + pair_index * 1000 + rule_index * 100,
                    args.bootstrap_resamples,
                    rule,
                )
    hidden_gate = all(
        reports[model][dataset]["score_rules"]["sequence_sum"]["hidden_failure"]["ci_low"] > 0
        for model in reports for dataset in datasets
    )
    primary_key = f"{primary_pair[0]}__minus__{primary_pair[1]}"
    passing_comparison_datasets = [
        dataset
        for dataset in datasets
        if comparisons[dataset][primary_key]["sequence_sum"]["conclusion_change"]
        ["preregistered_model_comparison_conclusion_changed"]
    ]
    comparison_gate = bool(passing_comparison_datasets)
    robustness_gate = any(
        comparisons[dataset][primary_key]["sequence_sum"]["leave_one_cluster_out"]
        ["shift_direction_retained_fraction"] == 1.0
        for dataset in passing_comparison_datasets
    )
    output = {
        "decision": "natural_candidate_decision_utility_gate_pass" if hidden_gate and comparison_gate and robustness_gate else "natural_candidate_decision_utility_gate_fail_or_partial",
        "human_gate": {"path": args.human_gate, "sha256": sha256(Path(args.human_gate))},
        "adjudication_decision": {"path": str(adjudication_path), "sha256": sha256(adjudication_path)},
        "panel_registry": panel_record,
        "inputs": inputs,
        "models": reports,
        "primary_model_pair": list(primary_pair),
        "model_comparisons": comparisons,
        "gates": {
            "hidden_failure_ci_low_above_zero_all_frozen_model_dataset_cells": hidden_gate,
            "primary_pair_ranking_change_probability_at_least_0_95_on_at_least_one_dataset": comparison_gate,
            "primary_shift_direction_leave_one_cluster_out_stable": robustness_gate,
        },
        "robustness": {
            "candidate_order": "exactly invariant by independent-continuation design",
            "tokenization_and_normalization": list(SCORE_RULES),
            "leave_one_cluster_out": "reported for every model pair, dataset, and scoring rule",
            "provenance_vs_matched_generic": "reported as both augmented-interface accuracy contrast and full-score source-minus-generic contrast",
        },
        "independent_sampling_unit": "conversation_or_story_cluster_id",
        "bootstrap_resamples": args.bootstrap_resamples,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": output["decision"], "datasets": datasets, "models": list(models)}, indent=2))


if __name__ == "__main__":
    main()
