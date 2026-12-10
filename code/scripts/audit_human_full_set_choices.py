#!/usr/bin/env python3
"""Audit the P8 human full-set ceiling with cluster bootstrap intervals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


LABELS = ("A", "B", "C", "D")
ROLES = ("queried_belief", "reality", "other_source", "generic_plausible", "abstain")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def response_key(row: dict[str, str]) -> tuple[str, str, str]:
    return row["respondent_id"], row["dataset"], row["item_id"]


def complete(rows: list[dict[str, str]]) -> bool:
    return bool(rows) and all(
        row["selected_candidate_A_B_C_D_or_abstain"].strip().upper() in {*LABELS, "ABSTAIN"}
        and row["question_well_formed_1to5"].strip()
        for row in rows
    )


def annotate_responses(
    sheets: list[list[dict[str, str]]], hidden_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    key = {response_key(row): row for row in hidden_rows}
    output: list[dict[str, Any]] = []
    for sheet in sheets:
        for row in sheet:
            identity = response_key(row)
            if identity not in key:
                raise ValueError(f"response absent from hidden key: {identity}")
            selection = row["selected_candidate_A_B_C_D_or_abstain"].strip().upper()
            role = "abstain" if selection == "ABSTAIN" else key[identity][f"candidate_{selection}_role"]
            if role not in ROLES:
                raise ValueError(f"invalid selected role: {role}")
            output.append({
                "respondent_id": row["respondent_id"],
                "dataset": row["dataset"],
                "item_id": row["item_id"],
                "cluster_id": row["cluster_id"],
                "selected_role": role,
                "well_formed_rating": float(row["question_well_formed_1to5"]),
            })
    return output


def cluster_interval(rows: list[dict[str, Any]], role: str, seed: int, resamples: int) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["cluster_id"]].append(float(row["selected_role"] == role))
    clusters = sorted(grouped)
    values = np.asarray([np.mean(grouped[cluster]) for cluster in clusters], dtype=float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=resamples)
    draws = weights @ values / len(values)
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_clusters": len(values),
        "bootstrap_resamples": resamples,
    }


def dataset_report(rows: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    by_item: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        by_item[(row["dataset"], row["item_id"])].append(row["selected_role"])
    pair_agreements: list[float] = []
    for selections in by_item.values():
        if len(selections) < 2:
            continue
        pairs = [selections[i] == selections[j] for i in range(len(selections)) for j in range(i + 1, len(selections))]
        pair_agreements.append(float(np.mean(pairs)))
    choice_rates = {
        role: cluster_interval(rows, role, seed + index * 101, resamples)
        for index, role in enumerate(ROLES)
    }
    n_respondents = len({row["respondent_id"] for row in rows})
    n_clusters = len({row["cluster_id"] for row in rows})
    gates = {
        "at_least_100_independent_clusters": n_clusters >= 100,
        "three_independent_respondents_per_item": all(len(values) == 3 for values in by_item.values()),
        "queried_belief_point_rate_at_least_0_90": choice_rates["queried_belief"]["estimate"] >= 0.90,
        "queried_belief_ci_low_above_0_80": choice_rates["queried_belief"]["ci_low"] > 0.80,
        "generic_choice_rate_at_most_0_10": choice_rates["generic_plausible"]["estimate"] <= 0.10,
        "mean_well_formed_rating_at_least_4": np.mean([row["well_formed_rating"] for row in rows]) >= 4.0,
    }
    return {
        "n_clusters": n_clusters,
        "n_respondents": n_respondents,
        "choice_rates": choice_rates,
        "mean_pairwise_respondent_agreement": float(np.mean(pair_agreements)) if pair_agreements else math.nan,
        "mean_well_formed_rating": float(np.mean([row["well_formed_rating"] for row in rows])),
        "gates": gates,
        "human_full_set_ceiling_pass": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--response", action="append", required=True)
    parser.add_argument("--hidden-key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    if len(args.response) != 3:
        raise ValueError("exactly three independent human response sheets are required")
    response_paths = [Path(path) for path in args.response]
    sheets = [read_csv(path) for path in response_paths]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not all(complete(sheet) for sheet in sheets):
        result = {
            "decision": "human_full_set_choice_waiting_for_genuine_responses",
            "n_complete_response_sheets": sum(complete(sheet) for sheet in sheets),
            "required": 3,
            "human_full_set_ceiling_pass": False,
        }
    else:
        hidden_path = Path(args.hidden_key)
        records = annotate_responses(sheets, read_csv(hidden_path))
        datasets = sorted({row["dataset"] for row in records})
        reports = {
            dataset: dataset_report(
                [row for row in records if row["dataset"] == dataset],
                args.seed + index * 1000,
                args.bootstrap_resamples,
            )
            for index, dataset in enumerate(datasets)
        }
        passed = set(datasets) == {"FANToM-v1", "OpenToM"} and all(
            report["human_full_set_ceiling_pass"] for report in reports.values()
        )
        result = {
            "decision": "human_full_set_ceiling_pass" if passed else "human_full_set_ceiling_fail",
            "datasets": reports,
            "human_full_set_ceiling_pass": passed,
            "independent_sampling_unit": "conversation_or_story_cluster_id",
            "bootstrap_resamples": args.bootstrap_resamples,
            "hidden_key": {"path": str(hidden_path), "sha256": sha256(hidden_path)},
            "responses": [{"path": str(path), "sha256": sha256(path)} for path in response_paths],
            "claim_boundary": "This validates task naturalness and a human ceiling; it does not claim that model errors are human-like.",
        }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
