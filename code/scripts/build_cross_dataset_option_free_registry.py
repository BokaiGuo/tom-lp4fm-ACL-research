#!/usr/bin/env python3
"""Freeze dataset roles and cluster membership for option-free prediction."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_registry(
    fantom_rows: list[dict[str, str]], opentom_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    specs = (
        ("FANToM-v1", "fit_and_freeze", fantom_rows),
        ("OpenToM", "locked_external_test", opentom_rows),
    )
    output: list[dict[str, Any]] = []
    for dataset, role, rows in specs:
        clusters = [row["cluster_id"].strip() for row in rows]
        if not rows or any(not cluster for cluster in clusters):
            raise ValueError(f"{dataset}: empty registry or cluster ID")
        if len(clusters) != len(set(clusters)):
            raise ValueError(f"{dataset}: registry must contain one row per cluster")
        for row in rows:
            if row["dataset"] != dataset:
                raise ValueError(f"{dataset}: source row has unexpected dataset label")
            output.append(
                {
                    "dataset": dataset,
                    "dataset_role": role,
                    "construction_id": row["construction_id"],
                    "cluster_id": row["cluster_id"],
                    "candidate_construction_status": "pending_human",
                    "inclusion_rule": (
                        "include_if_constructor_eligible_and_blind_validation_adjudicated_valid"
                    ),
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fantom-constructor",
        default=(
            "runs/coling2027_natural_candidate_audit_20261008/"
            "fantom_constructor/candidate_constructor.csv"
        ),
    )
    parser.add_argument(
        "--opentom-constructor",
        default=(
            "runs/coling2027_natural_candidate_audit_20261008/"
            "opentom_constructor/candidate_constructor.csv"
        ),
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    fantom_path = Path(args.fantom_constructor)
    opentom_path = Path(args.opentom_constructor)
    registry = build_registry(read_csv(fantom_path), read_csv(opentom_path))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    registry_path = output / "cluster_registry.csv"
    write_csv(registry_path, registry)
    counts = {
        dataset: sum(row["dataset"] == dataset for row in registry)
        for dataset in ("FANToM-v1", "OpenToM")
    }
    decision = {
        "decision": "cross_dataset_option_free_registry_frozen_pre_generation",
        "dataset_A": "FANToM-v1",
        "dataset_A_role": "fit predictor and freeze all coefficients/thresholds",
        "dataset_B": "OpenToM",
        "dataset_B_role": "locked external test; no refitting or threshold selection",
        "independent_unit": "conversation for FANToM; story for OpenToM",
        "n_registry_clusters": counts,
        "fantom_constructor_sha256": sha256(fantom_path),
        "opentom_constructor_sha256": sha256(opentom_path),
        "registry_sha256": sha256(registry_path),
        "status": "membership_roles_frozen_candidates_pending_human",
        "allowed_now": (
            "Apply the frozen human-validity inclusion rule without changing dataset roles."
        ),
        "forbidden_now": (
            "Do not inspect OpenToM generations while choosing predictors, thresholds, "
            "normalization rules, aliases, or exclusions."
        ),
    }
    (output / "registry_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
