#!/usr/bin/env python3
"""Merge two blinded option-free mappers with a third-human adjudication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from scripts.map_option_free_generations import HUMAN_MAPPING_FIELD


ALLOWED = {
    "queried_belief", "reality", "other_source", "generic_plausible",
    "ambiguous", "abstention", "different", "unresolvable",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return row["model_id"], row["dataset"], row["item_id"], row.get("decoding_id", "greedy")


def labels(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], str]:
    output: dict[tuple[str, str, str, str], str] = {}
    for row in rows:
        label = row.get(HUMAN_MAPPING_FIELD, "").strip().casefold()
        if label and label not in ALLOWED:
            raise ValueError(f"invalid human mapping label {label!r} for {row_key(row)}")
        key = row_key(row)
        if key in output:
            raise ValueError(f"duplicate human mapping row: {key}")
        output[key] = label
    return output


def merge_mappings(
    mapped_rows: list[dict[str, str]],
    first_rows: list[dict[str, str]],
    second_rows: list[dict[str, str]],
    adjudicator_rows: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    first, second = labels(first_rows), labels(second_rows)
    if set(first) != set(second):
        raise ValueError("blind mapper membership differs")
    unresolved_keys = {
        row_key(row) for row in mapped_rows if row["generation_role"] == "unresolved"
    }
    if set(first) != unresolved_keys:
        raise ValueError("blind mapper rows do not match unresolved generation rows")
    if not unresolved_keys:
        merged = []
        for source in mapped_rows:
            row = dict(source)
            row["generation_mapped"] = 1
            merged.append(row)
        return merged, {
            "decision": "option_free_human_mapping_complete_no_unresolved_rows",
            "n_generations": len(merged),
            "n_exact": len(merged),
            "n_human_mapped": 0,
            "n_mapper_disagreements": 0,
            "blind_mapper_raw_agreement": None,
            "final_mapping_coverage": 1.0,
            "generation_mapping_complete": True,
            "allowed_labels": sorted(ALLOWED),
            "audit_score_visibility": "prohibited",
        }
    if not first or any(not first[key] or not second[key] for key in first):
        return [], {
            "decision": "option_free_human_mapping_waiting_for_two_complete_mappers",
            "n_unresolved": len(unresolved_keys),
            "n_complete_mapper_A": sum(bool(value) for value in first.values()),
            "n_complete_mapper_B": sum(bool(value) for value in second.values()),
            "generation_mapping_complete": False,
        }
    disagreements = [key for key in first if first[key] != second[key]]
    adjudicator = labels(adjudicator_rows or [])
    if disagreements and (
        any(key not in adjudicator or not adjudicator[key] for key in disagreements)
    ):
        return [], {
            "decision": "option_free_human_mapping_waiting_for_adjudicator",
            "n_unresolved": len(unresolved_keys),
            "n_mapper_disagreements": len(disagreements),
            "generation_mapping_complete": False,
        }
    final_labels = {
        key: first[key] if first[key] == second[key] else adjudicator[key]
        for key in first
    }
    merged: list[dict[str, Any]] = []
    for source in mapped_rows:
        row = dict(source)
        key = row_key(source)
        if source["generation_role"] == "unresolved":
            final = final_labels[key]
            row["generation_role"] = final
            row["mapping_method"] = (
                "blind_human_agreement" if first[key] == second[key]
                else "blind_human_adjudication"
            )
            row["generation_mapped"] = int(final != "unresolvable")
        else:
            row["generation_mapped"] = 1
        merged.append(row)
    agreement = sum(first[key] == second[key] for key in first) / len(first)
    coverage = sum(int(row["generation_mapped"]) for row in merged) / len(merged)
    return merged, {
        "decision": "option_free_human_mapping_complete",
        "n_generations": len(merged),
        "n_exact": sum(row["mapping_method"] == "normalized_exact" for row in merged),
        "n_human_mapped": len(unresolved_keys),
        "n_mapper_disagreements": len(disagreements),
        "blind_mapper_raw_agreement": agreement,
        "final_mapping_coverage": coverage,
        "generation_mapping_complete": True,
        "allowed_labels": sorted(ALLOWED),
        "audit_score_visibility": "prohibited",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapped-generations", required=True)
    parser.add_argument("--mapper", action="append", default=[])
    parser.add_argument("--adjudicator")
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    mapped_path = Path(args.mapped_generations)
    mapper_paths = [Path(path) for path in args.mapper]
    adjudicator_path = Path(args.adjudicator) if args.adjudicator else None
    mapped_rows = read_csv(mapped_path)
    has_unresolved = any(
        row.get("generation_role") == "unresolved" for row in mapped_rows
    )
    if has_unresolved and len(mapper_paths) != 2:
        raise ValueError(
            "exactly two independent blind mapper sheets are required when "
            "unresolved generations exist"
        )
    if not has_unresolved and mapper_paths:
        raise ValueError("mapper sheets must be omitted when there are no unresolved rows")
    merged, decision = merge_mappings(
        mapped_rows,
        read_csv(mapper_paths[0]) if mapper_paths else [],
        read_csv(mapper_paths[1]) if mapper_paths else [],
        read_csv(adjudicator_path) if adjudicator_path else None,
    )
    decision["inputs"] = {
        "mapped_generations": {"path": str(mapped_path), "sha256": sha256(mapped_path)},
        "mappers": [{"path": str(path), "sha256": sha256(path)} for path in mapper_paths],
        "adjudicator": (
            {"path": str(adjudicator_path), "sha256": sha256(adjudicator_path)}
            if adjudicator_path else None
        ),
    }
    output = Path(args.output)
    if merged:
        write_csv(output, merged)
        decision["output"] = {"path": str(output), "sha256": sha256(output)}
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
