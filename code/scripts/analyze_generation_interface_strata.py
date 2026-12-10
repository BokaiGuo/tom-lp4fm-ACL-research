#!/usr/bin/env python3
"""Stratified diagnosis for controlled option-free generation bridges.

This is an exploratory diagnostic.  It keeps the preregistered outcome
(``generation != queried_belief``) intact, but reports it by provenance
topology so an interface mismatch cannot be mistaken for a pooled law.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], p: float) -> float | None:
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return None
    x = (len(values) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    if lo == hi:
        return values[lo]
    w = x - lo
    return values[lo] * (1 - w) + values[hi] * w


def is_mapping_valid(row: dict[str, str]) -> bool:
    return (
        row.get("generation_mapping_status") == "mapped_unique"
        and bool(row.get("generation_mapped_source_kind"))
    )


def mapped_generation_error(row: dict[str, str]) -> bool | None:
    if not is_mapping_valid(row):
        return None
    return row["generation_mapped_source_kind"] != "queried_belief"


def annotate(row: dict[str, str]) -> tuple[bool, bool, bool | None]:
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    pairwise = scores["queried_belief"] > scores["reality"]
    winner = max(scores, key=scores.get)
    hidden = pairwise and winner != "queried_belief"
    return pairwise, hidden, mapped_generation_error(row)


def summarize(rows: list[dict[str, str]]) -> dict[str, float | int | None]:
    records = [annotate(row) for row in rows]
    pair = [record for record in records if record[0]]
    hidden = [record for record in pair if record[1]]
    visible = [record for record in pair if not record[1]]
    hidden_risks = [record[2] for record in hidden if record[2] is not None]
    visible_risks = [record[2] for record in visible if record[2] is not None]
    risk_hidden = sum(hidden_risks) / len(hidden_risks) if hidden_risks else None
    risk_visible = sum(visible_risks) / len(visible_risks) if visible_risks else None
    return {
        "n_rows": len(rows),
        "pairwise_correct": len(pair),
        "hidden_failures": len(hidden),
        "mapped": sum(is_mapping_valid(row) for row in rows),
        "generation_error_given_hidden": risk_hidden,
        "generation_error_given_no_hidden": risk_visible,
        "risk_difference": (
            risk_hidden - risk_visible
            if risk_hidden is not None and risk_visible is not None
            else None
        ),
    }


def bootstrap(
    rows: list[dict[str, str]], seed: int, resamples: int
) -> dict[str, float | int | None]:
    by_world: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_world[row["crossed_item_id"]].append(row)
    worlds = sorted(by_world)
    observed = summarize(rows)
    draws: list[float] = []
    rng = random.Random(seed)
    for _ in range(resamples):
        sample: list[dict[str, str]] = []
        for world in rng.choices(worlds, k=len(worlds)):
            sample.extend(by_world[world])
        value = summarize(sample)["risk_difference"]
        if value is not None:
            draws.append(float(value))
    observed.update(
        {
            "n_worlds": len(worlds),
            "risk_difference_ci_low": percentile(draws, 0.025),
            "risk_difference_ci_high": percentile(draws, 0.975),
            "bootstrap_resamples": resamples,
        }
    )
    return observed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    args = parser.parse_args()

    input_path = Path(args.input)
    with input_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError("expected 720 unique bridge rows")

    reports = {"all": bootstrap(rows, args.seed, args.bootstrap_resamples)}
    for topology in ("role_decoy", "object_decoy", "role_object_decoy"):
        subset = [row for row in rows if row["pressure_type"] == topology]
        reports[topology] = bootstrap(
            subset, args.seed + len(reports) * 1000, args.bootstrap_resamples
        )
    output = {
        "decision": "exploratory_generation_interface_stratification",
        "input": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "outcome": "mapped generation differs from queried_belief",
        "selection_rule": "topology strata are reported; no pooled gate is replaced",
        "target_audit": {
            "instruction_target_kinds": sorted(
                {row.get("instruction_target_kind", "") for row in rows}
            ),
            "query_target_kinds": sorted(
                {row.get("query_target_kind", "") for row in rows}
            ),
            "instruction_query_aligned_rows": sum(
                row.get("instruction_target_kind") == row.get("query_target_kind")
                for row in rows
            ),
            "note": (
                "The preregistered outcome remains query-relative. The target audit "
                "makes the controlled source-conflict interface explicit."
            ),
        },
        "reports": reports,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
