#!/usr/bin/env python3
"""Audit model-conditional candidate-set vulnerability on a shared fresh bridge."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def metric(row: dict[str, str]) -> tuple[bool, bool, str]:
    pairwise = float(row["belief_logprob"]) > float(row["reality_logprob"])
    winner = row["predicted_source_kind"]
    return pairwise, winner == "queried_belief", winner


def cluster_interval(values: dict[str, float], seed: int, n_bootstrap: int = 20000) -> dict[str, float]:
    worlds = sorted(values)
    observed = sum(values.values()) / len(values)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_bootstrap):
        draws.append(sum(values[rng.choice(worlds)] for _ in worlds) / len(worlds))
    draws.sort()
    return {
        "estimate": observed,
        "ci_low": draws[int(0.025 * (len(draws) - 1))],
        "ci_high": draws[int(0.975 * (len(draws) - 1))],
        "n_worlds": len(worlds),
        "bootstrap_resamples": n_bootstrap,
    }


def analyze(label: str, path: Path, expected_manifest: str | None) -> dict[str, Any]:
    rows = read_rows(path)
    ids = [row["stimulus_id"] for row in rows]
    if len(rows) != 720 or len(set(ids)) != 720:
        raise ValueError(f"{label}: expected 720 unique rows")
    if expected_manifest and {row.get("scoring_manifest_sha256") for row in rows} != {expected_manifest}:
        raise ValueError(f"{label}: manifest hash mismatch")
    records = [metric(row) for row in rows]
    worlds = sorted({row["crossed_item_id"] for row in rows})
    by_world: dict[str, list[tuple[bool, bool, str]]] = defaultdict(list)
    for row, record in zip(rows, records, strict=True):
        by_world[row["crossed_item_id"]].append(record)
    pair_world = {world: sum(r[0] for r in rs) / len(rs) for world, rs in by_world.items()}
    full_world = {world: sum(r[1] for r in rs) / len(rs) for world, rs in by_world.items()}
    gap_world = {world: pair_world[world] - full_world[world] for world in worlds}
    pairwise = sum(r[0] for r in records) / len(records)
    full_set = sum(r[1] for r in records) / len(records)
    winners = Counter(r[2] for r in records)
    return {
        "label": label,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_rows": len(rows),
        "n_worlds": len(worlds),
        "pairwise_accuracy": pairwise,
        "full_set_accuracy": full_set,
        "hidden_failure_rate": sum(r[0] and not r[1] for r in records) / len(records),
        "hidden_failures": sum(r[0] and not r[1] for r in records),
        "pairwise_full_set_gap": pairwise - full_set,
        "winner_counts": dict(winners),
        "winner_fractions": {key: value / len(records) for key, value in winners.items()},
        "world_cluster_intervals": {
            "pairwise_accuracy": cluster_interval(pair_world, 20261009),
            "full_set_accuracy": cluster_interval(full_world, 20262009),
            "pairwise_full_set_gap": cluster_interval(gap_world, 20263009),
        },
        "world_leave_one_out": {
            "pairwise_min": min((sum(pair_world.values()) - pair_world[w]) / (len(worlds) - 1) for w in worlds),
            "pairwise_max": max((sum(pair_world.values()) - pair_world[w]) / (len(worlds) - 1) for w in worlds),
            "full_set_min": min((sum(full_world.values()) - full_world[w]) / (len(worlds) - 1) for w in worlds),
            "full_set_max": max((sum(full_world.values()) - full_world[w]) / (len(worlds) - 1) for w in worlds),
            "gap_min": min((sum(gap_world.values()) - gap_world[w]) / (len(worlds) - 1) for w in worlds),
            "gap_max": max((sum(gap_world.values()) - gap_world[w]) / (len(worlds) - 1) for w in worlds),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="LABEL=score.csv")
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reports = []
    for spec in args.model:
        if "=" not in spec:
            raise ValueError("--model must be LABEL=PATH")
        label, raw_path = spec.split("=", 1)
        reports.append(analyze(label, Path(raw_path), args.expected_manifest_sha256))
    pairwise_order = [r["label"] for r in sorted(reports, key=lambda r: r["pairwise_accuracy"], reverse=True)]
    full_set_order = [r["label"] for r in sorted(reports, key=lambda r: r["full_set_accuracy"], reverse=True)]
    pairwise_best = next(r for r in reports if r["label"] == pairwise_order[0])
    full_set_best = next(r for r in reports if r["label"] == full_set_order[0])
    output = {
        "decision": "fresh_bridge_model_conditional_landscape_complete",
        "manifest_sha256": args.expected_manifest_sha256,
        "models": reports,
        "ranking": {
            "pairwise_order": pairwise_order,
            "full_set_order": full_set_order,
            "best_model_changed": pairwise_order[0] != full_set_order[0],
            "order_changed": pairwise_order != full_set_order,
        },
        "decision_utility": {
            "pairwise_selected_model": pairwise_best["label"],
            "full_set_selected_model": full_set_best["label"],
            "selection_regret_full_set_accuracy": full_set_best["full_set_accuracy"] - pairwise_best["full_set_accuracy"],
            "benchmark_decision_reversal_observed": pairwise_order[0] != full_set_order[0],
            "interpretation": (
                "Pairwise and full-set select the same best named checkpoint on this fresh bridge; "
                "the utility reversal gate is not met."
                if pairwise_order[0] == full_set_order[0]
                else "Pairwise selection changes the best-checkpoint decision under full-set scoring."
            ),
        },
        "claim_boundary": "Model-conditional measurement vulnerability on the named shared bridge; no universal provenance or internal-routing claim.",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
