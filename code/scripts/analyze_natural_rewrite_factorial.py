#!/usr/bin/env python3
"""Analyze natural belief/event order x explicit/pronoun rewrite scores by cluster."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROLES = ("queried_belief", "reality", "other_source", "generic_plausible")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def cluster_effects(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scores = json.loads(row["primary_sequence_logprobs_json"])
        v = max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"]
        grouped[row["cluster_id"]][(row["description_order"], row["reference_form"])].append(v)
    expected = {
        ("belief_first", "explicit_name"), ("belief_first", "controlled_pronoun"),
        ("event_first", "explicit_name"), ("event_first", "controlled_pronoun"),
    }
    output = {}
    for cluster, cells in grouped.items():
        if set(cells) != expected:
            raise ValueError(f"{cluster}: incomplete 2x2 rewrite cells")
        means = {cell: float(np.mean(values)) for cell, values in cells.items()}
        base = means[("belief_first", "explicit_name")]
        output[cluster] = {
            "rewrite_instability_R": max(means.values()) - min(means.values()),
            "event_first_minus_belief_first": np.mean([
                means[("event_first", "explicit_name")] - base,
                means[("event_first", "controlled_pronoun")] - means[("belief_first", "controlled_pronoun")],
            ]),
            "controlled_pronoun_minus_explicit_name": np.mean([
                means[("belief_first", "controlled_pronoun")] - base,
                means[("event_first", "controlled_pronoun")] - means[("event_first", "explicit_name")],
            ]),
            "composition_rho": means[("event_first", "controlled_pronoun")] - means[("event_first", "explicit_name")] - means[("belief_first", "controlled_pronoun")] + base,
        }
    return output


def interval(values: dict[str, float], seed: int, resamples: int) -> dict[str, Any]:
    array = np.asarray([values[key] for key in sorted(values)], dtype=float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(array), np.full(len(array), 1 / len(array)), size=resamples)
    draws = weights @ array / len(array)
    return {
        "estimate": float(array.mean()), "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)), "n_clusters": len(array),
        "bootstrap_resamples": resamples,
    }


def model_report(rows: list[dict[str, str]], seed: int, resamples: int) -> dict[str, Any]:
    effects = cluster_effects(rows)
    report = {
        metric: interval({cluster: values[metric] for cluster, values in effects.items()}, seed + index * 101, resamples)
        for index, metric in enumerate(("rewrite_instability_R", "event_first_minus_belief_first", "controlled_pronoun_minus_explicit_name", "composition_rho"))
    }
    report["rewrite_instability_R"]["definition"] = (
        "max_z full-set vulnerability minus min_z full-set vulnerability "
        "over the four human-validated rewrites"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-score", action="append", required=True, help="MODEL_ID=PATH")
    parser.add_argument("--rewrite-human-gate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    gate_path = Path(args.rewrite_human_gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("decision") != "natural_rewrite_human_validity_gate_pass" or not gate.get("model_scoring_authorized"):
        raise PermissionError("natural rewrite human-validity gate is not passed")
    models, inputs = {}, {}
    for index, spec in enumerate(args.model_score):
        model, raw_path = spec.split("=", 1)
        path = Path(raw_path)
        models[model] = model_report(read_csv(path), args.seed + index * 10000, args.bootstrap_resamples)
        inputs[model] = {"path": str(path), "sha256": sha256(path)}
    output = {
        "decision": "natural_rewrite_factorial_complete",
        "models": models, "inputs": inputs,
        "human_gate": {"path": str(gate_path), "sha256": sha256(gate_path)},
        "independent_sampling_unit": "conversation_or_story_cluster_id",
        "claim_boundary": "Representation sensitivity may be reported by named model; composition is promoted only when its interval excludes zero.",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": output["decision"], "models": list(models)}, indent=2))


if __name__ == "__main__":
    main()
