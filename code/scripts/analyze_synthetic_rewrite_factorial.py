#!/usr/bin/env python3
"""World-clustered analysis of the prospective synthetic rewrite factorial."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


ROLES = ("queried_belief", "reality", "focal", "neutral")
PROVENANCE = ("other_agent", "irrelevant_object", "generic")
ORDERS = ("belief_first", "event_first")
REFERENCES = ("explicit_name", "controlled_pronoun")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def logsumexp(values: Iterable[float]) -> float:
    values = tuple(values)
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def annotate(row: dict[str, str]) -> dict[str, Any]:
    scores = {role: float(row[f"{role}_logprob"]) for role in ROLES}
    denominator = logsumexp(scores.values())
    normalized = {role: value - denominator for role, value in scores.items()}
    winner = max(scores, key=scores.get)
    return {
        "world_id": row["world_id"],
        "event_schema": row["event_schema"],
        "lexical_pack_id": row["lexical_pack_id"],
        "provenance": row["provenance_condition"],
        "order": row["description_order"],
        "reference": row["reference_form"],
        "rotation": row["lexical_rotation_id"],
        "vulnerability": max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"],
        "pairwise_correct": float(scores["queried_belief"] > scores["reality"]),
        "full_set_correct": float(winner == "queried_belief"),
        "hidden_failure": float(scores["queried_belief"] > scores["reality"] and winner != "queried_belief"),
        "winner": winner,
        **{f"n_{role}": normalized[role] for role in ROLES},
    }


def validate(rows: list[dict[str, str]], manifest_hash: str) -> None:
    if len(rows) != 6912 or len({row["stimulus_id"] for row in rows}) != 6912:
        raise ValueError("expected 6,912 unique score rows")
    if {row["manifest_sha256"] for row in rows} != {manifest_hash}:
        raise ValueError("score rows do not match frozen manifest")
    counts = Counter(row["world_id"] for row in rows)
    if len(counts) != 144 or set(counts.values()) != {48}:
        raise ValueError("expected 144 complete worlds with 48 rows each")
    cells = Counter((row["world_id"], row["provenance_condition"], row["description_order"], row["reference_form"], row["lexical_rotation_id"]) for row in rows)
    if len(cells) != 6912 or set(cells.values()) != {1}:
        raise ValueError("factorial cells are incomplete or duplicated")


def world_scalar(records: list[dict[str, Any]], selector: Callable[[dict[str, Any]], bool], field: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in records:
        if selector(row):
            grouped[row["world_id"]].append(float(row[field]))
    worlds = {row["world_id"] for row in records}
    if set(grouped) != worlds or any(not values for values in grouped.values()):
        raise ValueError(f"missing world cells for {field}")
    return {world: float(np.mean(values)) for world, values in grouped.items()}


def paired_world_contrast(
    records: list[dict[str, Any]],
    positive: Callable[[dict[str, Any]], bool],
    negative: Callable[[dict[str, Any]], bool],
    field: str,
) -> dict[str, float]:
    pos = world_scalar(records, positive, field)
    neg = world_scalar(records, negative, field)
    if set(pos) != set(neg):
        raise ValueError("paired world sets differ")
    return {world: pos[world] - neg[world] for world in pos}


def interval(values: dict[str, float], seed: int, resamples: int) -> dict[str, Any]:
    worlds = sorted(values)
    array = np.asarray([values[world] for world in worlds], dtype=np.float64)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(array.size, np.full(array.size, 1.0 / array.size), size=resamples)
    draws = weights @ array / array.size
    estimate = float(array.mean())
    p_two_sided = float(min(1.0, 2.0 * min((draws <= 0).mean(), (draws >= 0).mean())))
    return {
        "estimate": estimate,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "bootstrap_p_two_sided": p_two_sided,
        "n_worlds": len(worlds),
        "bootstrap_resamples": resamples,
    }


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for index, key in enumerate(ordered):
        value = min(1.0, (total - index) * pvalues[key])
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def language_effects(records: list[dict[str, Any]], seed: int, resamples: int) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    values = {
        "event_first_minus_belief_first": paired_world_contrast(
            records, lambda row: row["order"] == "event_first", lambda row: row["order"] == "belief_first", "vulnerability"
        ),
        "controlled_pronoun_minus_explicit_name": paired_world_contrast(
            records, lambda row: row["reference"] == "controlled_pronoun", lambda row: row["reference"] == "explicit_name", "vulnerability"
        ),
    }
    reports = {key: interval(value, seed + index * 101, resamples) for index, (key, value) in enumerate(values.items())}
    adjusted = holm_adjust({key: report["bootstrap_p_two_sided"] for key, report in reports.items()})
    for key, value in adjusted.items():
        reports[key]["holm_adjusted_p"] = value
    return reports, values


def composition_by_world(records: list[dict[str, Any]]) -> dict[str, float]:
    grouped: dict[tuple[str, str, str], dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        key = (row["world_id"], row["provenance"], row["rotation"])
        grouped[key][(row["order"], row["reference"])].append(float(row["vulnerability"]))
    by_world: dict[str, list[float]] = defaultdict(list)
    expected = {(order, reference) for order in ORDERS for reference in REFERENCES}
    for (world, _, _), cells in grouped.items():
        if set(cells) != expected or any(len(values) != 1 for values in cells.values()):
            raise ValueError("incomplete composition block")
        rho = (
            cells[("event_first", "controlled_pronoun")][0]
            - cells[("event_first", "explicit_name")][0]
            - cells[("belief_first", "controlled_pronoun")][0]
            + cells[("belief_first", "explicit_name")][0]
        )
        by_world[world].append(rho)
    return {world: float(np.mean(values)) for world, values in by_world.items()}


def rewrite_instability_by_world(records: list[dict[str, Any]]) -> dict[str, float]:
    """R_i: max_z V_i(z)-min_z V_i(z), averaged over matched blocks in world."""
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in records:
        grouped[(row["world_id"], row["provenance"], row["rotation"])].append(
            float(row["vulnerability"])
        )
    by_world: dict[str, list[float]] = defaultdict(list)
    for (world, _, _), values in grouped.items():
        if len(values) != len(ORDERS) * len(REFERENCES):
            raise ValueError("incomplete rewrite-instability block")
        by_world[world].append(max(values) - min(values))
    return {world: float(np.mean(values)) for world, values in by_world.items()}


def provenance_decomposition(records: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for index, condition in enumerate(("other_agent", "irrelevant_object")):
        output[f"{condition}_minus_generic"] = {}
        for offset, field in enumerate(("vulnerability", "n_focal", "n_queried_belief", "n_reality", "n_neutral", "hidden_failure")):
            contrast = paired_world_contrast(
                records,
                lambda row, condition=condition: row["provenance"] == condition,
                lambda row: row["provenance"] == "generic",
                field,
            )
            output[f"{condition}_minus_generic"][field] = interval(contrast, seed + index * 1000 + offset * 79, resamples)
    return output


def prevalence(records: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for index, field in enumerate(("pairwise_correct", "full_set_correct", "hidden_failure", "vulnerability")):
        values = world_scalar(records, lambda _: True, field)
        result[field] = interval(values, seed + index * 131, resamples)
    winner_counts = Counter(row["winner"] for row in records)
    result["winner_distribution"] = {role: winner_counts[role] / len(records) for role in ROLES}
    return result


def stratified_language(records: list[dict[str, Any]], field: str, seed: int, resamples: int) -> dict[str, Any]:
    output = {}
    for index, value in enumerate(sorted({row[field] for row in records})):
        subset = [row for row in records if row[field] == value]
        effects, _ = language_effects(subset, seed + index * 1009, resamples)
        output[value] = effects
    return output


def model_report(rows: list[dict[str, str]], seed: int, resamples: int) -> dict[str, Any]:
    records = [annotate(row) for row in rows]
    language, _ = language_effects(records, seed, resamples)
    rho_values = composition_by_world(records)
    composition = interval(rho_values, seed + 3000, resamples)
    pack_signs: dict[str, float] = {}
    for pack in sorted({row["lexical_pack_id"] for row in records}):
        worlds = {row["world_id"] for row in records if row["lexical_pack_id"] == pack}
        pack_signs[pack] = float(np.mean([rho_values[world] for world in worlds]))
    nonzero_sign = math.copysign(1.0, composition["estimate"]) if composition["estimate"] else 0.0
    pack_consistent = nonzero_sign != 0 and all(math.copysign(1.0, value) == nonzero_sign for value in pack_signs.values() if value != 0)
    composition["lexical_pack_estimates"] = pack_signs
    composition["all_lexical_packs_same_direction"] = pack_consistent
    composition["promotable"] = (composition["ci_low"] > 0 or composition["ci_high"] < 0) and pack_consistent
    rewrite_instability = interval(
        rewrite_instability_by_world(records), seed + 3500, resamples
    )
    rewrite_instability["definition"] = (
        "mean within world of max_z vulnerability minus min_z vulnerability "
        "over the four matched language realizations"
    )
    expected = {
        "event_first_positive": language["event_first_minus_belief_first"]["ci_low"] > 0 and language["event_first_minus_belief_first"]["holm_adjusted_p"] < 0.05,
        "controlled_pronoun_negative": language["controlled_pronoun_minus_explicit_name"]["ci_high"] < 0 and language["controlled_pronoun_minus_explicit_name"]["holm_adjusted_p"] < 0.05,
    }
    return {
        "precision": sorted({row["model_precision"] for row in rows}),
        "evidence_tier": sorted({row["score_evidence_tier"] for row in rows}),
        "prevalence": prevalence(records, seed + 1000, resamples),
        "language_primary": language,
        "language_by_event_schema": stratified_language(records, "event_schema", seed + 5000, resamples),
        "language_by_lexical_pack": stratified_language(records, "lexical_pack_id", seed + 9000, resamples),
        "provenance_descriptive": provenance_decomposition(records, seed + 15000, resamples),
        "order_by_reference_composition": composition,
        "rewrite_instability_R": rewrite_instability,
        "frozen_language_gate_checks": expected,
        "at_least_one_language_axis_confirmed": any(expected.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-scores", required=True)
    parser.add_argument("--llama-scores", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    manifest = Path(args.manifest)
    if sha256(manifest) != args.expected_manifest_sha256:
        raise ValueError("manifest hash mismatch")
    qwen_rows = read_csv(Path(args.qwen_scores))
    llama_rows = read_csv(Path(args.llama_scores))
    validate(qwen_rows, args.expected_manifest_sha256)
    validate(llama_rows, args.expected_manifest_sha256)
    models = {
        "qwen25_7b_instruct": model_report(qwen_rows, args.seed, args.bootstrap_resamples),
        "llama32_3b_instruct": model_report(llama_rows, args.seed + 30000, args.bootstrap_resamples),
    }
    both_hidden = all(report["prevalence"]["hidden_failure"]["ci_low"] > 0 for report in models.values())
    any_language = any(report["at_least_one_language_axis_confirmed"] for report in models.values())
    output = {
        "decision": (
            "candidate_set_gap_and_language_axis_confirmed"
            if both_hidden and any_language
            else "candidate_set_gap_without_confirmed_language_axis"
            if both_hidden
            else "synthetic_candidate_set_gate_failed"
        ),
        "complete": True,
        "manifest": {"path": str(manifest), "sha256": args.expected_manifest_sha256},
        "protocol": {"path": args.protocol, "sha256": sha256(Path(args.protocol))},
        "inputs": {
            "qwen": {"path": args.qwen_scores, "sha256": sha256(Path(args.qwen_scores))},
            "llama": {"path": args.llama_scores, "sha256": sha256(Path(args.llama_scores))},
        },
        "independent_sampling_unit": "world_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "multiple_comparison_control": "Holm across the two frozen language-axis tests within model",
        "models": models,
        "cross_model_gates": {
            "hidden_failure_detected_both_models": both_hidden,
            "at_least_one_frozen_language_axis_confirmed_any_model": any_language,
            "provenance_direction_confirmatory": False,
        },
        "allowed_now": "Report candidate-set failure, frozen rewrite tests, and named-model provenance heterogeneity.",
        "forbidden_now": "Do not revive the falsified Qwen-positive provenance law or infer internal routing.",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
