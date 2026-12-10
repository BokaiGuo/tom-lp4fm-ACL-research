#!/usr/bin/env python3
"""Analyze prospective new-schema provenance-factorial replication scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROLES = ("queried_belief", "reality", "focal", "neutral")
METRICS = ("focal_shift", "belief_suppression", "margin_shift", "reality_shift", "neutral_shift")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def logsumexp(values: Iterable[float]) -> float:
    values = tuple(values)
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def normalized(row: dict[str, str]) -> dict[str, float]:
    values = {role: float(row[f"{role}_logprob"]) for role in ROLES}
    denominator = logsumexp(values.values())
    return {role: value - denominator for role, value in values.items()}


def validate(rows: list[dict[str, str]], manifest_hash: str) -> None:
    if len(rows) != 6144 or len({row["stimulus_id"] for row in rows}) != 6144:
        raise ValueError("expected 6,144 unique score rows")
    if {row["manifest_sha256"] for row in rows} != {manifest_hash}:
        raise ValueError("score rows do not match frozen manifest")
    if len({row["world_id"] for row in rows}) != 96:
        raise ValueError("expected 96 worlds")


def block_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (
            row["world_id"],
            row["query_relevance"],
            row["assertion_status"],
            row["lexical_rotation_id"],
            row["surface_realization"],
        )
        groups[key][row["provenance_condition"]] = row
    output = []
    for key, conditions in sorted(groups.items()):
        if set(conditions) != {"other_agent", "generic_mention"}:
            raise ValueError(f"{key}: incomplete provenance pair")
        agent, generic = conditions["other_agent"], conditions["generic_mention"]
        if agent["candidate_answers_json"] != generic["candidate_answers_json"]:
            raise ValueError(f"{key}: candidate strings changed")
        az, gz = normalized(agent), normalized(generic)
        focal = az["focal"] - gz["focal"]
        belief_suppression = gz["queried_belief"] - az["queried_belief"]
        output.append(
            {
                "world_id": key[0],
                "query_relevance": key[1],
                "assertion_status": key[2],
                "rotation": key[3],
                "surface": key[4],
                "event_schema": agent["event_schema"],
                "focal_shift": focal,
                "belief_suppression": belief_suppression,
                "margin_shift": focal + belief_suppression,
                "reality_shift": az["reality"] - gz["reality"],
                "neutral_shift": az["neutral"] - gz["neutral"],
                "agent_focal_winner": float(agent["predicted_role"] == "focal"),
                "generic_focal_winner": float(generic["predicted_role"] == "focal"),
                "agent_hidden_failure": float(
                    agent["binary_correct"] == "1" and agent["full_set_correct"] == "0"
                ),
                "generic_hidden_failure": float(
                    generic["binary_correct"] == "1" and generic["full_set_correct"] == "0"
                ),
            }
        )
    if len(output) != 3072:
        raise ValueError(f"expected 3,072 matched blocks, found {len(output)}")
    return output


def world_means(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[row["world_id"]].append(row)
    return {
        world: {
            metric: float(np.mean([float(row[metric]) for row in rows]))
            for metric in METRICS
        }
        for world, rows in grouped.items()
    }


def interval(values: np.ndarray, seed: int, resamples: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        values.size, np.full(values.size, 1.0 / values.size), size=resamples
    )
    draws = weights @ values / values.size
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_worlds": int(values.size),
        "bootstrap_resamples": resamples,
    }


def summarize(records: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    means = world_means(records)
    worlds = sorted(means)
    return {
        metric: interval(
            np.asarray([means[world][metric] for world in worlds]),
            seed + index * 101,
            resamples,
        )
        for index, metric in enumerate(METRICS)
    }


def strata(
    records: list[dict[str, Any]], field: str, seed: int, resamples: int
) -> dict[str, Any]:
    return {
        value: summarize(
            [row for row in records if row[field] == value],
            seed + index * 1009,
            resamples,
        )
        for index, value in enumerate(sorted({row[field] for row in records}))
    }


def primary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in records
        if row["query_relevance"] == "relevant" and row["assertion_status"] == "direct"
    ]


def leave_one_out(records: list[dict[str, Any]]) -> dict[str, float]:
    means = world_means(records)
    worlds = sorted(means)
    output = {}
    for metric in ("focal_shift", "belief_suppression", "margin_shift"):
        values = np.asarray([means[world][metric] for world in worlds])
        loo = (values.sum() - values) / (values.size - 1)
        output[metric] = {"min": float(loo.min()), "max": float(loo.max())}
    return output


def paired_interaction(
    qwen_records: list[dict[str, Any]],
    llama_records: list[dict[str, Any]],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    qwen, llama = world_means(primary(qwen_records)), world_means(primary(llama_records))
    worlds = sorted(qwen)
    if worlds != sorted(llama):
        raise ValueError("models do not share primary worlds")
    return {
        metric: interval(
            np.asarray([qwen[world][metric] - llama[world][metric] for world in worlds]),
            seed + index * 313,
            resamples,
        )
        for index, metric in enumerate(("focal_shift", "belief_suppression", "margin_shift"))
    }


def model_report(records: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, Any]:
    cells = {}
    for relevance in ("relevant", "irrelevant"):
        cells[relevance] = {}
        for assertion in ("direct", "reportative"):
            selected = [
                row
                for row in records
                if row["query_relevance"] == relevance and row["assertion_status"] == assertion
            ]
            cells[relevance][assertion] = summarize(
                selected, seed + len(cells) * 1000 + (assertion == "reportative") * 100, resamples
            )
    selected = primary(records)
    return {
        "primary_relevant_direct": summarize(selected, seed, resamples),
        "primary_by_event_schema": strata(selected, "event_schema", seed + 2000, resamples),
        "primary_by_surface": strata(selected, "surface", seed + 3000, resamples),
        "factorial_cells": cells,
        "leave_one_world_out": leave_one_out(selected),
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
    qwen_rows, llama_rows = read_csv(Path(args.qwen_scores)), read_csv(Path(args.llama_scores))
    validate(qwen_rows, args.expected_manifest_sha256)
    validate(llama_rows, args.expected_manifest_sha256)
    records = {"qwen": block_records(qwen_rows), "llama": block_records(llama_rows)}
    reports = {
        "qwen": model_report(records["qwen"], args.seed, args.bootstrap_resamples),
        "llama": model_report(records["llama"], args.seed + 10000, args.bootstrap_resamples),
    }
    interaction = paired_interaction(
        records["qwen"], records["llama"], args.seed + 20000, args.bootstrap_resamples
    )
    qwen_primary = reports["qwen"]["primary_relevant_direct"]
    llama_primary = reports["llama"]["primary_relevant_direct"]
    directional = {
        **{f"qwen_{metric}_positive": qwen_primary[metric]["ci_low"] > 0 for metric in ("focal_shift", "belief_suppression", "margin_shift")},
        **{f"llama_{metric}_negative": llama_primary[metric]["ci_high"] < 0 for metric in ("focal_shift", "belief_suppression", "margin_shift")},
        **{f"interaction_{metric}_positive": interaction[metric]["ci_low"] > 0 for metric in ("focal_shift", "belief_suppression", "margin_shift")},
    }
    robust = {}
    for model, sign in (("qwen", 1), ("llama", -1)):
        report = reports[model]
        robust[f"{model}_schema_margin_direction"] = all(
            sign * value["margin_shift"]["estimate"] > 0
            for value in report["primary_by_event_schema"].values()
        )
        robust[f"{model}_surface_margin_direction"] = all(
            sign * value["margin_shift"]["estimate"] > 0
            for value in report["primary_by_surface"].values()
        )
        loo = report["leave_one_world_out"]["margin_shift"]
        robust[f"{model}_leave_one_world_out_margin_direction"] = (
            loo["min"] > 0 if sign > 0 else loo["max"] < 0
        )
    all_primary = all(directional.values())
    all_robust = all(robust.values())
    any_model_margin = (
        qwen_primary["margin_shift"]["ci_low"] > 0
        or llama_primary["margin_shift"]["ci_high"] < 0
    )
    decision = (
        "sign_reversal_independently_replicated"
        if all_primary and all_robust
        else "partial_or_factorial_boundary"
        if any_model_margin
        else "frozen_sign_prediction_falsified"
    )
    output = {
        "decision": decision,
        "complete": True,
        "manifest": {"path": str(manifest), "sha256": args.expected_manifest_sha256},
        "protocol": {"path": args.protocol, "sha256": sha256(Path(args.protocol))},
        "inputs": {
            "qwen": {"path": args.qwen_scores, "sha256": sha256(Path(args.qwen_scores))},
            "llama": {"path": args.llama_scores, "sha256": sha256(Path(args.llama_scores))},
        },
        "independent_sampling_unit": "world_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "models": reports,
        "qwen_minus_llama_primary_interaction": interaction,
        "directional_gate_checks": directional,
        "robustness_gate_checks": robust,
        "primary_gate_pass": all_primary,
        "full_replication_gate_pass": all_primary and all_robust,
        "allowed_now": (
            "Report a prospective named-checkpoint behavioral sign-reversal replication."
            if all_primary and all_robust
            else "Report the resolved model/cell boundaries without an independent replication claim."
        ),
        "forbidden_now": (
            "Do not infer source routing, architectural cause, human-like ToM, or model-family universality."
        ),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
