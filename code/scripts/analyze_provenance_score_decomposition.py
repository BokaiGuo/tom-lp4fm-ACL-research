#!/usr/bin/env python3
"""Decompose the matched provenance effect into observable score shifts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


ROLES = ("belief", "reality", "focal", "neutral")
FIELDS = {
    "belief": "queried_belief_logprob",
    "reality": "reality_logprob",
    "focal": "provenance_rival_logprob",
    "neutral": "neutral_filler_logprob",
}
METRICS = (
    "focal_shift",
    "belief_shift",
    "belief_suppression",
    "reality_shift",
    "neutral_shift",
    "margin_shift",
)
SPLIT_SALT = "20261008-p3-decomposition"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def logsumexp(values: Iterable[float]) -> float:
    values = tuple(values)
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def candidate_set(row: dict[str, str]) -> str:
    values = json.loads(row["candidate_answers_json"])
    return " | ".join(sorted(values.values()))


def normalized_scores(row: dict[str, str]) -> dict[str, float]:
    scores = {role: float(row[field]) for role, field in FIELDS.items()}
    normalizer = logsumexp(scores.values())
    return {role: score - normalizer for role, score in scores.items()}


def validate(rows: list[dict[str, str]], manifest_hash: str) -> None:
    if len(rows) != 2880:
        raise ValueError(f"expected 2880 rows, found {len(rows)}")
    if len({row["stimulus_id"] for row in rows}) != len(rows):
        raise ValueError("stimulus IDs are not unique")
    if {row["manifest_sha256"] for row in rows} != {manifest_hash}:
        raise ValueError("score rows do not match the frozen manifest")
    conditions = {row["provenance_condition"] for row in rows}
    if conditions != {"other_agent", "irrelevant_object", "generic_mention"}:
        raise ValueError(f"unexpected provenance conditions: {conditions}")


def block_records(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["world_id"], row["lexical_rotation_id"], row["surface_realization"])
        groups[key][row["provenance_condition"]] = row

    output: list[dict[str, object]] = []
    for (world, rotation, surface), conditions in sorted(groups.items()):
        if set(conditions) != {"other_agent", "irrelevant_object", "generic_mention"}:
            raise ValueError(f"{world}/{rotation}/{surface}: incomplete matched block")
        agent_row = conditions["other_agent"]
        generic_row = conditions["generic_mention"]
        if agent_row["candidate_answers_json"] != generic_row["candidate_answers_json"]:
            raise ValueError(f"{world}/{rotation}/{surface}: candidate strings changed")
        agent = normalized_scores(agent_row)
        generic = normalized_scores(generic_row)
        shifts = {role: agent[role] - generic[role] for role in ROLES}
        record: dict[str, object] = {
            "world_id": world,
            "rotation": rotation,
            "surface": surface,
            "template_family": agent_row["template_family"],
            "candidate_set": candidate_set(agent_row),
            "focal_shift": shifts["focal"],
            "belief_shift": shifts["belief"],
            "belief_suppression": -shifts["belief"],
            "reality_shift": shifts["reality"],
            "neutral_shift": shifts["neutral"],
            "margin_shift": shifts["focal"] - shifts["belief"],
        }
        if not math.isclose(
            float(record["margin_shift"]),
            float(record["focal_shift"]) + float(record["belief_suppression"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise AssertionError("exact margin decomposition failed")
        output.append(record)
    if len(output) != 960:
        raise ValueError(f"expected 960 matched blocks, found {len(output)}")
    return output


def world_means(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[str(record["world_id"])].append(record)
    output: dict[str, dict[str, float]] = {}
    counts = {len(rows) for rows in grouped.values()}
    if not counts or len(counts) != 1:
        raise ValueError(f"unequal matched-block counts across worlds: {sorted(counts)}")
    for world, rows in grouped.items():
        output[world] = {
            metric: float(np.mean([float(row[metric]) for row in rows]))
            for metric in METRICS
        }
    return output


def interval(values: np.ndarray, seed: int, resamples: int) -> dict[str, float | int]:
    if values.size == 0:
        raise ValueError("cannot bootstrap an empty set")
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
        "bootstrap_resamples": int(resamples),
    }


def summarize_worlds(
    means: dict[str, dict[str, float]], worlds: list[str], seed: int, resamples: int
) -> dict[str, dict[str, float | int]]:
    return {
        metric: interval(
            np.asarray([means[world][metric] for world in worlds], dtype=np.float64),
            seed + index * 101,
            resamples,
        )
        for index, metric in enumerate(METRICS)
    }


def stratum_summary(
    records: list[dict[str, object]], field: str, seed: int, resamples: int
) -> dict[str, dict[str, dict[str, float | int]]]:
    output = {}
    for index, value in enumerate(sorted({str(record[field]) for record in records})):
        selected = [record for record in records if str(record[field]) == value]
        means = world_means(selected)
        output[value] = summarize_worlds(
            means, sorted(means), seed + index * 1009, resamples
        )
    return output


def split_worlds(records: list[dict[str, object]]) -> dict[str, list[str]]:
    metadata: dict[str, tuple[str, str]] = {}
    for record in records:
        world = str(record["world_id"])
        pair = (str(record["template_family"]), str(record["candidate_set"]))
        if world in metadata and metadata[world] != pair:
            raise ValueError(f"{world}: inconsistent split stratum")
        metadata[world] = pair
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for world, pair in metadata.items():
        strata[pair].append(world)

    split = {"discovery": [], "confirmation": []}
    for pair, worlds in sorted(strata.items()):
        if len(worlds) != 10:
            raise ValueError(f"stratum {pair}: expected 10 worlds, found {len(worlds)}")
        ordered = sorted(
            worlds,
            key=lambda world: hashlib.sha256(
                f"{SPLIT_SALT}|{world}".encode("utf-8")
            ).hexdigest(),
        )
        split["discovery"].extend(ordered[:7])
        split["confirmation"].extend(ordered[7:])
    return {key: sorted(value) for key, value in split.items()}


def paired_interaction(
    qwen: dict[str, dict[str, float]],
    llama: dict[str, dict[str, float]],
    worlds: list[str],
    seed: int,
    resamples: int,
) -> dict[str, dict[str, float | int]]:
    if not set(worlds) <= set(qwen) or not set(worlds) <= set(llama):
        raise ValueError("paired interaction worlds are not shared")
    return {
        metric: interval(
            np.asarray(
                [qwen[world][metric] - llama[world][metric] for world in worlds],
                dtype=np.float64,
            ),
            seed + index * 313,
            resamples,
        )
        for index, metric in enumerate(METRICS)
    }


def candidate_carrier(
    full: dict[str, dict[str, float | int]],
    discovery: dict[str, dict[str, float | int]],
    confirmation: dict[str, dict[str, float | int]],
    strata: dict[str, dict[str, dict[str, dict[str, float | int]]]],
    metric: str,
) -> dict[str, object]:
    full_estimate = float(full[metric]["estimate"])
    sign = 1 if full_estimate > 0 else -1 if full_estimate < 0 else 0
    full_resolved = (
        float(full[metric]["ci_low"]) > 0 or float(full[metric]["ci_high"]) < 0
    )
    confirmation_resolved = (
        float(confirmation[metric]["ci_low"]) > 0
        or float(confirmation[metric]["ci_high"]) < 0
    )
    split_same_sign = bool(
        np.sign(float(discovery[metric]["estimate"])) == sign
        and np.sign(float(confirmation[metric]["estimate"])) == sign
    )
    surface_template_same_sign = all(
        np.sign(float(entry[metric]["estimate"])) == sign
        for kind in ("surface", "template_family")
        for entry in strata[kind].values()
    )
    passed = bool(
        sign != 0
        and full_resolved
        and confirmation_resolved
        and split_same_sign
        and surface_template_same_sign
    )
    return {
        "pass": passed,
        "full_interval_excludes_zero": full_resolved,
        "confirmation_interval_excludes_zero": confirmation_resolved,
        "discovery_confirmation_same_sign": split_same_sign,
        "surface_and_template_same_sign": surface_template_same_sign,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-scores", type=Path, required=True)
    parser.add_argument("--llama-scores", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    expected_manifest = "57d44d193df95d639f99611277a72ddeab5358cfec5dd36ab65e84842f0df546"
    expected_scores = {
        "qwen": "238732bb3c7d3361b4d1e1527f93bfbf87c6ef5c80cac3b17ac9314695241b75",
        "llama": "1bb3db533db9901b23da48e6071679865e32e0c531dcab33c5e7114811ec5252",
    }
    if sha256(args.manifest) != expected_manifest:
        raise ValueError("manifest hash mismatch")
    if sha256(args.qwen_scores) != expected_scores["qwen"]:
        raise ValueError("Qwen score hash mismatch")
    if sha256(args.llama_scores) != expected_scores["llama"]:
        raise ValueError("Llama score hash mismatch")

    all_records: dict[str, list[dict[str, object]]] = {}
    all_means: dict[str, dict[str, dict[str, float]]] = {}
    model_results: dict[str, object] = {}
    frozen_split: dict[str, list[str]] | None = None
    for model_index, (model, path) in enumerate(
        (("qwen", args.qwen_scores), ("llama", args.llama_scores))
    ):
        rows = read_csv(path)
        validate(rows, expected_manifest)
        records = block_records(rows)
        means = world_means(records)
        split = split_worlds(records)
        if frozen_split is None:
            frozen_split = split
        elif split != frozen_split:
            raise ValueError("model files produced different frozen splits")
        full_worlds = sorted(means)
        full = summarize_worlds(
            means, full_worlds, args.seed + model_index * 10000, args.bootstrap_resamples
        )
        discovery = summarize_worlds(
            means,
            split["discovery"],
            args.seed + model_index * 10000 + 1000,
            args.bootstrap_resamples,
        )
        confirmation = summarize_worlds(
            means,
            split["confirmation"],
            args.seed + model_index * 10000 + 2000,
            args.bootstrap_resamples,
        )
        strata = {
            "surface": stratum_summary(
                records,
                "surface",
                args.seed + model_index * 10000 + 3000,
                args.bootstrap_resamples,
            ),
            "template_family": stratum_summary(
                records,
                "template_family",
                args.seed + model_index * 10000 + 4000,
                args.bootstrap_resamples,
            ),
            "candidate_set": stratum_summary(
                records,
                "candidate_set",
                args.seed + model_index * 10000 + 5000,
                args.bootstrap_resamples,
            ),
        }
        carrier = {
            metric: candidate_carrier(full, discovery, confirmation, strata, metric)
            for metric in ("focal_shift", "belief_suppression")
        }
        model_results[model] = {
            "full": full,
            "discovery": discovery,
            "confirmation": confirmation,
            "strata": strata,
            "candidate_behavioral_carrier": carrier,
        }
        all_records[model] = records
        all_means[model] = means

    assert frozen_split is not None
    interaction = {
        split_name: paired_interaction(
            all_means["qwen"],
            all_means["llama"],
            worlds,
            args.seed + 30000 + index * 1000,
            args.bootstrap_resamples,
        )
        for index, (split_name, worlds) in enumerate(
            (
                ("full", sorted(all_means["qwen"])),
                ("discovery", frozen_split["discovery"]),
                ("confirmation", frozen_split["confirmation"]),
            )
        )
    }

    output = {
        "decision": "observable_score_decomposition_only",
        "complete": True,
        "protocol_frozen_before_component_analysis": True,
        "inputs": {
            "manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
            "qwen_scores": {
                "path": str(args.qwen_scores),
                "sha256": sha256(args.qwen_scores),
            },
            "llama_scores": {
                "path": str(args.llama_scores),
                "sha256": sha256(args.llama_scores),
            },
            "protocol": {"path": str(args.protocol), "sha256": sha256(args.protocol)},
        },
        "independent_sampling_unit": "world",
        "score_normalization": "within-row candidate-set log-softmax",
        "n_matched_blocks_per_model": 960,
        "split": {
            "salt": SPLIT_SALT,
            "n_discovery": len(frozen_split["discovery"]),
            "n_confirmation": len(frozen_split["confirmation"]),
            **frozen_split,
        },
        "models": model_results,
        "qwen_minus_llama_interaction": interaction,
        "allowed_now": (
            "Describe resolved score-component shifts as behavioral carriers and use them "
            "to preregister a new-schema prediction."
        ),
        "forbidden_now": (
            "Do not call score shifts an internal mechanism, architecture explanation, "
            "or model-family law."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
