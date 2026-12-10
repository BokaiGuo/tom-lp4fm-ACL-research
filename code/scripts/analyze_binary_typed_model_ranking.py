#!/usr/bin/env python3
"""Test whether binary and typed accuracy reverse two named model rankings."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(row: dict[str, str]) -> tuple[int, int]:
    values = {role: float(row[f"{role}_logprob"]) for role in ROLES}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"non-finite score in {row['stimulus_id']}")
    binary = values["queried_belief"] > values["reality"]
    typed = values["queried_belief"] > max(
        value for role, value in values.items() if role != "queried_belief"
    )
    if typed and not binary:
        raise ValueError(f"typed/binary nesting violation in {row['stimulus_id']}")
    return int(binary), int(typed)


def paired_world_records(
    qwen_rows: list[dict[str, str]], llama_rows: list[dict[str, str]]
) -> list[dict[str, Any]]:
    qwen = {row["stimulus_id"]: row for row in qwen_rows}
    llama = {row["stimulus_id"]: row for row in llama_rows}
    if len(qwen) != len(qwen_rows) or len(llama) != len(llama_rows):
        raise ValueError("duplicate stimulus IDs")
    if set(qwen) != set(llama):
        raise ValueError("model stimulus IDs do not align")
    if any(qwen[key]["prompt_sha256"] != llama[key]["prompt_sha256"] for key in qwen):
        raise ValueError("model prompt hashes do not align")

    by_world: dict[str, list[str]] = defaultdict(list)
    for stimulus_id, row in qwen.items():
        by_world[row["crossed_item_id"]].append(stimulus_id)
    output: list[dict[str, Any]] = []
    for world, ids in sorted(by_world.items()):
        q_metrics = [classify(qwen[item]) for item in ids]
        l_metrics = [classify(llama[item]) for item in ids]
        n = len(ids)
        output.append(
            {
                "crossed_item_id": world,
                "n_rows": n,
                "qwen_binary_n": sum(value[0] for value in q_metrics),
                "qwen_typed_n": sum(value[1] for value in q_metrics),
                "llama_binary_n": sum(value[0] for value in l_metrics),
                "llama_typed_n": sum(value[1] for value in l_metrics),
            }
        )
    return output


def aggregate(worlds: list[dict[str, Any]]) -> dict[str, float]:
    total = sum(row["n_rows"] for row in worlds)
    q_binary = sum(row["qwen_binary_n"] for row in worlds) / total
    q_typed = sum(row["qwen_typed_n"] for row in worlds) / total
    l_binary = sum(row["llama_binary_n"] for row in worlds) / total
    l_typed = sum(row["llama_typed_n"] for row in worlds) / total
    return {
        "qwen_binary_accuracy": q_binary,
        "qwen_typed_accuracy": q_typed,
        "llama_binary_accuracy": l_binary,
        "llama_typed_accuracy": l_typed,
        "qwen_minus_llama_binary": q_binary - l_binary,
        "qwen_minus_llama_typed": q_typed - l_typed,
    }


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def bootstrap(
    worlds: list[dict[str, Any]], seed: int, resamples: int
) -> tuple[dict[str, dict[str, float]], float]:
    observed = aggregate(worlds)
    values = {key: [] for key in observed}
    reversal = 0
    rng = random.Random(seed)
    for _ in range(resamples):
        sample = rng.choices(worlds, k=len(worlds))
        metrics = aggregate(sample)
        for key, value in metrics.items():
            values[key].append(value)
        reversal += int(
            metrics["qwen_minus_llama_binary"] < 0.0
            and metrics["qwen_minus_llama_typed"] > 0.0
        )
    intervals = {
        key: {
            "estimate": observed[key],
            "ci_low": percentile(samples, 0.025),
            "ci_high": percentile(samples, 0.975),
        }
        for key, samples in values.items()
    }
    return intervals, reversal / resamples


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-scores", required=True)
    parser.add_argument("--llama-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    qwen_path = Path(args.qwen_scores)
    llama_path = Path(args.llama_scores)
    qwen_rows = read_csv(qwen_path)
    llama_rows = read_csv(llama_path)
    worlds = paired_world_records(qwen_rows, llama_rows)
    intervals, reversal_probability = bootstrap(
        worlds, args.seed, args.bootstrap_resamples
    )
    binary = intervals["qwen_minus_llama_binary"]
    typed = intervals["qwen_minus_llama_typed"]
    gate = (
        binary["estimate"] < 0.0
        and typed["estimate"] > 0.0
        and typed["ci_low"] > 0.0
        and reversal_probability >= 0.90
    )
    separation_without_robust_reversal = (
        binary["ci_low"] <= 0.0 <= binary["ci_high"]
        and typed["ci_low"] > 0.0
        and not gate
    )
    if gate:
        decision = "binary_typed_named_checkpoint_ranking_reversal"
        allowed = (
            "State that binary and typed accuracy reverse the ordering of these two named "
            "checkpoints on the frozen exact-balanced manifest."
        )
    elif separation_without_robust_reversal:
        decision = "binary_near_tie_typed_named_checkpoint_separation"
        allowed = (
            "State that binary accuracy does not reliably order the two named checkpoints, "
            "whereas typed accuracy separates them on the frozen exact-balanced manifest."
        )
    else:
        decision = "binary_typed_named_checkpoint_ranking_not_distinct"
        allowed = "Report binary and typed rankings separately without a robust separation claim."
    report = {
        "decision": decision,
        "analysis_role": "retrospective_evaluation_consequence",
        "complete": (
            len(qwen_rows) == len(llama_rows) == 11520 and len(worlds) == 40
        ),
        "n_rows_per_model": len(qwen_rows),
        "n_worlds": len(worlds),
        "independent_sampling_unit": "crossed_item_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "metrics": intervals,
        "joint_rank_reversal_bootstrap_probability": reversal_probability,
        "gate_pass": gate,
        "secondary_separation_pass": separation_without_robust_reversal,
        "inputs": {
            "qwen": {"path": str(qwen_path), "sha256": sha256(qwen_path)},
            "llama": {"path": str(llama_path), "sha256": sha256(llama_path)},
        },
        "allowed_now": allowed,
        "forbidden_now": (
            "Do not infer model-family rankings, natural-benchmark ranking changes, or "
            "population-level superiority."
        ),
    }
    output = Path(args.output_dir)
    if "paper" in output.parts:
        raise ValueError("research analysis must not write into a manuscript directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "binary_typed_ranking_decision.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_csv(output / "world_level_binary_typed_ranking.csv", worlds)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
