#!/usr/bin/env python3
"""Project legacy, generic-control, and generation evidence into one audit matrix."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROLES = ("queried_belief", "reality", "focal", "neutral")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def legacy_records(path: Path, cluster_field: str) -> list[dict[str, Any]]:
    output = []
    for row in read_csv(path):
        scores = {
            "queried_belief": float(row["queried_belief_logprob"]),
            "reality": float(row["reality_logprob"]),
            "focal": float(row["other_agent_logprob"]),
            "neutral": float(row["object_distractor_logprob"]),
        }
        output.append(annotated_record(row[cluster_field], scores))
    return output


def generic_records(path: Path) -> list[dict[str, Any]]:
    output = []
    for row in read_csv(path):
        scores = {
            "queried_belief": float(row["queried_belief_logprob"]),
            "reality": float(row["reality_logprob"]),
            "focal": float(row["provenance_rival_logprob"]),
            "neutral": float(row["neutral_filler_logprob"]),
        }
        record = annotated_record(row["world_id"], scores)
        record["condition"] = row["provenance_condition"]
        output.append(record)
    return output


def generation_records(path: Path) -> list[dict[str, Any]]:
    output = []
    for row in read_csv(path):
        scores = {
            "queried_belief": float(row["belief_logprob"]),
            "reality": float(row["reality_logprob"]),
            "focal": float(row["other_agent_logprob"]),
            "neutral": float(row["object_distractor_logprob"]),
        }
        record = annotated_record(row["crossed_item_id"], scores)
        record["generation_mapped"] = float(row["generation_mapping_status"] == "mapped_unique")
        record["generated_source"] = row["generation_mapped_source_kind"] if record["generation_mapped"] else "unmapped"
        record["generated_wrong_given_pairwise"] = float(
            bool(record["pairwise_correct"])
            and bool(record["generation_mapped"])
            and record["generated_source"] != "queried_belief"
        )
        output.append(record)
    return output


def annotated_record(cluster: str, scores: dict[str, float]) -> dict[str, Any]:
    winner = max(scores, key=scores.get)
    pairwise = scores["queried_belief"] > scores["reality"]
    full = winner == "queried_belief"
    return {
        "cluster": cluster,
        "pairwise_correct": float(pairwise),
        "full_set_correct": float(full),
        "hidden_failure": float(pairwise and not full),
        "vulnerability": max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"],
        "winner": winner,
    }


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    pairwise = sum(row["pairwise_correct"] for row in rows)
    values = {
        "pairwise_accuracy": pairwise / n,
        "full_set_accuracy": sum(row["full_set_correct"] for row in rows) / n,
        "hidden_failure_joint": sum(row["hidden_failure"] for row in rows) / n,
        "hidden_failure_given_pairwise_correct": ratio(sum(row["hidden_failure"] for row in rows), pairwise),
        "mean_vulnerability": sum(row["vulnerability"] for row in rows) / n,
    }
    for role in ROLES:
        values[f"winner_{role}_rate"] = sum(row["winner"] == role for row in rows) / n
    if "generation_mapped" in rows[0]:
        mapped = sum(row["generation_mapped"] for row in rows)
        values["generation_mapping_rate"] = mapped / n
        values["generated_wrong_given_pairwise_correct"] = ratio(
            sum(row["generated_wrong_given_pairwise"] for row in rows), pairwise
        )
        for source in ("queried_belief", "reality", "other_agent", "object_distractor", "unmapped"):
            values[f"generated_{source}_rate"] = sum(row["generated_source"] == source for row in rows) / n
    return values


def bootstrap(rows: list[dict[str, Any]], seed: int, resamples: int) -> dict[str, dict[str, float]]:
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[row["cluster"]].append(row)
    clusters = sorted(by_cluster)
    observed = metrics(rows)
    draws = {key: [] for key in observed}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
        for index in rng.integers(0, len(clusters), size=len(clusters)):
            sample.extend(by_cluster[clusters[int(index)]])
        values = metrics(sample)
        for key, value in values.items():
            if math.isfinite(value):
                draws[key].append(value)
    return {
        key: {
            "estimate": value,
            "ci_low": float(np.quantile(draws[key], 0.025)),
            "ci_high": float(np.quantile(draws[key], 0.975)),
            "n_clusters": len(clusters),
            "bootstrap_resamples": resamples,
        }
        for key, value in observed.items()
    }


def matrix_row(experiment: str, model: str, evidence_tier: str, records: list[dict[str, Any]], seed: int, resamples: int, note: str) -> tuple[dict[str, Any], dict[str, Any]]:
    report = bootstrap(records, seed, resamples)
    compact = {
        "experiment": experiment,
        "model": model,
        "n_rows": len(records),
        "n_clusters": len({row["cluster"] for row in records}),
        "pairwise_accuracy": report["pairwise_accuracy"]["estimate"],
        "pairwise_ci_low": report["pairwise_accuracy"]["ci_low"],
        "pairwise_ci_high": report["pairwise_accuracy"]["ci_high"],
        "full_set_accuracy": report["full_set_accuracy"]["estimate"],
        "full_set_ci_low": report["full_set_accuracy"]["ci_low"],
        "full_set_ci_high": report["full_set_accuracy"]["ci_high"],
        "hidden_failure_given_pairwise": report["hidden_failure_given_pairwise_correct"]["estimate"],
        "hidden_failure_ci_low": report["hidden_failure_given_pairwise_correct"]["ci_low"],
        "hidden_failure_ci_high": report["hidden_failure_given_pairwise_correct"]["ci_high"],
        "mean_vulnerability": report["mean_vulnerability"]["estimate"],
        "vulnerability_ci_low": report["mean_vulnerability"]["ci_low"],
        "vulnerability_ci_high": report["mean_vulnerability"]["ci_high"],
        "top_winner_type": max(ROLES, key=lambda role: report[f"winner_{role}_rate"]["estimate"]),
        "evidence_tier": evidence_tier,
        "boundary_note": note,
    }
    if "generation_mapping_rate" in report:
        compact["generation_mapping_rate"] = report["generation_mapping_rate"]["estimate"]
        compact["generated_wrong_given_pairwise"] = report["generated_wrong_given_pairwise_correct"]["estimate"]
        compact["generated_wrong_ci_low"] = report["generated_wrong_given_pairwise_correct"]["ci_low"]
        compact["generated_wrong_ci_high"] = report["generated_wrong_given_pairwise_correct"]["ci_high"]
    return compact, report


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--legacy-decision", default="results/coling2027/legacy_candidate_set_translation_20261008/translation_decision.json")
    parser.add_argument("--stage44", default="runs/stage44_linguistic_smoke_20260801/stage44_linguistic_full_scores.csv")
    parser.add_argument("--stage52", default="runs/stage52_independent_saturation_20260804/stage52_independent_saturation_scores.csv")
    parser.add_argument("--generic-qwen", default="runs/coling2027_generic_distractor_20261008/qwen25_7b_instruct_8bit_scores.csv")
    parser.add_argument("--generic-llama", default="runs/coling2027_generic_distractor_20261008/llama32_3b_instruct_fp16_scores.csv")
    parser.add_argument("--generation-qwen", default="runs/stage77_qwen25_greedy_generation_20261001/qwen25_greedy_generations.csv")
    parser.add_argument("--generation-llama", default="runs/coling2027_typed_generation_bridge_20261008/llama32_3b_greedy_generations.csv")
    args = parser.parse_args()
    specs = [
        ("Stage44 rewrites", "Qwen2.5-7B-Instruct", "retrospective", legacy_records(Path(args.stage44), "parent_stimulus_id"), "Redirected synthetic prompts; Stage45 overlaps and is excluded."),
        ("Stage52 compound", "Qwen2.5-7B-Instruct", "held_out_compound", legacy_records(Path(args.stage52), "crossed_item_id"), "Composition is indexed to queried-belief vulnerability."),
        ("Generic control", "Qwen2.5-7B-Instruct", "prospective_partial", generic_records(Path(args.generic_qwen)), "Qwen 8-bit profile."),
        ("Generic control", "Llama-3.2-3B-Instruct", "prospective_final", generic_records(Path(args.generic_llama)), "Llama float16 profile."),
        ("Generation bridge", "Qwen2.5-7B-Instruct", "partial_interface_bridge", generation_records(Path(args.generation_qwen)), "Synthetic redirected prompts; not natural benchmark generation."),
        ("Generation bridge", "Llama-3.2-3B-Instruct", "partial_interface_bridge", generation_records(Path(args.generation_llama)), "Synthetic redirected prompts; output gate does not pass for Llama."),
    ]
    matrix: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}
    for index, (experiment, model, tier, records, note) in enumerate(specs):
        row, report = matrix_row(experiment, model, tier, records, args.seed + index * 1000, args.bootstrap_resamples, note)
        matrix.append(row)
        detail[f"{experiment}::{model}"] = report
    legacy_path = Path(args.legacy_decision)
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    matrix_path = output_dir / "unified_evidence_matrix.csv"
    write_csv(matrix_path, matrix)
    verdict = {
        "decision": "experiment0_unified_reanalysis_complete",
        "analysis_status": "mixed_retrospective_prospective_evidence_projection",
        "independent_sampling_units": {
            "Stage44 rewrites": "parent_stimulus_id",
            "Stage52 compound": "crossed_item_id",
            "Generic control": "world_id",
            "Generation bridge": "crossed_item_id",
        },
        "bootstrap_resamples": args.bootstrap_resamples,
        "matrix": {"path": str(matrix_path), "sha256": sha256(matrix_path)},
        "inputs": {path: sha256(Path(path)) for path in (args.stage44, args.stage52, args.generic_qwen, args.generic_llama, args.generation_qwen, args.generation_llama)},
        "rows": matrix,
        "intervals": detail,
        "rewrite_effects": legacy["stage44_contrasts"],
        "composition": legacy["stage52_composition"],
        "stage45_independence_status": "excluded_because_identity_overlap_with_stage44",
        "allowed_now": "Use the matrix as a claim-indexed projection of existing evidence, with tier labels intact.",
        "forbidden_now": "Do not call Stage45 independent, call the generation bridge naturalistic, or call vulnerability subadditive when only the historical accessibility-cost estimand was subadditive.",
    }
    verdict_path = output_dir / "experiment0_decision.json"
    verdict_path.parent.mkdir(parents=True, exist_ok=True)
    verdict_path.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"decision": verdict["decision"], "matrix": str(matrix_path), "verdict": str(verdict_path), "n_rows": len(matrix)}, indent=2))


if __name__ == "__main__":
    main()
