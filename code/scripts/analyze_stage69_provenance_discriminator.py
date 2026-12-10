#!/usr/bin/env python3
"""Estimate matched provenance gains from query-aligned Stage 69 scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


PRESSURES = ("role_decoy", "object_decoy", "role_object_decoy")
PAIR_FIELDS = (
    "crossed_item_id",
    "linguistic_axis",
    "linguistic_arm",
    "lexical_rotation_id",
    "context_target_tokens",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(value for value in values if math.isfinite(value))
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def candidate_map(row: dict[str, str]) -> dict[str, str]:
    return json.loads(row["candidate_answers_json"])


def scores(row: dict[str, str]) -> dict[str, float]:
    return {
        "belief": float(row["queried_belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "agent": float(row["other_agent_logprob"]),
        "object": float(row["object_distractor_logprob"]),
    }


def matched_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        pressure = row["pressure_type"]
        if pressure not in PRESSURES:
            raise ValueError(f"unexpected pressure type: {pressure}")
        key = tuple(row[field] for field in PAIR_FIELDS)
        if pressure in groups[key]:
            raise ValueError(f"duplicate pressure cell for {key}: {pressure}")
        groups[key][pressure] = row

    records: list[dict[str, Any]] = []
    for key, cells in sorted(groups.items()):
        if set(cells) != set(PRESSURES):
            raise ValueError(f"incomplete pressure cells for {key}: {sorted(cells)}")
        mappings = {json.dumps(candidate_map(row), sort_keys=True) for row in cells.values()}
        if len(mappings) != 1:
            raise ValueError(f"candidate map changed across pressure cells for {key}")
        role = cells["role_decoy"]
        obj = cells["object_decoy"]
        joint = cells["role_object_decoy"]
        if role.get("other_agent_kind") != "other_agent":
            raise ValueError(f"role cell lacks active agent provenance for {key}")
        if obj.get("other_agent_kind") != "unused_location":
            raise ValueError(f"object cell lacks inactive agent control for {key}")
        if role.get("distractor_kind") != "unused_container":
            raise ValueError(f"role cell lacks inactive object control for {key}")
        if obj.get("distractor_kind") != "object_distractor":
            raise ValueError(f"object cell lacks active object provenance for {key}")

        role_scores = scores(role)
        object_scores = scores(obj)
        joint_scores = scores(joint)
        role_binary = role_scores["belief"] > role_scores["reality"]
        object_binary = object_scores["belief"] > object_scores["reality"]
        joint_binary = joint_scores["belief"] > joint_scores["reality"]
        records.append(
            {
                **dict(zip(PAIR_FIELDS, key, strict=True)),
                "role_binary": int(role_binary),
                "object_binary": int(object_binary),
                "joint_binary": int(joint_binary),
                "agent_role_capture": int(role_binary and role_scores["agent"] > role_scores["belief"]),
                "agent_control_capture": int(
                    object_binary and object_scores["agent"] > object_scores["belief"]
                ),
                "object_object_capture": int(
                    object_binary and object_scores["object"] > object_scores["belief"]
                ),
                "object_control_capture": int(
                    role_binary and role_scores["object"] > role_scores["belief"]
                ),
                "agent_role_margin": role_scores["agent"] - role_scores["belief"],
                "agent_control_margin": object_scores["agent"] - object_scores["belief"],
                "object_object_margin": object_scores["object"] - object_scores["belief"],
                "object_control_margin": role_scores["object"] - role_scores["belief"],
                "joint_agent_capture": int(
                    joint_binary and joint_scores["agent"] > joint_scores["belief"]
                ),
                "joint_object_capture": int(
                    joint_binary and joint_scores["object"] > joint_scores["belief"]
                ),
            }
        )
    return records


def ratio(rows: list[dict[str, Any]], numerator: str, denominator: str) -> float:
    den = sum(int(row[denominator]) for row in rows)
    if not den:
        return math.nan
    return sum(int(row[numerator]) for row in rows) / den


def mean(rows: list[dict[str, Any]], field: str) -> float:
    return sum(float(row[field]) for row in rows) / len(rows)


def statistics(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    agent_role_joint = sum(row["agent_role_capture"] for row in rows) / n
    agent_control_joint = sum(row["agent_control_capture"] for row in rows) / n
    object_active_joint = sum(row["object_object_capture"] for row in rows) / n
    object_control_joint = sum(row["object_control_capture"] for row in rows) / n
    agent_role_cond = ratio(rows, "agent_role_capture", "role_binary")
    agent_control_cond = ratio(rows, "agent_control_capture", "object_binary")
    object_active_cond = ratio(rows, "object_object_capture", "object_binary")
    object_control_cond = ratio(rows, "object_control_capture", "role_binary")
    return {
        "agent_active_joint": agent_role_joint,
        "agent_control_joint": agent_control_joint,
        "agent_joint_excess": agent_role_joint - agent_control_joint,
        "agent_active_conditional": agent_role_cond,
        "agent_control_conditional": agent_control_cond,
        "agent_conditional_excess": agent_role_cond - agent_control_cond,
        "agent_margin_gain": mean(rows, "agent_role_margin")
        - mean(rows, "agent_control_margin"),
        "object_active_joint": object_active_joint,
        "object_control_joint": object_control_joint,
        "object_joint_excess": object_active_joint - object_control_joint,
        "object_active_conditional": object_active_cond,
        "object_control_conditional": object_control_cond,
        "object_conditional_excess": object_active_cond - object_control_cond,
        "object_margin_gain": mean(rows, "object_object_margin")
        - mean(rows, "object_control_margin"),
    }


def cluster_intervals(
    rows: list[dict[str, Any]], seed: int, resamples: int
) -> dict[str, dict[str, float]]:
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_world[str(row["crossed_item_id"])].append(row)
    worlds = sorted(by_world)
    observed = statistics(rows)
    boot: dict[str, list[float]] = {key: [] for key in observed}
    rng = random.Random(seed)
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
        for world in rng.choices(worlds, k=len(worlds)):
            sample.extend(by_world[world])
        values = statistics(sample)
        for key, value in values.items():
            if math.isfinite(value):
                boot[key].append(value)
    return {
        key: {
            "estimate": value,
            "ci_low": percentile(boot[key], 0.025),
            "ci_high": percentile(boot[key], 0.975),
            "n_bootstrap_valid": len(boot[key]),
            "n_worlds": len(worlds),
        }
        for key, value in observed.items()
    }


def stratum_directions(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for length in sorted({str(row["context_target_tokens"]) for row in rows}):
        subset = [row for row in rows if str(row["context_target_tokens"]) == length]
        output[length] = statistics(subset)[field]
    return output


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


def analyze_model(
    model: str, path: Path, seed: int, resamples: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = read_csv(path)
    records = matched_records(source)
    intervals = cluster_intervals(records, seed, resamples)
    length_directions = stratum_directions(records, "agent_conditional_excess")
    gate = (
        intervals["agent_conditional_excess"]["ci_low"] > 0.05
        and intervals["agent_margin_gain"]["ci_low"] > 0.0
        and all(value > 0.0 for value in length_directions.values())
    )
    report = {
        "model": model,
        "input": str(path),
        "input_sha256": sha256(path),
        "n_score_rows": len(source),
        "n_matched_pressure_groups": len(records),
        "n_worlds": len({row["crossed_item_id"] for row in records}),
        "metrics": intervals,
        "agent_conditional_excess_by_context_length": length_directions,
        "reviewer_gate_pass": gate,
    }
    return report, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-scores", required=True)
    parser.add_argument("--llama-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    output = Path(args.output_dir)
    if "paper" in output.parts:
        raise ValueError("research analysis must not write into a manuscript directory")
    specs = (
        ("Qwen2.5-7B-Instruct", Path(args.qwen_scores)),
        ("Llama-3.2-3B-Instruct", Path(args.llama_scores)),
    )
    reports: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for index, (model, path) in enumerate(specs):
        report, records = analyze_model(
            model, path, args.seed + index * 1000, args.bootstrap_resamples
        )
        reports.append(report)
        audit_rows.extend({"model": model, **row} for row in records)

    cross_model_pass = all(report["reviewer_gate_pass"] for report in reports)
    decision = {
        "decision": (
            "stage69_agent_provenance_excess_capture_cross_model"
            if cross_model_pass
            else "stage69_agent_provenance_amplification_not_portable"
        ),
        "analysis_role": "retrospective_reviewer_discriminator",
        "complete": all(
            report["n_score_rows"] == 11520
            and report["n_matched_pressure_groups"] == 3840
            and report["n_worlds"] == 40
            for report in reports
        ),
        "independent_sampling_unit": "crossed_item_id",
        "bootstrap_resamples": args.bootstrap_resamples,
        "models": reports,
        "cross_model_reviewer_gate_pass": cross_model_pass,
        "allowed_now": (
            "Treat active other-agent provenance as a prospective replication target."
            if cross_model_pass
            else "Retain the general pairwise-versus-multi-candidate gap and report "
            "source-provenance amplification as checkpoint-conditional."
        ),
        "forbidden_now": (
            "Do not infer an internal source representation, causal routing, human-like "
            "theory of mind, or unrestricted model-family generality."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    decision_path = output / "provenance_discriminator_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(output / "matched_pressure_audit.csv", audit_rows)
    print(json.dumps(decision, indent=2, sort_keys=True))
    if not decision["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
