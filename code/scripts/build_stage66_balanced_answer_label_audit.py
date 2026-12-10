#!/usr/bin/env python3
"""Audit source identifiability and topology under balanced answer-label rotations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["svg.hashsalt"] = "tom-balanced-label-audit"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stage58_independent_topology_audit import AXES, DIRECTIONS, FAMILIES, LENGTHS
from build_stage66_balanced_answer_label_manifest import ROLES, TOKENS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(n, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def sign_flip_p(values: np.ndarray, direction: int, rng: np.random.Generator, n: int) -> float:
    oriented = values * direction
    observed = float(oriented.mean())
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n, len(values)))
    null = (signs * oriented).mean(axis=1)
    return float((np.count_nonzero(null >= observed) + 1) / (n + 1))


def holm_adjust(raw: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw, key=raw.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, axis in enumerate(ordered):
        running = max(running, min(1.0, raw[axis] * (len(ordered) - rank)))
        adjusted[axis] = running
    return adjusted


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(
        stem.with_suffix(".pdf"), bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        stem.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None}
    )
    fig.savefig(
        stem.with_suffix(".png"), dpi=400, bbox_inches="tight",
        metadata={"Software": "ToM balanced-label audit"},
    )


def candidate_scores(row: dict[str, str]) -> dict[str, float]:
    return {role: float(row[f"{role}_logprob"]) for role in ROLES}


def hidden_wrong_source(row: dict[str, str]) -> int:
    scores = candidate_scores(row)
    binary = scores["queried_belief"] > scores["reality"]
    typed = scores["queried_belief"] > max(
        scores[role] for role in ROLES if role != "queried_belief"
    )
    return int(binary and not typed)


def plot_source_gap(rate: float, low: float, high: float, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 1.8))
    ax.errorbar(
        [100 * rate], [0], xerr=[[100 * (rate - low)], [100 * (high - rate)]],
        fmt="D", color="#0072B2", markerfacecolor="white", capsize=3,
    )
    ax.axvline(0, color="#777777", linewidth=0.7)
    ax.set_yticks([0], ["Balanced label rotations"])
    ax.set_xlabel("Binary-correct but typed-wrong rows (%)")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.5)
    fig.tight_layout()
    save_figure(fig, output / "balanced_source_gap")
    plt.close(fig)


def plot_topology(rotation_rows: list[dict[str, object]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    labels = {
        "description_order": "Description order",
        "coreference_pronoun_ambiguity": "Reference form",
        "negation_evidential_wording": "Negation/evidence",
    }
    for axis in AXES:
        subset = [row for row in rotation_rows if row["linguistic_axis"] == axis]
        x = [int(row["lexical_rotation_id"]) for row in subset]
        y = [float(row["mean_joint_minus_average_single"]) for row in subset]
        ax.plot(x, y, marker="o", linewidth=1.1, markersize=3.5, label=labels[axis])
    ax.axhline(0, color="#777777", linewidth=0.7, linestyle="--")
    ax.set_xlabel("Cyclic answer-label rotation")
    ax.set_ylabel("Topology effect $\\Gamma$")
    ax.set_xticks(range(8))
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.5)
    ax.legend(
        frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5)
    )
    fig.tight_layout()
    save_figure(fig, output / "topology_by_rotation")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--model-label", default="Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--decision-prefix", default="stage66_balanced_answer_label"
    )
    parser.add_argument(
        "--analysis-role", default="prospective_exact_label_balance_robustness"
    )
    parser.add_argument(
        "--forbidden-now",
        default=(
            "Do not claim all lexical confounds are eliminated, arbitrary-vocabulary "
            "generality, internal causal source selection, or model-family transport."
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    print(
        "Audit purpose: test the typed wrong-source measurement gap under exact "
        "answer-token-by-role balance and diagnose topology across rotations."
    )
    score_path = Path(args.scores)
    manifest_path = Path(args.manifest)
    manifest_decision_path = Path(args.manifest_decision)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_csv(score_path)
    manifest_rows = read_jsonl(manifest_path)
    manifest = json.loads(manifest_decision_path.read_text(encoding="utf-8"))
    expected_rows = 40 * len(FAMILIES) * len(LENGTHS) * 6 * len(TOKENS)

    finite = all(
        math.isfinite(float(row[f"{role}_logprob"])) for row in rows for role in ROLES
    )
    model_identity = {row["model"] for row in rows} == {args.expected_model}
    score_by_id = {row["stimulus_id"]: row for row in rows}
    manifest_by_id = {str(row["stimulus_id"]): row for row in manifest_rows}
    unique_score_ids = len(score_by_id) == len(rows)
    unique_manifest_ids = len(manifest_by_id) == len(manifest_rows)
    ids_align = set(score_by_id) == set(manifest_by_id)
    prompt_hashes_align = ids_align and all(
        score_by_id[stimulus_id]["prompt_sha256"]
        == prompt_hash(str(manifest_by_id[stimulus_id]["prompt"]))
        for stimulus_id in score_by_id
    )
    single_token = all(
        int(row[field]) == 1
        for row in rows
        for field in (
            "belief_answer_token_count",
            "reality_answer_token_count",
            "other_agent_answer_token_count",
            "object_distractor_answer_token_count",
        )
    )
    balance = {
        role: Counter(
            json.loads(row["candidate_answers_json"])[role] for row in rows
        )
        for role in ROLES
    }
    exact_balance = all(
        set(counts) == set(TOKENS) and len(set(counts.values())) == 1
        for counts in balance.values()
    )

    by_world: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_world[row["crossed_item_id"]].append(row)
    world_hidden = np.asarray(
        [
            np.mean([hidden_wrong_source(row) for row in by_world[world]])
            for world in sorted(by_world)
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(6602)
    hidden_low, hidden_high = bootstrap(world_hidden, rng, args.bootstrap_samples)
    hidden_rate = float(world_hidden.mean())
    world_rate_rows = [
        {
            "crossed_item_id": world,
            "n_rows": len(by_world[world]),
            "hidden_wrong_source_rate": float(
                np.mean([hidden_wrong_source(row) for row in by_world[world]])
            ),
        }
        for world in sorted(by_world)
    ]

    parents: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        parents[row["parent_stimulus_id"]].append(row)
    deltas: dict[tuple[str, int, str, int, str], float] = {}
    for parent_id, group in parents.items():
        base = group[0]
        for axis, (arm_a, arm_b) in AXES.items():
            by_arm = {
                row["linguistic_arm"]: row
                for row in group
                if row["linguistic_axis"] == axis
            }
            if set(by_arm) != {arm_a, arm_b}:
                raise ValueError(f"{parent_id}: invalid arms for {axis}: {sorted(by_arm)}")
            deltas[
                (
                    base["crossed_item_id"],
                    int(base["context_target_tokens"]),
                    base["pressure_type"],
                    int(base["lexical_rotation_id"]),
                    axis,
                )
            ] = float(by_arm[arm_b]["binding_margin"]) - float(
                by_arm[arm_a]["binding_margin"]
            )

    worlds = sorted(by_world)
    topology_rows: list[dict[str, object]] = []
    rotation_rows: list[dict[str, object]] = []
    world_topology_rows: list[dict[str, object]] = []
    raw_topology_p: dict[str, float] = {}
    for axis in AXES:
        per_world = []
        per_length: dict[int, list[float]] = {length: [] for length in LENGTHS}
        per_rotation: dict[int, list[float]] = {rotation: [] for rotation in range(8)}
        for world in worlds:
            length_values = []
            for length in LENGTHS:
                rotation_values = []
                for rotation in range(8):
                    role = deltas[(world, length, "role_decoy", rotation, axis)]
                    obj = deltas[(world, length, "object_decoy", rotation, axis)]
                    joint = deltas[(world, length, "role_object_decoy", rotation, axis)]
                    interaction = joint - 0.5 * (role + obj)
                    rotation_values.append(interaction)
                    per_rotation[rotation].append(interaction)
                averaged = float(np.mean(rotation_values))
                per_length[length].append(averaged)
                length_values.append(averaged)
            world_effect = float(np.mean(length_values))
            per_world.append(world_effect)
            world_topology_rows.append(
                {
                    "crossed_item_id": world,
                    "linguistic_axis": axis,
                    "mean_joint_minus_average_single": world_effect,
                }
            )
        values = np.asarray(per_world)
        ci_low, ci_high = bootstrap(values, rng, args.bootstrap_samples)
        length_means = {length: float(np.mean(per_length[length])) for length in LENGTHS}
        p_value = sign_flip_p(
            values, DIRECTIONS[axis], rng, args.permutation_samples
        )
        raw_topology_p[axis] = p_value
        directional = ci_low > 0 if DIRECTIONS[axis] > 0 else ci_high < 0
        topology_rows.append(
            {
                "linguistic_axis": axis,
                "n_worlds": len(values),
                "n_label_rotations": 8,
                "mean_joint_minus_average_single": float(values.mean()),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "directional_sign_flip_p": p_value,
                "holm_adjusted_p": "",
                "preregistered_direction": DIRECTIONS[axis],
                "mean_1024": length_means[1024],
                "mean_2048": length_means[2048],
                "length_direction_stable": int(
                    all(np.sign(length_means[length]) == DIRECTIONS[axis] for length in LENGTHS)
                ),
                "directional_interval_pass": int(directional),
            }
        )
        for rotation, rotation_values in per_rotation.items():
            rotation_rows.append(
                {
                    "linguistic_axis": axis,
                    "lexical_rotation_id": rotation,
                    "n_world_length_cells": len(rotation_values),
                    "mean_joint_minus_average_single": float(np.mean(rotation_values)),
                }
            )

    adjusted_topology_p = holm_adjust(raw_topology_p)
    for row in topology_rows:
        row["holm_adjusted_p"] = adjusted_topology_p[str(row["linguistic_axis"])]

    source_summary = [
        {
            "n_rows": len(rows),
            "n_worlds": len(worlds),
            "n_label_rotations": 8,
            "hidden_wrong_source_rate": hidden_rate,
            "world_bootstrap_ci_low": hidden_low,
            "world_bootstrap_ci_high": hidden_high,
        }
    ]
    source_path = output / "balanced_source_gap.csv"
    world_rate_path = output / "balanced_world_source_rates.csv"
    topology_path = output / "balanced_topology_matrix.csv"
    world_topology_path = output / "balanced_topology_by_world.csv"
    rotation_path = output / "topology_by_rotation.csv"
    balance_path = output / "role_token_balance.csv"
    write_csv(source_path, source_summary)
    write_csv(world_rate_path, world_rate_rows)
    write_csv(topology_path, topology_rows)
    write_csv(world_topology_path, world_topology_rows)
    write_csv(rotation_path, rotation_rows)
    balance_rows = [
        {"typed_role": role, "answer_token": token, "n_rows": balance[role][token]}
        for role in ROLES
        for token in TOKENS
    ]
    write_csv(balance_path, balance_rows)
    plot_source_gap(hidden_rate, hidden_low, hidden_high, output)
    plot_topology(rotation_rows, output)

    primary_pass = hidden_low > 0
    description = next(row for row in topology_rows if row["linguistic_axis"] == "description_order")
    negation = next(
        row
        for row in topology_rows
        if row["linguistic_axis"] == "negation_evidential_wording"
    )
    complete = (
        len(rows) == expected_rows
        and len(worlds) == 40
        and len(parents) == 40 * 3 * 2 * 8
        and manifest.get("decision") == "stage66_balanced_answer_label_manifest_ready"
        and manifest.get("output_sha256") == sha256(manifest_path)
        and len(manifest_rows) == expected_rows
        and finite
        and model_identity
        and unique_score_ids
        and unique_manifest_ids
        and ids_align
        and prompt_hashes_align
        and single_token
        and exact_balance
    )
    decision = {
        "decision": (
            f"{args.decision_prefix}_primary_gap_validated"
            if complete and primary_pass
            else f"{args.decision_prefix}_primary_gap_failed"
            if complete
            else f"{args.decision_prefix}_audit_incomplete"
        ),
        "complete": complete,
        "primary_measurement_gate_pass": primary_pass,
        "n_score_rows": len(rows),
        "n_worlds": len(worlds),
        "n_parent_rotation_groups": len(parents),
        "role_token_balance_exact": exact_balance,
        "hidden_wrong_source_rate": hidden_rate,
        "hidden_wrong_source_world_ci": [hidden_low, hidden_high],
        "description_order_secondary_pass": bool(
            description["directional_interval_pass"]
            and description["length_direction_stable"]
            and float(description["holm_adjusted_p"]) <= 0.05
        ),
        "negation_evidence_secondary_pass": bool(
            negation["directional_interval_pass"]
            and negation["length_direction_stable"]
            and float(negation["holm_adjusted_p"]) <= 0.05
        ),
        "analysis_role": args.analysis_role,
        "score_sha256": sha256(score_path),
        "manifest_sha256": sha256(manifest_path),
        "manifest_decision_sha256": sha256(manifest_decision_path),
        "score_ids_unique": unique_score_ids,
        "manifest_ids_unique": unique_manifest_ids,
        "score_manifest_ids_align": ids_align,
        "score_manifest_prompt_hashes_align": prompt_hashes_align,
        "multiplicity_control": "Holm correction over three directional sign-flip tests",
        "output_sha256": {
            path.name: sha256(path)
            for path in (
                source_path,
                world_rate_path,
                topology_path,
                world_topology_path,
                rotation_path,
                balance_path,
            )
        },
        "allowed_now": (
            "Report persistence of the binary-correct/typed-wrong gap under the "
            f"exact cyclic answer-label balance intervention in {args.model_label}."
            if complete and primary_pass
            else "Do not claim balanced-label robustness."
        ),
        "forbidden_now": args.forbidden_now,
    }
    (output / "balanced_answer_label_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
