#!/usr/bin/env python3
"""Audit Llama full-sequence typed source identifiability on Stage 70."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
AXES = {
    "description_order": ("role_first", "state_first"),
    "coreference_pronoun_ambiguity": ("name_explicit", "pronoun_ambiguous"),
    "negation_evidential_wording": ("affirmative_direct", "negated_exclusion"),
}
LENGTHS = (1024, 2048)
PRESSURES = ("role_decoy", "object_decoy", "role_object_decoy")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def classify(row: dict[str, str]) -> dict[str, int]:
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    binary = scores["queried_belief"] > scores["reality"]
    typed = scores["queried_belief"] > max(
        value for role, value in scores.items() if role != "queried_belief"
    )
    return {"binary": int(binary), "typed": int(typed), "hidden": int(binary and not typed)}


def bootstrap_mean(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def two_sided_sign_flip_p(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> float:
    observed = abs(float(values.mean()))
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, len(values)))
    null = np.abs((signs * values).mean(axis=1))
    return float((np.count_nonzero(null >= observed) + 1) / (samples + 1))


def topology_gammas(rows: list[dict[str, str]]) -> dict[tuple[str, int, str], float]:
    by_cell: dict[tuple[str, int, str, str, str], float] = {}
    for row in rows:
        axis = row["linguistic_axis"]
        if axis not in AXES:
            continue
        key = (
            row["crossed_item_id"],
            int(row["context_target_tokens"]),
            row["pressure_type"],
            axis,
            row["linguistic_arm"],
        )
        by_cell[key] = float(row["binding_margin"])
    worlds = sorted({key[0] for key in by_cell})
    output: dict[tuple[str, int, str], float] = {}
    for world in worlds:
        for length in LENGTHS:
            for axis, (arm_a, arm_b) in AXES.items():
                deltas = {}
                for pressure in PRESSURES:
                    a = by_cell[(world, length, pressure, axis, arm_a)]
                    b = by_cell[(world, length, pressure, axis, arm_b)]
                    deltas[pressure] = b - a
                output[(world, length, axis)] = deltas["role_object_decoy"] - 0.5 * (
                    deltas["role_decoy"] + deltas["object_decoy"]
                )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--single-token-scores", required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest_decision_path = Path(args.manifest_decision)
    scores_path = Path(args.scores)
    single_path = Path(args.single_token_scores)
    out = Path(args.output_dir)
    if "paper" in out.parts:
        raise ValueError("research-only audit must not write into a manuscript directory")
    out.mkdir(parents=True, exist_ok=True)

    manifest_rows = read_jsonl(manifest_path)
    score_rows = read_csv(scores_path)
    single_all = read_csv(single_path)
    manifest_decision = json.loads(manifest_decision_path.read_text(encoding="utf-8"))
    manifest = {str(row["stimulus_id"]): row for row in manifest_rows}
    scores = {row["stimulus_id"]: row for row in score_rows}
    single_ids = {
        stimulus_id.removesuffix("__multitoken") for stimulus_id in manifest
    }
    parent_groups = {str(row["parent_stimulus_id"]) for row in manifest_rows}
    single = {
        row["stimulus_id"]: row
        for row in single_all
        if row["stimulus_id"] in single_ids
    }
    worlds = sorted({str(row["crossed_item_id"]) for row in manifest_rows})

    score_fields = (
        "belief_logprob",
        "reality_logprob",
        "other_agent_logprob",
        "object_distractor_logprob",
        "binding_margin",
    )
    structural = {
        "manifest_rows": len(manifest_rows),
        "score_rows": len(score_rows),
        "unique_manifest_ids": len(manifest),
        "unique_score_ids": len(scores),
        "score_ids_match_manifest": set(scores) == set(manifest),
        "matched_single_rows": len(single),
        "matched_single_ids_complete": set(single) == single_ids,
        "n_worlds": len(worlds),
        "n_parent_groups": len(parent_groups),
        "finite_score_rows": sum(
            all(math.isfinite(float(row[field])) for field in score_fields)
            for row in score_rows
        ),
        "exact_prompt_match_rows": sum(
            scores[stimulus_id].get("prompt") == str(row["prompt"])
            for stimulus_id, row in manifest.items()
            if stimulus_id in scores
        ),
        "exact_context_length_rows": sum(
            int(row["context_actual_tokens"]) == int(row["context_target_tokens"])
            and str(row["context_length_hit"]).lower() in {"1", "true"}
            for row in manifest_rows
        ),
        "distinct_candidate_rows": sum(
            len(set(json.loads(row["candidate_answers_json"]).values())) == 4
            for row in manifest_rows
        ),
        "two_token_candidate_rows": sum(
            set(json.loads(row["candidate_sequence_token_counts_json"]).values()) == {2}
            for row in manifest_rows
        ),
        "sequence_score_type_rows": sum(
            row.get("sequence_score_type") == "summed_autoregressive_logprob"
            for row in score_rows
        ),
        "model_identity_rows": sum(row.get("model") == args.expected_model for row in score_rows),
    }
    complete = (
        manifest_decision.get("decision") == "multitoken_manifest_ready"
        and manifest_decision.get("n_failures") == 0
        and all(
            (
                structural["manifest_rows"] == 720,
                structural["score_rows"] == 720,
                structural["unique_manifest_ids"] == 720,
                structural["unique_score_ids"] == 720,
                structural["score_ids_match_manifest"],
                structural["matched_single_rows"] == 720,
                structural["matched_single_ids_complete"],
                structural["n_worlds"] == 20,
                structural["n_parent_groups"] == 120,
                structural["finite_score_rows"] == 720,
                structural["exact_prompt_match_rows"] == 720,
                structural["exact_context_length_rows"] == 720,
                structural["distinct_candidate_rows"] == 720,
                structural["two_token_candidate_rows"] == 720,
                structural["sequence_score_type_rows"] == 720,
                structural["model_identity_rows"] == 720,
            )
        )
    )

    full_metrics = {stimulus_id: classify(row) for stimulus_id, row in scores.items()}
    single_metrics = {stimulus_id: classify(row) for stimulus_id, row in single.items()}
    ids_by_world: dict[str, list[str]] = defaultdict(list)
    for stimulus_id, row in manifest.items():
        ids_by_world[str(row["crossed_item_id"])].append(stimulus_id)
    full_world = []
    single_world = []
    for world in worlds:
        ids = ids_by_world[world]
        full_world.append(float(np.mean([full_metrics[item]["hidden"] for item in ids])))
        single_world.append(
            float(
                np.mean(
                    [
                        single_metrics[item.removesuffix("__multitoken")]["hidden"]
                        for item in ids
                    ]
                )
            )
        )
    full_values = np.asarray(full_world)
    single_values = np.asarray(single_world)
    delta_values = full_values - single_values
    rng = np.random.default_rng(7001)
    full_ci = bootstrap_mean(full_values, rng, args.bootstrap_samples)
    single_ci = bootstrap_mean(single_values, rng, args.bootstrap_samples)
    delta_ci = bootstrap_mean(delta_values, rng, args.bootstrap_samples)
    delta_p = two_sided_sign_flip_p(delta_values, rng, args.permutation_samples)

    summary_rows = [
        {
            "model": "Llama-3.2-3B-Instruct",
            "n_rows": len(score_rows),
            "n_worlds": len(worlds),
            "full_sequence_binary_correct_rate": float(
                np.mean([value["binary"] for value in full_metrics.values()])
            ),
            "full_sequence_typed_correct_rate": float(
                np.mean([value["typed"] for value in full_metrics.values()])
            ),
            "full_sequence_hidden_wrong_source_rate": float(full_values.mean()),
            "full_sequence_hidden_ci_low": full_ci[0],
            "full_sequence_hidden_ci_high": full_ci[1],
            "matched_single_hidden_wrong_source_rate": float(single_values.mean()),
            "matched_single_hidden_ci_low": single_ci[0],
            "matched_single_hidden_ci_high": single_ci[1],
            "full_minus_single_hidden_rate": float(delta_values.mean()),
            "delta_ci_low": delta_ci[0],
            "delta_ci_high": delta_ci[1],
            "two_sided_sign_flip_p": delta_p,
            "primary_gap_pass": int(full_ci[0] > 0),
        }
    ]

    full_topology = topology_gammas(score_rows)
    single_rows_in_order = [
        single[str(row["stimulus_id"]).removesuffix("__multitoken")]
        for row in manifest_rows
    ]
    single_topology = topology_gammas(single_rows_in_order)
    topology_rows = []
    for axis in AXES:
        full_axis = np.asarray(
            [np.mean([full_topology[(world, length, axis)] for length in LENGTHS]) for world in worlds]
        )
        single_axis = np.asarray(
            [np.mean([single_topology[(world, length, axis)] for length in LENGTHS]) for world in worlds]
        )
        difference = full_axis - single_axis
        full_axis_ci = bootstrap_mean(full_axis, rng, args.bootstrap_samples)
        single_axis_ci = bootstrap_mean(single_axis, rng, args.bootstrap_samples)
        difference_ci = bootstrap_mean(difference, rng, args.bootstrap_samples)
        topology_rows.append(
            {
                "linguistic_axis": axis,
                "n_worlds": len(worlds),
                "full_sequence_gamma": float(full_axis.mean()),
                "full_sequence_ci_low": full_axis_ci[0],
                "full_sequence_ci_high": full_axis_ci[1],
                "matched_single_gamma": float(single_axis.mean()),
                "matched_single_ci_low": single_axis_ci[0],
                "matched_single_ci_high": single_axis_ci[1],
                "full_minus_single_gamma": float(difference.mean()),
                "difference_ci_low": difference_ci[0],
                "difference_ci_high": difference_ci[1],
                "same_mean_direction": int(np.sign(full_axis.mean()) == np.sign(single_axis.mean())),
                "analysis_role": "frozen_secondary_diagnostic",
            }
        )

    summary_path = out / "stage70_source_summary.csv"
    topology_path = out / "stage70_topology_diagnostic.csv"
    write_csv(summary_path, summary_rows)
    write_csv(topology_path, topology_rows)
    primary_pass = bool(summary_rows[0]["primary_gap_pass"])
    decision = {
        "decision": (
            "stage70_llama_multitoken_measurement_gap_validated"
            if complete and primary_pass
            else "stage70_llama_multitoken_measurement_gap_not_validated"
        ),
        "complete": complete,
        "primary_gap_pass": primary_pass,
        "structural_checks": structural,
        "n_rows": 720,
        "n_worlds": 20,
        "n_parent_groups": 120,
        "score_type": "summed_autoregressive_logprob",
        "primary_inference": "95% world-bootstrap CI lower bound above zero",
        "secondary_interface_shift_inference": "two-sided world sign-flip diagnostic",
        "input_sha256": {
            str(path): sha256(path)
            for path in (manifest_path, manifest_decision_path, scores_path, single_path)
        },
        "output_sha256": {
            summary_path.name: sha256(summary_path),
            topology_path.name: sha256(topology_path),
        },
        "allowed_now": (
            "If the primary gate passes, report that typed wrong-source capture survives this "
            "fixed complete two-token interface in the named Llama checkpoint."
        ),
        "forbidden_now": (
            "Do not claim arbitrary-vocabulary invariance, natural-language prevalence, "
            "model-family generality, a matched Base/Instruct effect, or internal causal source selection."
        ),
    }
    (out / "stage70_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
