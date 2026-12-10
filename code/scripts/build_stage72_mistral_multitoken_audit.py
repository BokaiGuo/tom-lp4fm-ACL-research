#!/usr/bin/env python3
"""Audit a named checkpoint's complete-sequence source identifiability."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_stage71_deepseek_multitoken_audit import (
    AXES,
    SCORE_FIELDS,
    bootstrap_mean,
    classify,
    read_csv,
    read_jsonl,
    sha256,
    topology_gammas,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-decision", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=7201)
    parser.add_argument("--display-model", default="Mistral-7B-Instruct-v0.3")
    parser.add_argument("--model-id", default="LLM-Research/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--output-prefix", default="stage72")
    parser.add_argument("--required-phrase-profile", default="mistral_v03")
    parser.add_argument(
        "--success-decision",
        default="stage72_mistral_multitoken_measurement_gap_validated",
    )
    parser.add_argument(
        "--failure-decision",
        default="stage72_mistral_multitoken_measurement_gap_not_validated",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest_decision_path = Path(args.manifest_decision)
    scores_path = Path(args.scores)
    out = Path(args.output_dir)
    if "paper" in out.parts:
        raise ValueError("research-only audit must not write into a manuscript directory")
    out.mkdir(parents=True, exist_ok=True)

    manifest_rows = read_jsonl(manifest_path)
    score_rows = read_csv(scores_path)
    manifest_decision = json.loads(manifest_decision_path.read_text(encoding="utf-8"))
    manifest = {str(row["stimulus_id"]): row for row in manifest_rows}
    scores = {row["stimulus_id"]: row for row in score_rows}
    worlds = sorted({str(row["crossed_item_id"]) for row in manifest_rows})
    parent_groups = {str(row["parent_stimulus_id"]) for row in manifest_rows}

    structural = {
        "manifest_rows": len(manifest_rows),
        "score_rows": len(score_rows),
        "unique_manifest_ids": len(manifest),
        "unique_score_ids": len(scores),
        "score_ids_match_manifest": set(scores) == set(manifest),
        "n_worlds": len(worlds),
        "n_parent_groups": len(parent_groups),
        "finite_score_rows": sum(
            all(math.isfinite(float(row[field])) for field in SCORE_FIELDS)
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
        "model_identity_rows": sum(
            row.get("model") == args.expected_model for row in score_rows
        ),
    }
    complete = (
        manifest_decision.get("decision") == "multitoken_manifest_ready"
        and manifest_decision.get("n_failures") == 0
        and (
            args.required_phrase_profile == "none"
            or manifest_decision.get("phrase_profile") == args.required_phrase_profile
        )
        and structural
        == {
            "manifest_rows": 720,
            "score_rows": 720,
            "unique_manifest_ids": 720,
            "unique_score_ids": 720,
            "score_ids_match_manifest": True,
            "n_worlds": 20,
            "n_parent_groups": 120,
            "finite_score_rows": 720,
            "exact_prompt_match_rows": 720,
            "exact_context_length_rows": 720,
            "distinct_candidate_rows": 720,
            "two_token_candidate_rows": 720,
            "sequence_score_type_rows": 720,
            "model_identity_rows": 720,
        }
    )

    metrics = {stimulus_id: classify(row) for stimulus_id, row in scores.items()}
    ids_by_world: dict[str, list[str]] = defaultdict(list)
    for stimulus_id, row in manifest.items():
        ids_by_world[str(row["crossed_item_id"])].append(stimulus_id)
    hidden_by_world = np.asarray(
        [
            np.mean([metrics[item]["hidden"] for item in ids_by_world[world]])
            for world in worlds
        ],
        dtype=float,
    )
    rng = np.random.default_rng(args.bootstrap_seed)
    hidden_ci = bootstrap_mean(hidden_by_world, rng, args.bootstrap_samples)
    summary_rows = [
        {
            "model": args.display_model,
            "n_rows": len(score_rows),
            "n_worlds": len(worlds),
            "full_sequence_binary_correct_rate": float(
                np.mean([value["binary"] for value in metrics.values()])
            ),
            "full_sequence_typed_correct_rate": float(
                np.mean([value["typed"] for value in metrics.values()])
            ),
            "full_sequence_hidden_wrong_source_rate": float(hidden_by_world.mean()),
            "full_sequence_hidden_ci_low": hidden_ci[0],
            "full_sequence_hidden_ci_high": hidden_ci[1],
            "primary_gap_pass": int(hidden_ci[0] > 0),
        }
    ]

    gammas = topology_gammas(score_rows)
    topology_rows = []
    for axis in AXES:
        by_world = np.asarray(
            [
                np.mean(
                    [gammas[(world, length, axis)] for length in (1024, 2048)]
                )
                for world in worlds
            ],
            dtype=float,
        )
        interval = bootstrap_mean(by_world, rng, args.bootstrap_samples)
        topology_rows.append(
            {
                "linguistic_axis": axis,
                "n_worlds": len(worlds),
                "full_sequence_gamma": float(by_world.mean()),
                "full_sequence_ci_low": interval[0],
                "full_sequence_ci_high": interval[1],
                "directional_ci_excludes_zero": int(
                    interval[0] > 0 or interval[1] < 0
                ),
                "analysis_role": "frozen_secondary_diagnostic",
            }
        )

    summary_path = out / f"{args.output_prefix}_source_summary.csv"
    topology_path = out / f"{args.output_prefix}_topology_diagnostic.csv"
    write_csv(summary_path, summary_rows)
    write_csv(topology_path, topology_rows)
    primary_pass = bool(summary_rows[0]["primary_gap_pass"])
    decision = {
        "decision": (
            args.success_decision
            if complete and primary_pass
            else args.failure_decision
        ),
        "complete": complete,
        "primary_gap_pass": primary_pass,
        "model_id": args.model_id,
        "structural_checks": structural,
        "n_rows": 720,
        "n_worlds": 20,
        "n_parent_groups": 120,
        "score_type": "summed_autoregressive_logprob",
        "primary_inference": "95% world-bootstrap CI lower bound above zero",
        "input_sha256": {
            str(path): sha256(path)
            for path in (manifest_path, manifest_decision_path, scores_path)
        },
        "output_sha256": {
            summary_path.name: sha256(summary_path),
            topology_path.name: sha256(topology_path),
        },
        "allowed_now": (
            "If the primary gate passes, report that typed wrong-source capture survives "
            "this fixed complete two-token interface in the named checkpoint."
        ),
        "forbidden_now": (
            "Do not claim arbitrary-vocabulary invariance, natural-language prevalence, "
            "population-level model-family generality, internal causal source selection, "
            "or a causal effect of checkpoint differences, architecture, scale, or "
            "instruction tuning."
        ),
    }
    (out / f"{args.output_prefix}_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
