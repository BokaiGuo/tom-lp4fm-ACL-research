#!/usr/bin/env python3
"""Compare two frozen Mistral complete-sequence lexical profiles."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_stage71_deepseek_multitoken_audit import (
    bootstrap_mean,
    classify,
    read_csv,
    read_jsonl,
    sha256,
    write_csv,
)


IDENTITY_FIELDS = (
    "crossed_item_id",
    "parent_stimulus_id",
    "pressure_type",
    "context_target_tokens",
    "linguistic_axis",
    "linguistic_arm",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-a-manifest", required=True)
    parser.add_argument("--profile-a-scores", required=True)
    parser.add_argument("--profile-a-decision", required=True)
    parser.add_argument("--profile-b-manifest", required=True)
    parser.add_argument("--profile-b-scores", required=True)
    parser.add_argument("--profile-b-decision", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=7402)
    args = parser.parse_args()

    paths = {name: Path(value) for name, value in vars(args).items() if name.startswith("profile_")}
    out = Path(args.output_dir)
    if "paper" in out.parts:
        raise ValueError("research-only audit must not write into a manuscript directory")
    out.mkdir(parents=True, exist_ok=True)

    a_manifest_rows = read_jsonl(paths["profile_a_manifest"])
    b_manifest_rows = read_jsonl(paths["profile_b_manifest"])
    a_scores_rows = read_csv(paths["profile_a_scores"])
    b_scores_rows = read_csv(paths["profile_b_scores"])
    a_decision = json.loads(paths["profile_a_decision"].read_text(encoding="utf-8"))
    b_decision = json.loads(paths["profile_b_decision"].read_text(encoding="utf-8"))

    a_manifest = {str(row["stimulus_id"]): row for row in a_manifest_rows}
    b_manifest = {str(row["stimulus_id"]): row for row in b_manifest_rows}
    a_scores = {str(row["stimulus_id"]): row for row in a_scores_rows}
    b_scores = {str(row["stimulus_id"]): row for row in b_scores_rows}
    ids = sorted(a_manifest)

    phrases_a = {
        phrase
        for row in a_manifest_rows
        for phrase in json.loads(row["candidate_answers_json"]).values()
    }
    phrases_b = {
        phrase
        for row in b_manifest_rows
        for phrase in json.loads(row["candidate_answers_json"]).values()
    }
    pieces_a = {piece for phrase in phrases_a for piece in phrase.split()}
    pieces_b = {piece for phrase in phrases_b for piece in phrase.split()}
    identity_matches = sum(
        all(str(a_manifest[item][field]) == str(b_manifest[item][field]) for field in IDENTITY_FIELDS)
        for item in ids
        if item in b_manifest
    )
    prompt_changes = sum(
        str(a_manifest[item]["prompt"]) != str(b_manifest[item]["prompt"])
        for item in ids
        if item in b_manifest
    )
    structural = {
        "profile_a_manifest_rows": len(a_manifest_rows),
        "profile_b_manifest_rows": len(b_manifest_rows),
        "profile_a_score_rows": len(a_scores_rows),
        "profile_b_score_rows": len(b_scores_rows),
        "aligned_manifest_ids": set(a_manifest) == set(b_manifest),
        "aligned_score_ids": set(a_scores) == set(b_scores) == set(a_manifest),
        "identity_match_rows": identity_matches,
        "prompt_change_rows": prompt_changes,
        "profile_a_unique_phrases": len(phrases_a),
        "profile_b_unique_phrases": len(phrases_b),
        "profile_wordpiece_overlap": sorted(pieces_a & pieces_b),
    }
    expected = {
        "profile_a_manifest_rows": 720,
        "profile_b_manifest_rows": 720,
        "profile_a_score_rows": 720,
        "profile_b_score_rows": 720,
        "aligned_manifest_ids": True,
        "aligned_score_ids": True,
        "identity_match_rows": 720,
        "prompt_change_rows": 720,
        "profile_a_unique_phrases": 8,
        "profile_b_unique_phrases": 8,
        "profile_wordpiece_overlap": [],
    }
    complete = (
        structural == expected
        and bool(a_decision.get("complete"))
        and bool(a_decision.get("primary_gap_pass"))
        and bool(b_decision.get("complete"))
    )

    a_metrics = {item: classify(row) for item, row in a_scores.items()}
    b_metrics = {item: classify(row) for item, row in b_scores.items()}
    by_world: dict[str, list[str]] = defaultdict(list)
    for item, row in a_manifest.items():
        by_world[str(row["crossed_item_id"])].append(item)
    worlds = sorted(by_world)
    a_world = np.asarray(
        [np.mean([a_metrics[item]["hidden"] for item in by_world[world]]) for world in worlds]
    )
    b_world = np.asarray(
        [np.mean([b_metrics[item]["hidden"] for item in by_world[world]]) for world in worlds]
    )
    delta_world = b_world - a_world
    rng = np.random.default_rng(args.bootstrap_seed)
    delta_ci = bootstrap_mean(delta_world, rng, args.bootstrap_samples)
    b_summary = read_csv(out / "stage74_source_summary.csv")
    if len(b_summary) != 1:
        raise ValueError("Stage 74 source summary must contain one row")
    b_ci_low = float(b_summary[0]["full_sequence_hidden_ci_low"])
    b_ci_high = float(b_summary[0]["full_sequence_hidden_ci_high"])
    b_rate = float(b_summary[0]["full_sequence_hidden_wrong_source_rate"])

    rows = [
        {
            "profile_a_hidden_wrong_source_rate": float(a_world.mean()),
            "profile_b_hidden_wrong_source_rate": b_rate,
            "profile_b_hidden_ci_low": b_ci_low,
            "profile_b_hidden_ci_high": b_ci_high,
            "profile_b_minus_a_hidden_rate": float(delta_world.mean()),
            "profile_delta_ci_low": delta_ci[0],
            "profile_delta_ci_high": delta_ci[1],
            "second_profile_replication_pass": int(b_ci_low > 0),
            "profile_delta_ci_includes_zero": int(delta_ci[0] <= 0 <= delta_ci[1]),
        }
    ]
    summary_path = out / "stage74_lexical_profile_comparison.csv"
    write_csv(summary_path, rows)
    decision = {
        "decision": (
            "stage74_mistral_second_lexical_profile_replication_validated"
            if complete and b_ci_low > 0
            else "stage74_mistral_second_lexical_profile_replication_not_validated"
        ),
        "complete": complete,
        "primary_replication_pass": b_ci_low > 0,
        "paired_profile_difference_is_descriptive": True,
        "profile_delta_ci_includes_zero": delta_ci[0] <= 0 <= delta_ci[1],
        "structural_checks": structural,
        "n_worlds": len(worlds),
        "input_sha256": {str(path): sha256(path) for path in paths.values()},
        "output_sha256": {summary_path.name: sha256(summary_path)},
        "allowed_now": (
            "If the primary replication passes, report robustness to two frozen equal-length "
            "Mistral candidate vocabularies in this named checkpoint."
        ),
        "forbidden_now": (
            "Do not claim arbitrary-vocabulary invariance, profile equivalence from a null "
            "difference, natural-language prevalence, or an internal causal mechanism."
        ),
    }
    (out / "stage74_lexical_profile_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({**decision, "summary": rows[0]}, indent=2, sort_keys=True))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
