#!/usr/bin/env python3
"""Audit binary-accuracy versus typed-source control for Stage 65."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_coling_accuracy_source_identifiability as core
import build_coling_accuracy_source_identifiability_extension as extension


DATASET = "stage65_llama32_3b_instruct"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    scores = Path(args.scores)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    core.CHECKPOINTS[DATASET] = "Llama-3.2-3B-Instruct"
    core.SCORING[DATASET] = "single_token_logprob"

    rows = core.read_csv(scores)
    annotated = [(row, core.classify(row)) for row in rows]
    summary = core.aggregate(DATASET, annotated, seed=6503)
    intervals = extension.cluster_rate_intervals(annotated, seed=7503)
    intervals["hidden_wrong_source_ci_low"] = summary[
        "cluster_bootstrap_ci_low"
    ]
    intervals["hidden_wrong_source_ci_high"] = summary[
        "cluster_bootstrap_ci_high"
    ]
    summary.update(intervals)
    summary["analysis_role"] = "confirmatory_cross_family_measurement_replication"
    summary["input_sha256"] = core.sha256(scores)

    summary_path = output / "stage65_llama32_source_summary.csv"
    confusion_path = output / "stage65_llama32_source_confusion.csv"
    strata_path = output / "stage65_llama32_source_strata.csv"
    examples_path = output / "stage65_llama32_hidden_wrong_source_examples.csv"
    core.write_csv(summary_path, [summary])
    core.write_csv(confusion_path, core.confusion_rows(DATASET, annotated))
    core.write_csv(
        strata_path,
        extension.stratum_rows_with_intervals(DATASET, annotated, seed=8503),
    )
    core.write_csv(examples_path, core.example_rows(DATASET, annotated))

    model_identity_valid = {row.get("model", "") for row in rows} == {
        args.expected_model
    }
    n_worlds = len({row["crossed_item_id"] for row in rows})
    valid_input = (
        len(rows) == 2640
        and int(summary["n_unique_stimulus_ids"]) == 2640
        and n_worlds == 40
        and int(summary["n_nonfinite_rows"]) == 0
        and int(summary["n_nonunique_candidate_rows"]) == 0
        and int(summary["n_nesting_violations"]) == 0
        and model_identity_valid
        and math.isclose(
            float(summary["accuracy_inflation"]),
            float(summary["hidden_wrong_source_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )
    full_gap = float(summary["cluster_bootstrap_ci_low"]) > 0
    tie_excluded_gap = (
        float(summary["tie_excluded_cluster_bootstrap_ci_low"]) > 0
    )
    gap_pass = valid_input and full_gap and tie_excluded_gap
    decision = {
        "decision": (
            "stage65_llama32_binary_accuracy_gap_validated"
            if gap_pass
            else "stage65_llama32_binary_accuracy_gap_not_validated"
        ),
        "complete": valid_input,
        "gap_pass": gap_pass,
        "n_rows": len(rows),
        "n_worlds": n_worlds,
        "model_identity_valid": model_identity_valid,
        "binary_correct_rate": summary["binary_correct_rate"],
        "typed_correct_rate": summary["typed_correct_rate"],
        "hidden_wrong_source_rate": summary["hidden_wrong_source_rate"],
        "hidden_wrong_source_ci": [
            summary["cluster_bootstrap_ci_low"],
            summary["cluster_bootstrap_ci_high"],
        ],
        "tie_excluded_hidden_wrong_source_ci": [
            summary["tie_excluded_cluster_bootstrap_ci_low"],
            summary["tie_excluded_cluster_bootstrap_ci_high"],
        ],
        "allowed_now": (
            "Report whether binary belief-versus-reality accuracy conceals typed wrong-source capture in this Llama checkpoint."
        ),
        "forbidden_now": (
            "Do not infer internal causal source selection, human ToM deficits, or natural-language prevalence."
        ),
        "input_sha256": core.sha256(scores),
        "output_sha256": {
            summary_path.name: core.sha256(summary_path),
            confusion_path.name: core.sha256(confusion_path),
            strata_path.name: core.sha256(strata_path),
            examples_path.name: core.sha256(examples_path),
        },
    }
    decision_path = output / "stage65_llama32_source_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid_input:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
