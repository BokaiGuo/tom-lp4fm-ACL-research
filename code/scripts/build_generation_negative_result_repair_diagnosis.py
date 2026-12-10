#!/usr/bin/env python3
"""Assemble an evidence-gated diagnosis of the controlled bridge negative result.

This script only composes already-frozen score/generation analyses.  It does
not re-label rows, replace a preregistered gate, or select a favourable
topology post hoc.  The output is a research asset, not manuscript text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "estimate": report.get("risk_difference"),
        "ci_low": report.get("risk_difference_ci_low"),
        "ci_high": report.get("risk_difference_ci_high"),
        "n_rows": report.get("n_rows"),
        "n_worlds": report.get("n_worlds"),
        "mapped": report.get("mapped"),
        "pairwise_correct": report.get("pairwise_correct"),
        "hidden_failures": report.get("hidden_failures"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-conflict", required=True)
    parser.add_argument("--query-single", required=True)
    parser.add_argument("--query-complete", required=True)
    parser.add_argument("--query-complete-strata", required=True)
    parser.add_argument("--query-single-strata", required=True)
    parser.add_argument("--complete-merged", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_path = Path(args.source_conflict)
    single_path = Path(args.query_single)
    complete_path = Path(args.query_complete)
    complete_strata_path = Path(args.query_complete_strata)
    single_strata_path = Path(args.query_single_strata)
    merged_path = Path(args.complete_merged)

    source = read_json(source_path)
    single = read_json(single_path)
    complete = read_json(complete_path)
    complete_strata = read_json(complete_strata_path)
    single_strata = read_json(single_strata_path)

    source_greedy = source["frozen_pooled_greedy_max16"]
    source_beam = source["beam4"]
    single_report = single["models"][0]["metrics"]["audit_generation_risk_difference"]
    complete_report = complete["models"][0]["metrics"]["audit_generation_risk_difference"]
    complete_all = complete_strata["reports"]["all"]
    single_all = single_strata["reports"]["all"]

    output = {
        "decision": "negative_result_explained_repair_partial_gate",
        "scope": "controlled_query_aligned_qwen_generation_bridge",
        "frozen_inputs": {
            str(path): {"sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in (
                source_path,
                single_path,
                complete_path,
                complete_strata_path,
                single_strata_path,
                merged_path,
            )
        },
        "interface_comparison": {
            "source_conflict_greedy_max16": {
                "estimate": source_greedy["risk_difference_pp"] / 100,
                "ci_low": source_greedy["ci_pp"][0] / 100,
                "ci_high": source_greedy["ci_pp"][1] / 100,
                "mapped": 720,
            },
            "source_conflict_beam4": {
                "estimate": source_beam["risk_difference_pp"] / 100,
                "ci_low": source_beam["ci_pp"][0] / 100,
                "ci_high": source_beam["ci_pp"][1] / 100,
                "mapped": source_beam["mapped"],
                "paired_source_decision_changes_vs_greedy": source_beam[
                    "paired_source_decision_changes_vs_greedy"
                ],
            },
            "query_aligned_single_token": metric(single_all),
            "query_aligned_complete_sequence": metric(complete_all),
            "complete_minus_single_estimate": complete_all["risk_difference"]
            - single_all["risk_difference"],
        },
        "topology_comparison": {
            "single_token": single_strata["reports"],
            "complete_sequence": complete_strata["reports"],
        },
        "score_interface_change": {
            "single_token_score_type": "single_token_continuation_logprob",
            "complete_sequence_score_type": "summed_autoregressive_logprob",
            "same_model": True,
            "same_query_aligned_720_row_manifest": True,
            "same_generation_rows": True,
            "complete_sequence_rows": complete_all["n_rows"],
            "mapping_rate_single": single_all["mapped"] / single_all["n_rows"],
            "mapping_rate_complete": complete_all["mapped"] / complete_all["n_rows"],
        },
        "interpretation": {
            "cause_of_original_negative": (
                "The original source-conflict bridge mixes an instruction target "
                "of other_agent with a query target of queried_belief. Its object-" 
                "decoy stratum has no hidden failures but very high non-hidden "
                "generation error, so pooled risk difference is not a single "
                "query-aligned behavioural relation."
            ),
            "repair_effect": (
                "Query alignment removes the strong negative pooled direction; "
                "complete-sequence scoring further raises the estimate relative "
                "to single-token scoring while preserving full mapping."
            ),
            "remaining_boundary": (
                "The query-aligned pooled 95% interval still crosses zero. "
                "The positive object-decoy stratum is conditional and cannot "
                "replace the pooled gate or establish a universal predictor."
            ),
        },
        "gate_status": {
            "query_aligned_complete_pooled_positive_gate": False,
            "reason": "95% world-bootstrap CI lower bound remains below zero",
            "allowed_claim": "interface- and topology-conditional repair",
            "forbidden_claim": "universal option-free generation predictor",
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "sha256": sha256(destination)}, indent=2))


if __name__ == "__main__":
    main()
