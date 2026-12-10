#!/usr/bin/env python3
"""Run P6--P8 analysis code on simulated structures without creating evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.analyze_cross_dataset_option_free_prediction import analyze_model
from scripts.analyze_natural_candidate_audit import item_records, paired_model_comparison
from scripts.audit_human_full_set_choices import annotate_responses, dataset_report
from scripts.build_human_full_set_choice_pack import build_sheets


def score_rows(item: str, cluster: str, belief: float, reality: float, other: float, generic: float) -> list[dict[str, str]]:
    scores = {"queried_belief": belief, "reality": reality, "other_source": other, "generic_plausible": generic}
    output = []
    for interface, roles in {
        "pairwise": ("queried_belief", "reality"),
        "provenance_augmented": ("queried_belief", "reality", "other_source"),
        "generic_augmented": ("queried_belief", "reality", "generic_plausible"),
        "full_audit": tuple(scores),
    }.items():
        subset = {role: scores[role] for role in roles}
        output.append({
            "dataset": "OpenToM", "item_id": item, "cluster_id": cluster,
            "interface": interface,
            "primary_sequence_logprobs_json": json.dumps(subset),
            "mean_token_logprobs_json": json.dumps(subset),
            "contextual_calibrated_logprobs_json": json.dumps(subset),
        })
    return output


def p6_dry_run() -> dict:
    left, right = [], []
    for index in range(120):
        left.extend(item_records(score_rows(f"i{index}", f"c{index}", 0, -1, 1, -2)))
        right_scores = (1, 0, -2, -3) if index < 80 else (-0.5, 0, -2, -3)
        right.extend(item_records(score_rows(f"i{index}", f"c{index}", *right_scores)))
    report = paired_model_comparison(left, right, seed=61, resamples=500)
    return {
        "status": "simulated_structure_executed",
        "interfaces": [name for name in ("pairwise", "provenance_augmented", "generic_augmented", "full_audit") if name in report],
        "ranking_change_probability_is_finite": 0 <= report["ranking_change_probability"] <= 1,
        "leave_one_cluster_out_fits": report["leave_one_cluster_out"]["n_fits"],
    }


def p7_frame() -> pd.DataFrame:
    rows = []
    for dataset, n in (("FANToM-v1", 120), ("OpenToM", 100)):
        for index in range(n):
            hidden = int(index % 4 == 0)
            error = int((hidden and index % 5 != 0) or (not hidden and index % 23 == 0))
            rows.append({
                "item_id": f"{dataset}-{index}", "dataset": dataset,
                "model_id": "simulated_model", "cluster_id": f"{dataset}-c{index}",
                "pairwise_correct": 1, "hidden_failure": hidden,
                "audit_vulnerability": 1.5 if hidden else -1.0,
                "pairwise_margin": 0.2, "runner_up_provenance": "other_source" if hidden else "reality",
                "rewrite_sensitivity": 0.7 if hidden else 0.1,
                "candidate_frequency": 0.05, "answer_token_length": 2,
                "generation_mapped": int(index % 20 != 0),
                "generation_role": "other_source" if error else "queried_belief",
                "generation_error": error,
            })
    return pd.DataFrame(rows)


def p7_dry_run() -> dict:
    report = analyze_model(p7_frame(), "simulated_model", seed=71, resamples=200)
    locked = report["locked_test"]
    return {
        "status": "simulated_A_to_B_no_refit_executed",
        "risk_difference_is_finite": locked["risk_difference"]["estimate"] == locked["risk_difference"]["estimate"],
        "proper_scores_present": all(metric in locked["predictors"]["full_audit"] for metric in ("brier", "auroc", "log_loss")),
        "calibration_present": "calibration_slope" in locked["predictors"]["full_audit"],
        "source_confusion_present": "confusion_matrix" in report["locked_source_class_prediction"]["full_audit"],
        "unresolved_excluded_from_proper_scores": locked["n_mapped"] < report["n_test_items"],
    }


def p8_dry_run() -> dict:
    candidates = []
    for dataset in ("FANToM-v1", "OpenToM"):
        for index in range(100):
            candidates.append({
                "item_id": f"{dataset}-{index}", "dataset": dataset, "cluster_id": f"{dataset}-c{index}",
                "context": "simulated context", "question": "where?",
                "queried_belief": f"belief {index}", "reality": f"reality {index}",
                "other_source": f"source {index}", "generic_plausible": f"generic {index}",
            })
    sheets, hidden = build_sheets(candidates, ("A", "B", "C"), 81)
    key = {(row["respondent_id"], row["dataset"], row["item_id"]): row for row in hidden}
    for respondent, rows in sheets.items():
        for row in rows:
            hidden_row = key[(respondent, row["dataset"], row["item_id"])]
            label = next(label for label in "ABCD" if hidden_row[f"candidate_{label}_role"] == "queried_belief")
            row["selected_candidate_A_B_C_D_or_abstain"] = label
            row["question_well_formed_1to5"] = "5"
    records = annotate_responses(list(sheets.values()), hidden)
    reports = {
        dataset: dataset_report([row for row in records if row["dataset"] == dataset], 82, 200)
        for dataset in ("FANToM-v1", "OpenToM")
    }
    return {
        "status": "simulated_counterbalanced_choice_analysis_executed",
        "datasets": list(reports),
        "clusters_per_dataset": {dataset: report["n_clusters"] for dataset, report in reports.items()},
        "all_estimands_present": all("choice_rates" in report for report in reports.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {
        "decision": "preregistration_code_dry_run_pass",
        "evidence_tier": "simulated_structure_only_not_empirical_evidence",
        "P6": p6_dry_run(),
        "P7": p7_dry_run(),
        "P8": p8_dry_run(),
        "natural_results_claimable": False,
    }
    checks = [
        result["P6"]["ranking_change_probability_is_finite"],
        result["P6"]["leave_one_cluster_out_fits"] == 120,
        result["P7"]["risk_difference_is_finite"], result["P7"]["proper_scores_present"],
        result["P7"]["calibration_present"], result["P7"]["source_confusion_present"],
        result["P7"]["unresolved_excluded_from_proper_scores"],
        result["P8"]["all_estimands_present"],
    ]
    if not all(checks):
        result["decision"] = "preregistration_code_dry_run_fail"
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
