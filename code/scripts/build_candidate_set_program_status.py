#!/usr/bin/env python3
"""Build an evidence-gated status record for Experiments 0--4."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def constructor_status(path: Path) -> dict[str, Any]:
    rows = read_csv(path)
    eligible = [row for row in rows if row.get("eligibility_yes_no_uncertain", "").strip().lower() == "yes"]
    completed = [
        row for row in eligible
        if row.get("other_source_candidate", "").strip()
        and row.get("generic_plausible_candidate", "").strip()
        and row.get("reality_candidate", "").strip()
        and row.get("all_four_candidates_answer_same_question_yes_no", "").strip().lower() == "yes"
        and row.get("all_four_candidate_meanings_distinct_yes_no", "").strip().lower() == "yes"
    ]
    return {
        "path": str(path), "sha256": sha256(path), "n_rows": len(rows),
        "n_human_marked_eligible": len(eligible), "n_constructor_complete": len(completed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment0", default="results/coling2027/unified_candidate_set_evidence_20261008/experiment0_decision.json")
    parser.add_argument("--experiment1", default="results/coling2027/synthetic_rewrite_factorial_20261008/analysis_decision.json")
    parser.add_argument("--fantom", default="runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv")
    parser.add_argument("--opentom", default="runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv")
    parser.add_argument("--manuscript", default="paper_rewriting_output/final_paper/main.tex")
    parser.add_argument("--paper-pdf", default="paper_rewriting_output/final_paper/main.pdf")
    parser.add_argument("--manuscript-sync-audit", default="paper_rewriting_output/experiment1_sync_audit_20261008/oral_readiness.json")
    parser.add_argument("--model-panel", default="results/coling2027/candidate_set_program_20261008/frozen_model_panel.json")
    parser.add_argument(
        "--phi-runtime-verification",
        default="results/coling2027/candidate_set_program_20261008/phi35_modelscope_runtime_verification.json",
    )
    parser.add_argument(
        "--controlled-output-bridge",
        default="results/coling2027/phi35_generation_bridge_20261009/four_architecture_decision.json",
    )
    parser.add_argument("--p6-p9-preregistration", default="docs/research/coling2027_decision_validity_P6_P9_preregistration_20261008.md")
    parser.add_argument("--preregistration-dry-run", default="results/coling2027/candidate_set_program_20261008/preregistration_code_dry_run.json")
    args = parser.parse_args()
    exp0 = Path(args.experiment0)
    exp1 = Path(args.experiment1)
    fantom = constructor_status(Path(args.fantom))
    opentom = constructor_status(Path(args.opentom))
    manuscript = Path(args.manuscript)
    paper_pdf = Path(args.paper_pdf)
    manuscript_sync_audit = Path(args.manuscript_sync_audit)
    model_panel_path = Path(args.model_panel)
    phi_runtime_path = Path(args.phi_runtime_verification)
    controlled_bridge_path = Path(args.controlled_output_bridge)
    preregistration_path = Path(args.p6_p9_preregistration)
    dry_run_path = Path(args.preregistration_dry_run)
    model_panel = json.loads(model_panel_path.read_text(encoding="utf-8")) if model_panel_path.is_file() else {}
    phi_runtime = json.loads(phi_runtime_path.read_text(encoding="utf-8")) if phi_runtime_path.is_file() else {}
    controlled_bridge = (
        json.loads(controlled_bridge_path.read_text(encoding="utf-8"))
        if controlled_bridge_path.is_file() else {}
    )
    phi_entry = next(
        (entry for entry in model_panel.get("models", []) if entry.get("analysis_id") == "phi35_mini_instruct"),
        {},
    )
    phi_local = phi_entry.get("local_fingerprint", {})
    if not phi_entry.get("revision_resolved"):
        phi_blocker = "Phi-3.5 immutable upstream revision is unresolved"
    elif not phi_local.get("exact_snapshot_verified"):
        phi_blocker = "Phi-3.5 exact local snapshot is incomplete or fails the frozen upstream hash audit"
    elif model_panel and not model_panel.get("scoring_authorized"):
        phi_blocker = "At least one frozen panel artifact is not runtime-ready"
    elif not phi_runtime.get("bf16_cuda_forward_passed"):
        phi_blocker = "Phi-3.5 has not passed the required offline BF16 CUDA forward verification"
    else:
        phi_blocker = None
    phi_scoring_authorized = bool(model_panel.get("scoring_authorized") and phi_blocker is None)
    manuscript_synchronized = manuscript.is_file() and paper_pdf.is_file() and manuscript_sync_audit.is_file()
    natural_ready = fantom["n_constructor_complete"] >= 150 and opentom["n_constructor_complete"] >= 150
    status = {
        "decision": "candidate_set_program_execution_status",
        "experiments": {
            "experiment_0": {
                "status": "validated_complete" if exp0.is_file() else "missing",
                "decision_path": str(exp0),
                "sha256": sha256(exp0) if exp0.is_file() else None,
            },
            "experiment_1": {
                "status": "validated_complete" if exp1.is_file() else "gpu_running_or_analysis_pending",
                "decision_path": str(exp1),
                "sha256": sha256(exp1) if exp1.is_file() else None,
            },
            "experiment_2": {
                "status": "ready_for_blind_validation" if natural_ready else "pending_genuine_human_construction",
                "fantom": fantom,
                "opentom": opentom,
                "model_scoring_authorized": False,
            },
            "experiment_3": {
                "status": "blocked_by_experiment_2_human_gate",
                "model_scoring_authorized": False,
                "implementation": "authoring, blinding, and semantic-validity audit code complete",
            },
            "experiment_4": {
                "status": "blocked_by_experiment_2_scores_and_generations",
                "implementation": "registry, exact mapper, and locked FANToM-to-OpenToM analysis code complete",
            },
        },
        "hard_blocker": "Two independent human validators and adjudication are external observations that cannot be fabricated or replaced by an LLM.",
        "decision_validity_upgrade": {
            "controlled_output_bridge": {
                "status": (
                    "four_model_controlled_bridge_complete_model_conditional"
                    if controlled_bridge.get("four_architecture_complete")
                    else "missing_or_incomplete"
                ),
                "decision": controlled_bridge.get("decision"),
                "four_architecture_complete": controlled_bridge.get(
                    "four_architecture_complete", False
                ),
                "four_architecture_gate_pass": controlled_bridge.get(
                    "four_architecture_gate_pass", False
                ),
                "model_gate_results": {
                    entry.get("model"): entry.get("output_bridge_gate_pass")
                    for entry in controlled_bridge.get("models", [])
                },
                "natural_predictive_validity_established": False,
                "path": str(controlled_bridge_path),
                "sha256": (
                    sha256(controlled_bridge_path)
                    if controlled_bridge_path.is_file() else None
                ),
            },
            "P6_natural_decision_utility": {
                "status": "analysis_implemented_locked_pending_human_validity_and_scores",
                "implemented": [
                    "four_interface_model_gaps", "joint_cluster_bootstrap_ranking_change_probability",
                    "provenance_vs_matched_generic", "three_scoring_rules",
                    "leave_one_cluster_out_robustness",
                ],
                "empirical_result_available": False,
            },
            "P7_cross_dataset_prediction": {
                "status": "analysis_and_dual_human_mapping_implemented_pending_inputs",
                "dataset_direction": "FANToM-v1_to_OpenToM_no_refit",
                "implemented": [
                    "risk_difference", "calibration_slope", "brier_auroc_log_loss",
                    "source_class_confusion", "unresolved_coverage_denominator",
                    "two_blind_mappers_plus_adjudicator",
                ],
                "empirical_result_available": False,
            },
            "P8_human_semantic_permission": {
                "status": "counterbalanced_choice_pack_and_audit_implemented_but_not_instantiated",
                "reason": "zero adjudicated human-valid candidate rows currently exist",
                "genuine_human_responses_present": False,
                "empirical_result_available": False,
            },
            "P9_frozen_model_panel": {
                "status": (
                    "runtime_verified_ready_for_human_gate_then_scoring"
                    if phi_scoring_authorized else model_panel.get("status", "missing")
                ),
                "scoring_authorized": phi_scoring_authorized,
                "models": [entry.get("analysis_id") for entry in model_panel.get("models", [])],
                "blocker": phi_blocker,
                "path": str(model_panel_path),
                "sha256": sha256(model_panel_path) if model_panel_path.is_file() else None,
                "phi_runtime_verification": {
                    "path": str(phi_runtime_path),
                    "sha256": sha256(phi_runtime_path) if phi_runtime_path.is_file() else None,
                    "decision": phi_runtime.get("decision"),
                    "offline_only": phi_runtime.get("offline_only"),
                    "bf16_cuda_forward_passed": phi_runtime.get("bf16_cuda_forward_passed", False),
                    "gpu": phi_runtime.get("gpu"),
                    "peak_cuda_memory_bytes": phi_runtime.get("peak_cuda_memory_bytes"),
                },
            },
            "preregistration": {
                "path": str(preregistration_path),
                "sha256": sha256(preregistration_path) if preregistration_path.is_file() else None,
                "status": "frozen_locally_pending_external_timestamp" if preregistration_path.is_file() else "missing",
                "code_dry_run": {
                    "path": str(dry_run_path),
                    "sha256": sha256(dry_run_path) if dry_run_path.is_file() else None,
                    "decision": (
                        json.loads(dry_run_path.read_text(encoding="utf-8")).get("decision")
                        if dry_run_path.is_file() else "missing"
                    ),
                    "evidence_tier": "simulated_structure_only_not_empirical_evidence",
                },
            },
        },
        "manuscript": {
            "status": "synchronized_to_experiment_1" if manuscript_synchronized else "missing_sync_artifact",
            "source_path": str(manuscript),
            "source_sha256": sha256(manuscript) if manuscript.is_file() else None,
            "pdf_path": str(paper_pdf),
            "pdf_sha256": sha256(paper_pdf) if paper_pdf.is_file() else None,
            "sync_audit_path": str(manuscript_sync_audit),
            "sync_audit_sha256": sha256(manuscript_sync_audit) if manuscript_sync_audit.is_file() else None,
            "modified_by_P6_P9_upgrade": False,
        },
        "manuscript_modified_by_current_upgrade": False,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
