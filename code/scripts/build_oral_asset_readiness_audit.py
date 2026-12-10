#!/usr/bin/env python3
"""Summarize evidence gates for the oral/best-paper research target.

This is an asset audit only. It deliberately does not edit manuscript or
submission files and never promotes blocked human-data gates.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/coling2027"
FRESH = RESULT / "fresh_bridge_replication_20261009"
BRIDGE = FRESH / "four_model_generation_bridge_analysis_joint_v2.json"
LANDSCAPE = FRESH / "model_conditional_landscape_joint_v2.json"
OUT = RESULT / "oral_best_paper_asset_readiness_joint_v2_20261120.json"
REPORT = ROOT / "docs/research/coling2027_oral_best_paper_asset_readiness_joint_v2_20261120.md"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def exists(path: Path) -> bool:
    return path.is_file()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def main() -> None:
    bridge = load(BRIDGE)
    landscape = load(LANDSCAPE)
    status = load(RESULT / "candidate_set_program_20261008/execution_status.json")
    panel_audit = load(RESULT / "reproducibility_lock_20261011/model_panel_modelscope_manifest_audit.json")
    repair = RESULT / "fresh_bridge_replication_20261009/negative_result_repair_audit_20261011.json"
    lock = RESULT / "reproducibility_lock_20261120/research_environment_lock.json"
    lock_payload = load(lock)
    cuda_capture = lock_payload["cuda_gpu"]

    runtime_identity = all(item["runtime_files_match"] for item in panel_audit["models"].values())
    natural = status["experiments"]["experiment_2"]
    p7 = status["decision_validity_upgrade"]["P7_cross_dataset_prediction"]
    decision_utility = landscape["decision_utility"]
    gates = {
        "controlled_candidate_set_diagnostic": {
            "status": "pass",
            "evidence": "experiment_0 validated_complete plus four-model bridge complete",
        },
        "synthetic_language_intervention": {
            "status": "pass",
            "evidence": "experiment_1 validated_complete",
        },
        "four_model_controlled_bridge": {
            "status": "partial_model_conditional",
            "evidence": {
                "path": str(BRIDGE),
                "cross_model_gate_pass": bridge["cross_model_gate_pass"],
                "four_architecture_complete": bridge["four_architecture_complete"],
                "phi_hidden_failures_joint_v2": next(
                    model["conditional_counts"]["hidden_failure"]
                    for model in bridge["models"]
                    if model["model"] == "Phi-3.5-mini-instruct"
                ),
            },
        },
        "natural_human_candidate_validation": {
            "status": "blocked_external_human_observation",
            "evidence": {
                "FANToM_rows": natural["fantom"]["n_rows"],
                "OpenToM_rows": natural["opentom"]["n_rows"],
                "human_marked_eligible": 0,
                "genuine_human_responses_present": status["decision_validity_upgrade"]["P8_human_semantic_permission"]["genuine_human_responses_present"],
            },
        },
        "natural_benchmark_decision_utility": {
            "status": "not_met_on_controlled_bridge_and_natural_scores_not_authorized",
            "evidence": {
                "benchmark_decision_reversal_observed": decision_utility["benchmark_decision_reversal_observed"],
                "pairwise_selected_model": decision_utility["pairwise_selected_model"],
                "full_set_selected_model": decision_utility["full_set_selected_model"],
                "natural_model_scoring_authorized": natural["model_scoring_authorized"],
            },
        },
        "cross_dataset_option_free_prediction": {
            "status": "blocked_by_human_validation_and_scores",
            "evidence": p7["status"],
        },
        "model_identity_and_reproducibility": {
            "status": (
                "pass_runtime_identity_and_active_assets_locked"
                if cuda_capture["torch_cuda_available"]
                else "pass_artifact_identity_lock_cuda_unavailable_at_capture"
            ),
            "evidence": {
                "all_runtime_files_match_modelscope": runtime_identity,
                "lock_path": str(lock),
                "lock_sha256": sha256(lock),
                "lock_artifact_count": len(lock_payload["artifacts"]),
                "torch_cuda_available_at_lock_capture": cuda_capture[
                    "torch_cuda_available"
                ],
                "nvidia_smi_available_at_lock_capture": cuda_capture["nvidia_smi"][
                    "available"
                ],
            },
        },
    }
    report = {
        "decision": "oral_best_paper_asset_readiness_audit_complete",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "research assets only; manuscript and submission package untouched",
        "active_controlled_inputs": {
            "bridge": str(BRIDGE),
            "bridge_sha256": sha256(BRIDGE),
            "landscape": str(LANDSCAPE),
            "landscape_sha256": sha256(LANDSCAPE),
            "phi_scoring_contract": "joint_prompt_candidate_suffix_v2",
        },
        "target": "external-validity, decision-utility, and predictive-validity evidence for oral/best-paper consideration",
        "gates": gates,
        "remaining_decisive_gates": [
            "genuine two-annotator plus adjudicator natural candidate validation on FANToM and OpenToM",
            "authorized natural scoring under the frozen four-model panel",
            "a preregistered benchmark/model-selection or screening utility change",
            "no-refit FANToM-to-OpenToM option-free generation prediction",
        ],
        "claim_boundary": "Controlled bridge results remain model-conditional; no universal source-routing or oral/best-paper claim is licensed until the natural human and held-out prediction gates pass.",
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT.write_text(
        "# Oral/best-paper research-asset readiness (joint-v2, 2026-11-20)\n\n"
        "This audit covers research assets only; it does not modify the manuscript or submission package.\n\n"
        "## Gates\n\n"
        + "\n".join(f"- **{name}:** `{value['status']}` — {value['evidence']}" for name, value in gates.items())
        + "\n\n## Decisive remaining gates\n\n"
        + "\n".join(f"{i}. {item}" for i, item in enumerate(report["remaining_decisive_gates"], 1))
        + "\n\n## Boundary\n\n"
        + report["claim_boundary"] + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(OUT), "remaining_gates": len(report["remaining_decisive_gates"]), "runtime_identity": runtime_identity}, indent=2))


if __name__ == "__main__":
    main()
