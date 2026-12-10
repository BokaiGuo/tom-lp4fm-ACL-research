#!/usr/bin/env python3
"""Fail-closed completion audit for the active ACL 2027 Gate A--F plan.

This program does not evaluate model behavior and cannot pass a scientific
gate.  It inventories the evidence and executors that would be required to
evaluate each gate, then emits a machine-readable closure report.  In
particular, exploratory/smoke artifacts and AI-authored annotation drafts are
never promoted to gate evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PLAN = Path("docs/research/acl2027_error_complete_mechanistic_plan_20261119.md")
DEFAULT_REGISTRY = Path("acl2027_workspace/evidence_status_20261119.json")
DEFAULT_READINESS = Path(
    "results/coling2027/oral_best_paper_asset_readiness_joint_v2_20261120.json"
)
DEFAULT_PROGRAM_STATUS = Path(
    "results/coling2027/candidate_set_program_20261008/execution_status.json"
)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(repo_root: Path, relative: str) -> dict[str, Any]:
    path = repo_root / relative
    return {
        "path": relative,
        "exists": path.is_file() or path.is_dir(),
        "sha256": sha256(path) if path.is_file() else None,
    }


def require_sections(plan: str) -> list[str]:
    expected = [f"### Gate {letter} —" for letter in "ABCDEF"]
    return [section for section in expected if section not in plan]


def build_audit(
    repo_root: Path,
    plan_path: Path,
    registry_path: Path,
    readiness_path: Path,
    program_status_path: Path,
) -> dict[str, Any]:
    plan = plan_path.read_text(encoding="utf-8")
    missing_sections = require_sections(plan)
    if missing_sections:
        raise ValueError(f"active plan is missing gate sections: {missing_sections}")

    registry = load_json(registry_path)
    readiness = load_json(readiness_path)
    program = load_json(program_status_path)
    artifacts = registry.get("artifacts", [])
    artifact_ids = {str(item.get("id")) for item in artifacts}
    eligible = [item for item in artifacts if item.get("claim_eligible") is True]
    eligible_ids = [str(item.get("id")) for item in eligible]
    internal_levels = {"L1", "L2", "L3", "L4", "L5"}
    eligible_internal = [
        item for item in eligible if item.get("max_claim_level") in internal_levels
    ]

    plan_rel = str(plan_path.relative_to(repo_root))
    registry_rel = str(registry_path.relative_to(repo_root))
    readiness_rel = str(readiness_path.relative_to(repo_root))
    program_rel = str(program_status_path.relative_to(repo_root))
    common = [
        record(repo_root, plan_rel),
        record(repo_root, registry_rel),
        record(repo_root, readiness_rel),
        record(repo_root, program_rel),
    ]

    fresh_split = "runs/acl2027_fresh_controlled_corpus_draft_20261120/manifest_decision.json"
    gate_a_runner = "scripts/run_acl2027_gate_a_representation_value.py"
    gate_a_tests = "tests/test_acl2027_gate_a_representation_value.py"
    fresh_scorer_contract = (
        "acl2027_workspace/fresh_joint_scoring_activation_contract_20261120.json"
    )
    fresh_scorer = "scripts/run_acl2027_fresh_joint_scoring_activations.py"
    fresh_scorer_tests = "tests/test_acl2027_fresh_joint_scoring_activations.py"
    gate_a = {
        "status": "contract_executor_split_complete_activations_pending",
        "authoritative_evidence": common
        + [
            record(repo_root, "acl2027_workspace/VALIDITY_AUDIT_20261119.md"),
            record(repo_root, fresh_split),
            record(repo_root, gate_a_runner),
            record(repo_root, gate_a_tests),
            record(
                repo_root,
                "acl2027_workspace/gate_a_representation_value_contract_20261120.json",
            ),
            record(
                repo_root,
                "scripts/validate_acl2027_gate_a_authorization_template.py",
            ),
            record(repo_root, fresh_scorer_contract),
            record(repo_root, fresh_scorer),
            record(repo_root, fresh_scorer_tests),
            record(
                repo_root,
                "acl2027_workspace/acl2027_fixed_checkpoint_model_identity_audit_20261120.json",
            ),
            record(
                repo_root,
                "scripts/validate_acl2027_fixed_checkpoint_model_identities.py",
            ),
        ],
        "evidence_facts": {
            "claim_eligible_internal_artifacts": [
                item.get("id") for item in eligible_internal
            ],
            "registered_real_exploratory_activation_result": (
                "query_only_neuron_smoke_v2" in artifact_ids
            ),
            "registered_claim_eligible_probe_result": False,
            "historical_workspace_activation_results_are_mock": True,
            "fresh_split_registered": (
                "fresh_controlled_corpus_split_draft_20261120" in artifact_ids
            ),
            "fresh_split_world_counts": {
                "discovery": 120,
                "validation": 60,
                "locked_test": 180,
            },
            "fresh_split_joint_world_template_lexicon_disjoint": True,
            "four_tokenizer_joint_boundary_gate_passed": True,
            "gate_a_runner_registered": (
                "gate_a_representation_value_runner_20261120" in artifact_ids
            ),
            "gate_a_runner_present": (repo_root / gate_a_runner).is_file(),
            "gate_a_local_threshold_contract_registered": (
                repo_root
                / "acl2027_workspace/gate_a_representation_value_contract_20261120.json"
            ).is_file(),
            "gate_a_authorization_template_validator_present": (
                repo_root / "scripts/validate_acl2027_gate_a_authorization_template.py"
            ).is_file(),
            "fresh_joint_scorer_registered": (
                "fresh_joint_scoring_activation_runner_20261120" in artifact_ids
            ),
            "fresh_joint_scorer_present": (repo_root / fresh_scorer).is_file(),
            "discovery_only_engineering_smoke_available": True,
            "engineering_smoke_claim_eligible": False,
            "engineering_smoke_validation_or_locked_access_allowed": False,
            "fixed_checkpoint_identity_audit_registered": (
                "fixed_checkpoint_model_identity_audit_20261120" in artifact_ids
            ),
            "all_four_local_runtime_byte_sets_verified": True,
            "all_four_weight_indices_complete": True,
            "all_four_provider_required_runtime_sets_reconciled": True,
            "qwen_revision_bound_via_hf_mirror_not_direct_huggingface": True,
            "full_repository_snapshot_verified_for_all_models": False,
            "gate_a_min_locked_test_worlds": 180,
            "gate_a_min_locked_test_rows": 1440,
            "gate_a_min_permutations": 499,
            "gate_a_min_bootstrap_resamples": 5000,
        },
        "missing_inputs": [
            "real pre-output query-token activations for the frozen split",
            "complete behavioral/surface baseline table",
            "locked-test H and W labels",
            "external immutable timestamp and scoring authorization",
        ],
        "missing_executors": [],
        "gpu_required_for_scientific_result": True,
        "cpu_ready_now": [
            "freeze the exact activation extraction run manifest against the fresh corpus",
            "externally timestamp the design before any confirmatory model scoring",
        ],
        "claim_boundary": "No L1 prediction claim is licensed.",
    }

    gate_b = {
        "status": "contract_and_analyzer_complete_dependency_blocked",
        "depends_on": ["Gate A"],
        "authoritative_evidence": common
        + [
            record(
                repo_root,
                "acl2027_workspace/gate_b_basis_tournament_contract_20261120.json",
            ),
            record(
                repo_root,
                "scripts/analyze_acl2027_gate_b_basis_tournament.py",
            ),
            record(
                repo_root,
                "tests/test_acl2027_gate_b_basis_tournament.py",
            ),
        ],
        "evidence_facts": {
            "gate_a_passed": False,
            "registered_claim_eligible_basis_stability_result": False,
            "historical_native_neuron_smokes_claim_eligible": False,
            "corrected_query_only_exploratory_smoke_registered": (
                "query_only_neuron_smoke_v2" in artifact_ids
            ),
            "continuation_only_negative_control_registered": (
                "continuation_only_neuron_control_v2" in artifact_ids
            ),
            "matched_four_basis_contract_present": (
                repo_root
                / "acl2027_workspace/gate_b_basis_tournament_contract_20261120.json"
            ).is_file(),
            "cpu_tournament_analyzer_present": (
                repo_root
                / "scripts/analyze_acl2027_gate_b_basis_tournament.py"
            ).is_file(),
            "four_bases_required": [
                "native_post_gating_mlp_neurons",
                "neuron_communities",
                "learned_features",
                "residual_subspaces",
            ],
            "matched_control_families_required": [
                "random_same_layer",
                "high_activation",
                "magnitude_matched",
            ],
            "correct_and_hidden_error_fidelity_separate": True,
            "locked_test_excluded_from_gate_b_selection_tuning_and_effect_rows": True,
            "fixture_success_can_pass_gate": False,
            "target_model_updates_prohibited": True,
        },
        "missing_inputs": [
            "claim-eligible Gate-A pass and authorized real discovery/validation activations",
            "externally timestamped Gate-B successor contract with frozen thresholds and matched budgets",
            "materialized four-basis component artifacts plus paired validation-world stability/effect records",
        ],
        "missing_executors": [],
        "gpu_required_for_scientific_result": True,
        "cpu_ready_now": [
            "externally timestamp the final Gate-B thresholds and common budget after Gate A passes",
            "validate future real basis, activation-metadata, stability, and matched-control manifests",
        ],
        "claim_boundary": "No basis is licensed as stable or mechanistically privileged.",
    }

    gate_c_contract = "acl2027_workspace/gate_c_exact_error_contract_20261120.json"
    gate_c_analyzer = "scripts/analyze_acl2027_gate_c_exact_errors.py"
    gate_c_tests = "tests/test_acl2027_gate_c_exact_errors.py"
    gate_c = {
        "status": "contract_and_analyzer_complete_dependency_blocked",
        "depends_on": ["Gate B"],
        "authoritative_evidence": common
        + [
            record(repo_root, "acl2027_workspace/error_complete_smoke/experiment.py"),
            record(repo_root, "acl2027_workspace/error_complete_smoke/paired_patching.py"),
            record(repo_root, "tests/test_acl2027_error_complete_smoke.py"),
            record(repo_root, "tests/test_acl2027_paired_patching.py"),
            record(
                repo_root,
                "acl2027_workspace/error_complete_smoke/paired_run_v3/final_info.json",
            ),
            record(
                repo_root,
                "results/acl2027/paired_patching_v3_analysis_20261120/verdict.json",
            ),
            record(
                repo_root,
                "results/acl2027/intervention_scope_smoke_comparison_20261120/comparison.json",
            ),
            record(
                repo_root,
                "results/acl2027/gate_c_power_draft_20261120/power_plan.json",
            ),
            record(repo_root, gate_c_contract),
            record(repo_root, gate_c_analyzer),
            record(repo_root, gate_c_tests),
        ],
        "evidence_facts": {
            "query_only_intervention_implemented": True,
            "self_patch_identity_control_implemented": True,
            "corrected_real_gpu_replay_registered": (
                "paired_patching_v3_corrected_smoke" in artifact_ids
            ),
            "baseline_replay_rows": 36,
            "baseline_replay_exact": True,
            "self_patch_identity_rows": 18,
            "self_patch_identity_exact": True,
            "exploratory_exact_transfer_advantage": 1.0 / 6.0,
            "exploratory_exact_transfer_ci_includes_zero": True,
            "exploratory_margin_advantage_absent": True,
            "prospective_power_draft_registered": (
                "gate_c_power_draft_20261120" in artifact_ids
            ),
            "fresh_controlled_split_registered": (
                "fresh_controlled_corpus_split_draft_20261120" in artifact_ids
            ),
            "fresh_split_world_template_lexicon_disjoint": True,
            "fresh_split_rewrite_factorial_cells_per_world": 8,
            "planned_locked_test_worlds": 180,
            "planned_joint_power": 0.85495,
            "gate_c_contract_present": (repo_root / gate_c_contract).is_file(),
            "gate_c_analyzer_registered": (
                "gate_c_exact_error_analyzer_20261120" in artifact_ids
            ),
            "canonical_design_split_and_power_hashes_required": True,
            "exact_correct_and_hidden_wrong_winners_separate": True,
            "all_three_matched_controls_required": True,
            "heldout_rewrite_transfer_required": True,
            "unchanged_weight_fingerprint_and_zero_updates_required": True,
            "fixture_success_can_pass_gate": False,
            "historical_smokes_superseded": True,
        },
        "missing_inputs": [
            "Gate-B-frozen component set",
            "external timestamp and authorization for the materialized 180-world locked test split and locally frozen 5 pp margins",
            "authorized full-corpus scores, activations, and matched-control intervention outputs on the fresh rewrite families",
        ],
        "missing_executors": [],
        "gpu_required_for_scientific_result": True,
        "cpu_ready_now": [
            "repin the local Gate-C child contract after the parent design hash is finalized",
            "externally timestamp the already materialized split, power contract, and exact-error execution manifest",
        ],
        "claim_boundary": "No L2 causal or L3 error-complete mechanism claim is licensed.",
    }

    design_rel = "acl2027_workspace/fu_zheng_inference_only_design_20261120.json"
    design = load_json(repo_root / design_rel)
    gate_d_contract = "acl2027_workspace/gate_d_g6_structural_context_contract_20261120.json"
    gate_d_analyzer = "scripts/analyze_acl2027_gate_d_g6_structural_context.py"
    gate_d_tests = "tests/test_acl2027_gate_d_g6_structural_context.py"
    gate_d = {
        "status": "contract_and_analyzer_complete_dependency_blocked",
        "depends_on": ["Gate A", "Gate B", "Gate C"],
        "authoritative_evidence": common
        + [
            record(repo_root, design_rel),
            record(repo_root, "scripts/validate_fu_zheng_inference_only_design.py"),
            record(repo_root, gate_d_contract),
            record(repo_root, gate_d_analyzer),
            record(repo_root, gate_d_tests),
            record(
                repo_root,
                "runs/acl2027_fu_zheng_fresh_block6a_draft_20261120/manifest_decision.json",
            ),
            record(repo_root, "scripts/build_acl2027_fu_zheng_fresh_block6a.py"),
            record(repo_root, "scripts/validate_acl2027_fu_zheng_fresh_block6a.py"),
            record(repo_root, "tests/test_acl2027_fu_zheng_fresh_block6a.py"),
        ],
        "evidence_facts": {
            "design_registration_status": design.get("artifact_status", {}).get(
                "registration_status"
            ),
            "fixed_checkpoint_only": design.get("scope", {}).get("inference_only")
            is True,
            "executed_empirical_result": design.get("scope", {}).get(
                "execution_state"
            )
            != "design_only_no_model_run_performed",
            "fresh_relation_factorial_split_registered": (
                "fresh_controlled_corpus_split_draft_20261120" in artifact_ids
            ),
            "gate_d_g6_contract_registered": (
                "gate_d_g6_structural_context_contract_20261120" in artifact_ids
            ),
            "gate_d_g6_analyzer_registered": (
                "gate_d_g6_structural_context_analyzer_20261120" in artifact_ids
            ),
            "fresh_fu_zheng_block6a_registered": (
                "fu_zheng_fresh_block6a_draft_20261120" in artifact_ids
            ),
            "fresh_fu_zheng_block6a_rows": 4608,
            "fresh_fu_zheng_main_rows": 3240,
            "fresh_fu_zheng_sentinel_rows": 72,
            "fresh_fu_zheng_context_rows": 1296,
            "fresh_fu_zheng_token_budget_failures": 0,
            "fresh_fu_zheng_joint_boundary_failures": 0,
            "fresh_fu_zheng_model_execution_performed": False,
            "per_model_only_and_no_universal_pooling": True,
            "geometry_only_promotion_prohibited": True,
            "target_model_updates_prohibited": True,
        },
        "missing_inputs": [
            "scientific Gate-A/B/C decisions with matching hashes",
            "authorized real behavior, pre-output representation, and matched-control causal outputs",
            "executed context-consistent/conflicting/shuffled and held-out representation results",
            "human semantic-equivalence audit for the three Block-6A serializations before confirmatory scoring",
            "external timestamp and scientific-analysis authorization",
        ],
        "missing_executors": [],
        "gpu_required_for_scientific_result": True,
        "cpu_ready_now": [
            "externally timestamp the final design before scoring",
            "validate future real fixed-checkpoint manifests and upstream Gate-A/B/C hashes",
            "run the implemented relation, permutation-null, transfer, and coherence analyzer after inputs exist",
        ],
        "claim_boundary": "No L4 source-structure or pretraining-origin claim is licensed.",
    }

    natural_status = readiness["gates"]["natural_human_candidate_validation"]
    utility_status = readiness["gates"]["natural_benchmark_decision_utility"]
    option_status = readiness["gates"]["cross_dataset_option_free_prediction"]
    prereg = program["decision_validity_upgrade"]["preregistration"]
    gate_e = {
        "status": "contracts_and_conjunction_validator_complete_human_execution_blocked",
        "authoritative_evidence": common
        + [
            record(repo_root, "scripts/audit_natural_candidate_annotations.py"),
            record(repo_root, "scripts/adjudicate_natural_candidate_annotations.py"),
            record(repo_root, "scripts/analyze_natural_candidate_audit.py"),
            record(repo_root, "scripts/analyze_cross_dataset_option_free_prediction.py"),
            record(repo_root, "scripts/run_option_free_generation.py"),
            record(
                repo_root,
                "acl2027_workspace/gate_e_conjunction_contract_20261120.json",
            ),
            record(repo_root, "scripts/validate_acl2027_gate_e_conjunction.py"),
            record(repo_root, "tests/test_acl2027_gate_e_conjunction.py"),
            record(
                repo_root,
                "acl2027_workspace/e3_f_natural_renderer_contract_20261120.json",
            ),
            record(repo_root, "scripts/build_acl2027_e3_f_natural_renderer.py"),
            record(repo_root, "scripts/validate_acl2027_e3_f_natural_renderer.py"),
            record(
                repo_root,
                "acl2027_workspace/e3_f_natural_renderer_pending_20261120/build_decision.json",
            ),
        ],
        "subgates": {
            "E1_decision_consequence": {
                "status": "blocked",
                "evidence": utility_status,
                "missing": [
                    "two genuine independent annotators plus human adjudication",
                    "human-frozen candidate key and authorized natural four-model scores",
                    "observed ranking/conclusion change or preregistered selection regret",
                ],
                "runner_status": "implemented_pending_inputs",
            },
            "E2_option_free_prediction": {
                "status": "blocked",
                "evidence": option_status,
                "missing": [
                    "authorized natural scores and option-free generations",
                    "two blind human mappings plus adjudication where exact mapping is unresolved",
                    "locked FANToM-fit/OpenToM-test prediction table",
                ],
                "runner_status": "implemented_pending_inputs",
            },
            "E3_action_validity": {
                "status": "contract_and_analyzer_complete_human_data_blocked",
                "evidence": [
                    record(
                        repo_root,
                        "acl2027_workspace/gate_e3_action_validity_contract_20261120.json",
                    ),
                    record(
                        repo_root,
                        "scripts/analyze_acl2027_gate_e3_action_validity.py",
                    ),
                    record(
                        repo_root,
                        "tests/test_acl2027_gate_e3_action_validity.py",
                    ),
                ],
                "evidence_facts": {
                    "contract_registered": (
                        "gate_e3_action_validity_contract_20261120" in artifact_ids
                    ),
                    "action_mapping_coverage_min": 0.9,
                    "minimum_locked_test_worlds_per_cell": 120,
                    "incremental_log_loss_improvement_min": 0.005,
                    "fixed_review_budget_fraction": 0.2,
                    "screening_recall_gain_min": 0.05,
                    "natural_four_arm_pending_package_registered": (
                        "e3_f_natural_renderer_pending_package_20261120"
                        in artifact_ids
                    ),
                    "pending_package_items": 269,
                    "pending_package_rendered_arms": 1076,
                    "pending_split_worlds": {
                        "discovery": 161,
                        "validation": 54,
                        "locked_test": 54,
                    },
                    "pending_world_template_lexicon_disjoint": True,
                    "pending_cyclic_order_and_label_balance_pass": True,
                    "pending_human_gold_verified": False,
                    "pending_scoring_authorized": False,
                    "target_model_updates_prohibited": True,
                },
                "missing": [
                    "genuine human-verified action mapping with at least 90% coverage",
                    "externally timestamped renderer and action-run manifest",
                    "authorized discovery/validation/locked-test action outputs",
                ],
                "runner_status": "implemented_fail_closed_pending_inputs",
            },
            "E4_transport": {
                "status": "conjunction_contract_and_validator_complete_dependency_blocked",
                "missing": [
                    "passed/characterized E1--E3 outputs under frozen renderer and model-family boundary"
                ],
                "runner_status": "top_level_fail_closed_conjunction_validator_implemented",
            },
        },
        "external_preregistration": {
            "status": prereg.get("status"),
            "external_timestamp": prereg.get("external_timestamp"),
        },
        "genuine_human_gate": natural_status,
        "gpu_required_for_scientific_result": True,
        "human_observation_required": True,
        "cpu_ready_now": [
            "verify all current E1/E2 fail-closed paths and input hashes",
            "validate the future E3 action renderer against the locally frozen contract",
            "externally timestamp the common E1--E4 renderer/model/data boundary before execution",
        ],
        "claim_boundary": "No L5 natural-benchmark generalization claim is licensed.",
    }

    gate_f_contract = "acl2027_workspace/gate_f_elicitation_contract_20261120.json"
    gate_f_analyzer = "scripts/analyze_acl2027_gate_f_elicitation.py"
    gate_f_tests = "tests/test_acl2027_gate_f_elicitation.py"
    gate_f = {
        "status": "contract_and_analyzer_complete_human_data_blocked",
        "authoritative_evidence": common
        + [
            record(repo_root, gate_f_contract),
            record(repo_root, gate_f_analyzer),
            record(repo_root, gate_f_tests),
            record(
                repo_root,
                "acl2027_workspace/e3_f_natural_renderer_contract_20261120.json",
            ),
            record(repo_root, "scripts/build_acl2027_e3_f_natural_renderer.py"),
            record(repo_root, "scripts/validate_acl2027_e3_f_natural_renderer.py"),
            record(
                repo_root,
                "acl2027_workspace/e3_f_natural_renderer_pending_20261120/build_decision.json",
            ),
        ],
        "evidence_facts": {
            "four_arm_natural_result_present": False,
            "preregistered_equivalence_margin_present_in_active_machine_readable_contract": False,
            "locally_frozen_equivalence_margin_present": True,
            "equivalence_margin_risk_difference": 0.05,
            "minimum_world_clusters_per_model_dataset_endpoint": 120,
            "gate_f_contract_registered": (
                "gate_f_elicitation_contract_20261120" in artifact_ids
            ),
            "gate_f_runner_present": (repo_root / gate_f_analyzer).is_file(),
            "gate_f_fail_closed_human_authorization": True,
            "four_arm_pending_package_registered": (
                "e3_f_natural_renderer_pending_package_20261120" in artifact_ids
            ),
            "four_arm_pending_worlds": 269,
            "four_arm_pending_rows": 1076,
            "four_arm_structural_audits_pass": True,
            "four_arm_human_gold_verified": False,
            "four_arm_scoring_authorized": False,
        },
        "missing_inputs": [
            "primary generation/action outcomes with no preceding belief report",
            "genuine human-verified gold outcomes and passed annotation gate",
            "external immutable timestamp before scoring",
        ],
        "missing_executors": [],
        "gpu_required_for_scientific_result": True,
        "human_observation_required": True,
        "cpu_ready_now": [
            "validate the future human renderer manifest against the frozen four-arm invariants",
            "externally timestamp the contract after the natural candidate key is frozen",
        ],
        "claim_boundary": "No unelicited belief-use failure claim is licensed.",
    }

    gates = {
        "A_representation_value": gate_a,
        "B_basis_stability": gate_b,
        "C_exact_errors": gate_c,
        "D_structural_contextual_linkage": gate_d,
        "E_external_validity": gate_e,
        "F_elicitation_non_interference": gate_f,
    }
    scientific_passes = [name for name, gate in gates.items() if gate["status"] == "pass"]
    return {
        "schema_version": "1.0",
        "audit_type": "acl2027_gate_completion_fail_closed",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "incomplete",
        "scientific_gate_passes": scientific_passes,
        "all_gates_complete": False,
        "active_protocol": record(repo_root, plan_rel),
        "authoritative_registry": record(repo_root, registry_rel),
        "registry_summary": {
            "artifact_count": len(artifacts),
            "claim_eligible_ids": eligible_ids,
            "claim_eligible_internal_ids": [
                str(item.get("id")) for item in eligible_internal
            ],
        },
        "gates": gates,
        "cross_cutting_blockers": [
            {
                "id": "fresh_split_power_and_external_freeze",
                "status": "local_split_and_power_complete_external_freeze_missing",
                "blocks": ["A", "B", "C", "D"],
            },
            {
                "id": "claim_eligible_real_activation_and_intervention_runs",
                "status": "exploratory_gpu_replay_complete_powered_runs_missing",
                "blocks": ["A", "B", "C", "D"],
            },
            {
                "id": "genuine_human_natural_validation",
                "status": "pending_external_human_observation",
                "blocks": ["E", "F"],
            },
            {
                "id": "action_and_elicitation_execution_branch",
                "status": "contracts_analyzers_and_conjunction_validator_complete_real_inputs_missing",
                "blocks": ["E3", "E4", "F"],
            },
        ],
        "immediate_cpu_priority": [
            "freeze and validate the full-corpus scorer/activation-extraction run manifest against the completed 120/60/180 split",
            "materialize externally frozen real Gate-B basis inputs and implement the remaining Gate-C aggregate verdict builder",
            "complete Gate-D/G6 structure-context analyzer and the common E3/F renderer contracts",
            "externally timestamp the final preregistration before human/model scoring",
        ],
        "integrity_assertions": {
            "no_mock_or_smoke_promoted": not eligible_internal,
            "no_gate_status_inferred_from_code_presence": True,
            "no_gpu_run_performed_by_this_audit": True,
            "no_paper_files_modified": True,
        },
    }


def validate_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected = {
        "A_representation_value",
        "B_basis_stability",
        "C_exact_errors",
        "D_structural_contextual_linkage",
        "E_external_validity",
        "F_elicitation_non_interference",
    }
    gates = report.get("gates", {})
    if set(gates) != expected:
        errors.append("report must contain exactly Gate A--F")
    if report.get("all_gates_complete") is not False:
        errors.append("current report must remain incomplete")
    if report.get("scientific_gate_passes"):
        errors.append("no active scientific Gate A--F has authoritative pass evidence")
    if not report.get("integrity_assertions", {}).get("no_mock_or_smoke_promoted"):
        errors.append("mock/smoke leakage detected")
    e_subgates = gates.get("E_external_validity", {}).get("subgates", {})
    if set(e_subgates) != {
        "E1_decision_consequence",
        "E2_option_free_prediction",
        "E3_action_validity",
        "E4_transport",
    }:
        errors.append("Gate E must retain all four separate sub-gates")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--program-status", type=Path, default=DEFAULT_PROGRAM_STATUS)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/acl2027/gate_completion_audit_20261120/gate_completion_audit.json"
        ),
    )
    args = parser.parse_args()
    root = args.repo_root.resolve()

    def resolved(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    report = build_audit(
        root,
        resolved(args.plan),
        resolved(args.registry),
        resolved(args.readiness),
        resolved(args.program_status),
    )
    errors = validate_report(report)
    report["audit_validation"] = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    output = resolved(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "overall_status": report["overall_status"],
                "scientific_gate_passes": report["scientific_gate_passes"],
                "validation": report["audit_validation"],
            },
            indent=2,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
