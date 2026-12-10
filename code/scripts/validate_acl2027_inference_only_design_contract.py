#!/usr/bin/env python3
"""Fail-closed validator for the ACL 2027 inference-only design contract.

This validator checks the *design*, not scientific results.  The checked-in
contract is deliberately scoring-unauthorized: incomplete splits, power
thresholds, or external timestamps must remain explicit and may never be
silently interpreted as defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    REPO_ROOT
    / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
)

TOP_LEVEL_FIELDS = {
    "schema_version",
    "contract_id",
    "status",
    "created_at",
    "frozen_at",
    "protocol",
    "literature",
    "registry",
    "scientific_object",
    "scope",
    "claim_policy",
    "models",
    "input_artifacts",
    "splits",
    "power_contract",
    "estimands",
    "candidate_set_contract",
    "scoring_contract",
    "factor_blocks",
    "representation_contract",
    "component_selection",
    "interventions",
    "analysis_plan",
    "invariants",
    "gates",
    "falsifiers",
    "citations",
    "planned_outputs",
    "execution_manifest_required_fields",
}

REQUIRED_ESTIMANDS = {
    "P",
    "F",
    "H",
    "W",
    "V",
    "A_correct",
    "A_error",
    "rho_AB",
}

REQUIRED_INVARIANTS = {
    "fixed_weights_no_training",
    "real_data_class",
    "joint_disjoint_split",
    "matched_world_query_candidates",
    "offline_visible_separation",
    "joint_token_boundary",
    "final_query_token",
    "exact_winner_and_class_separation",
    "selection_freeze",
    "matched_budgets_and_controls",
    "block_6A_semantics",
    "block_6B_semantics",
    "artifact_hashes",
    "fail_closed_missing_real_input",
}

REQUIRED_GATES = {"G0", "A", "B", "C", "D", "G6", "E1", "E2", "E3", "E4", "F"}

ALLOWED_GATE_STATUSES = {
    "design_incomplete_scoring_unauthorized",
    "dependency_blocked_scoring_unauthorized",
    "external_human_gate_blocked",
}

REQUIRED_CITATIONS = {
    "fu2024_plateaus",
    "fu2024_general_cg",
    "fu2025_distributional_cg",
    "xuanyuan2025_task_description",
    "yang2026_schema_representation",
    "an2023_context_examples",
    "an2023_skill_selection",
    "an2024_context_utilization",
    "latent_taxonomies_2026",
    "goodfire_clean_2026",
    "goodfire_neuron_basis_2026",
    "circuits_errors_2026",
    "elicitation_changes_action_2026",
}

REQUIRED_EXECUTION_FIELDS = {
    "contract_id",
    "contract_sha256",
    "external_registration_timestamp",
    "protocol_sha256",
    "registry_sha256",
    "model_panel_sha256",
    "model_analysis_id",
    "checkpoint_revision",
    "model_file_hashes",
    "tokenizer_hashes",
    "precision",
    "runtime_versions",
    "no_grad_or_inference_mode",
    "pre_run_weight_fingerprint",
    "post_run_weight_fingerprint",
    "parameter_update_count",
    "input_artifact_hashes",
    "split_manifest_sha256",
    "split_partition",
    "renderer_sha256",
    "scorer_sha256",
    "prompt_sha256",
    "joint_token_boundary_verified",
    "query_position_verified",
    "component_selection_manifest_sha256",
    "intervention_budget_manifest_sha256",
    "output_artifact_hashes",
    "authorization_status",
    "gate_dependencies_satisfied",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SCOPE_FIELDS = {
    "inference_only",
    "fixed_target_weights",
    "parameter_updates_allowed",
    "pretraining_allowed",
    "continued_pretraining_allowed",
    "fine_tuning_allowed",
    "lora_or_adapter_training_allowed",
    "weight_editing_allowed",
    "gradient_updates_allowed",
    "optimizer_steps_allowed",
    "model_substitution_allowed_after_freeze",
    "allowed_operations",
    "claim_boundary",
}

CLAIM_POLICY_FIELDS = {
    "registration_status",
    "external_timestamp",
    "external_registry_url",
    "current_max_claim_level",
    "result_claims_allowed",
    "scoring_authorized",
    "activation_extraction_authorized",
    "intervention_authorized",
    "required_transition",
    "forbidden_claims",
    "evidence_ladder",
}

MODEL_FIELDS = {
    "panel_manifest",
    "panel_freeze_date",
    "precision",
    "quantization_allowed",
    "selection_rule",
    "checkpoints",
}

CHECKPOINT_FIELDS = {
    "analysis_id",
    "model_id",
    "revision",
    "role",
    "fixed_weights",
    "substitution_allowed",
    "config_sha256",
    "tokenizer_sha256",
}

INPUT_ARTIFACT_FIELDS = {"id", "path", "sha256", "data_class", "claim_eligible"}

SPLIT_FIELDS = {
    "status",
    "scoring_authorized",
    "analysis_unit",
    "cluster_unit",
    "partition_names",
    "required_disjoint_axes",
    "partitions",
    "membership_manifest_path",
    "membership_manifest_sha256",
    "current_pilot",
    "selection_rule",
    "leakage_action",
}

POWER_FIELDS = {
    "status",
    "scoring_authorized",
    "simulation_path",
    "simulation_sha256",
    "simulation_seed",
    "target_world_count",
    "smallest_effect_of_interest",
    "gate_c_error_lift_margin",
    "gate_c_correct_noninferiority_margin",
    "gate_f_equivalence_margin",
    "multiple_testing_procedure",
    "required_method",
    "null_policy",
}

SCORING_FIELDS = {
    "status",
    "scoring_authorized",
    "tokenization",
    "joint_boundary_required",
    "isolated_suffix_tokenization_forbidden",
    "score",
    "candidate_visibility_for_offline_audit",
    "query_activation_position",
    "candidate_boundary_definition",
    "prompt_hash_required",
    "tokenizer_hash_required",
    "baseline_replay_tolerance",
    "self_patch_identity_tolerance",
    "tolerance_status",
    "on_boundary_mismatch",
}

GATE_BASE_FIELDS = {
    "name",
    "status",
    "depends_on",
    "thresholds",
    "decision",
    "empirical_results",
    "on_fail",
}

GATE_THRESHOLD_FIELDS = {
    "G0": {
        "all_required_invariants_pass",
        "all_required_hashes_match",
        "split_overlap_count",
        "unauthorized_rows",
    },
    "A": {
        "status",
        "heldout_log_loss_improvement_min",
        "calibration_improvement_min",
        "permutation_alpha",
    },
    "B": {
        "status",
        "bootstrap_stability_min",
        "matched_control_effect_min",
        "rewrite_transfer_min",
    },
    "C": {
        "status",
        "error_agreement_lift_lcb_min",
        "correct_agreement_noninferiority_margin",
        "heldout_rewrite_families_min",
        "matched_control_families_required",
        "self_patch_identity_required",
    },
    "D": {
        "status",
        "behavior_above_surface_baseline_min",
        "hierarchy_permutation_alpha",
        "coherent_behavior_representation_causal_change_required",
    },
    "G6": {
        "status",
        "heldout_relation_advantage_min",
        "within_relation_minus_cross_relation_min",
        "representation_transfer_required",
        "pretraining_origin_claim_allowed",
    },
    "E1": {
        "genuine_independent_annotators_min",
        "human_adjudicator_min",
        "provenance_cohen_kappa_min",
        "insertion_validity_agreement_min",
        "decision_change_or_preregistered_selection_regret_required",
    },
    "E2": {
        "mapping_coverage_min",
        "heldout_risk_difference_ci_low_min",
        "calibration_slope_positive",
        "named_models_with_consistent_direction_min",
        "beat_pairwise_margin_length_frequency_baselines",
    },
    "E3": {
        "status",
        "action_mapping_coverage_min",
        "audit_incremental_utility_min",
        "independent_gold_outcome_required",
    },
    "E4": {
        "status",
        "renderer_hash_match_required",
        "interface_transport_min",
        "model_family_boundary_predeclared",
    },
    "F": {
        "status",
        "equivalence_margin",
        "all_four_arms_required",
        "world_clustered_equivalence_test_required",
    },
}


def load_contract(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("design contract must be a JSON object")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object(value: Any, name: str, errors: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        errors.append(f"{name} must be an object")
        return {}
    return value


def _string_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _unknown_keys(
    value: dict[str, Any], allowed: set[str], name: str, errors: list[str]
) -> None:
    unknown = set(value) - allowed
    if unknown:
        errors.append(f"{name} has unknown fields: {sorted(unknown)}")


def _validate_iso_timestamp(value: Any, name: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str):
        errors.append(f"{name} must be an ISO-8601 string")
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        errors.append(f"{name} is not valid ISO-8601")
        return None
    if parsed.tzinfo is None:
        errors.append(f"{name} must include a timezone offset")
    return parsed


def _safe_repo_path(value: Any, name: str, repo_root: Path, errors: list[str]) -> Path | None:
    if not isinstance(value, str) or not value:
        errors.append(f"{name} must be a non-empty repository-relative path")
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        errors.append(f"{name} must be repository-relative without '..'")
        return None
    resolved = (repo_root / path).resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError:
        errors.append(f"{name} resolves outside the repository")
        return None
    return resolved


def _validate_file_reference(
    value: Any,
    name: str,
    repo_root: Path,
    errors: list[str],
    *,
    verify_hashes: bool,
) -> None:
    ref = _object(value, name, errors)
    path = _safe_repo_path(ref.get("path"), f"{name}.path", repo_root, errors)
    expected_hash = ref.get("sha256")
    if not isinstance(expected_hash, str) or not SHA256_RE.fullmatch(expected_hash):
        errors.append(f"{name}.sha256 must be a lowercase SHA-256 digest")
    if path is None:
        return
    if not path.is_file():
        errors.append(f"{name}.path does not exist: {ref.get('path')}")
        return
    if verify_hashes and isinstance(expected_hash, str) and SHA256_RE.fullmatch(expected_hash):
        actual = sha256_file(path)
        if actual != expected_hash:
            errors.append(
                f"{name}.sha256 mismatch: expected {expected_hash}, observed {actual}"
            )


def _duplicates(values: Iterable[Any]) -> set[Any]:
    seen: set[Any] = set()
    repeated: set[Any] = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return repeated


def _walk(value: Any, path: str = "$") -> Iterable[tuple[str, Any]]:
    yield path, value
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _walk(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{path}[{index}]")


def validate_contract(
    payload: dict[str, Any], repo_root: Path = REPO_ROOT, *, verify_hashes: bool = True
) -> list[str]:
    errors: list[str] = []

    _unknown_keys(payload, TOP_LEVEL_FIELDS, "contract", errors)
    missing_top = TOP_LEVEL_FIELDS - set(payload)
    if missing_top:
        errors.append(f"contract is missing required fields: {sorted(missing_top)}")

    if payload.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    if payload.get("contract_id") != "acl2027_inference_only_design_contract_20261120":
        errors.append("contract_id is not the frozen ACL 2027 contract id")
    if payload.get("status") != "draft_frozen_locally":
        errors.append("status must remain 'draft_frozen_locally' until a successor is registered")

    created = _validate_iso_timestamp(payload.get("created_at"), "created_at", errors)
    frozen = _validate_iso_timestamp(payload.get("frozen_at"), "frozen_at", errors)
    if created is not None and frozen is not None and created > frozen:
        errors.append("created_at must not be after frozen_at")

    protocol = _object(payload.get("protocol"), "protocol", errors)
    literature = _object(payload.get("literature"), "literature", errors)
    registry = _object(payload.get("registry"), "registry", errors)
    _unknown_keys(protocol, {"path", "sha256"}, "protocol", errors)
    _unknown_keys(literature, {"path", "sha256", "search_cutoff"}, "literature", errors)
    _unknown_keys(registry, {"path", "sha256", "role"}, "registry", errors)
    _validate_file_reference(
        protocol, "protocol", repo_root, errors, verify_hashes=verify_hashes
    )
    _validate_file_reference(
        literature, "literature", repo_root, errors, verify_hashes=verify_hashes
    )
    _validate_file_reference(
        registry, "registry", repo_root, errors, verify_hashes=verify_hashes
    )

    scientific = _object(payload.get("scientific_object"), "scientific_object", errors)
    _unknown_keys(
        scientific,
        {
            "primary_question",
            "candidate_set_identifiability",
            "typed_source_arbitration",
            "language_rewriting",
            "subadditive_composition",
            "error_complete_explanation",
            "developmental_claim_excluded",
        },
        "scientific_object",
        errors,
    )
    for key in (
        "primary_question",
        "candidate_set_identifiability",
        "typed_source_arbitration",
        "language_rewriting",
        "subadditive_composition",
        "error_complete_explanation",
    ):
        if not isinstance(scientific.get(key), str) or not scientific[key].strip():
            errors.append(f"scientific_object.{key} must be a non-empty operational definition")
    if scientific.get("developmental_claim_excluded") is not True:
        errors.append("scientific_object must exclude developmental claims")

    scope = _object(payload.get("scope"), "scope", errors)
    _unknown_keys(scope, SCOPE_FIELDS, "scope", errors)
    required_true = {"inference_only", "fixed_target_weights"}
    required_false = {
        "parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
        "gradient_updates_allowed",
        "optimizer_steps_allowed",
        "model_substitution_allowed_after_freeze",
    }
    for key in sorted(required_true):
        if scope.get(key) is not True:
            errors.append(f"scope.{key} must be true")
    for key in sorted(required_false):
        if scope.get(key) is not False:
            errors.append(f"scope.{key} must be false")

    claim = _object(payload.get("claim_policy"), "claim_policy", errors)
    _unknown_keys(claim, CLAIM_POLICY_FIELDS, "claim_policy", errors)
    if claim.get("registration_status") != "never_preregistered_internal_local_freeze":
        errors.append("claim_policy must say the local freeze has never been preregistered")
    for key in ("external_timestamp", "external_registry_url"):
        if claim.get(key) is not None:
            errors.append(f"claim_policy.{key} must be null in the local-only contract")
    if claim.get("current_max_claim_level") != "none_design_only":
        errors.append("current_max_claim_level must be none_design_only")
    for key in (
        "result_claims_allowed",
        "scoring_authorized",
        "activation_extraction_authorized",
        "intervention_authorized",
    ):
        if claim.get(key) is not False:
            errors.append(f"claim_policy.{key} must be false")
    forbidden = _string_set(claim.get("forbidden_claims"))
    for required in (
        "pretraining_origin",
        "confirmatory_result",
        "gate_pass",
        "geometry_or_probe_alone_proves_mechanism",
        "pooled_correct_error_fidelity",
    ):
        if required not in forbidden:
            errors.append(f"claim_policy.forbidden_claims must include {required}")

    models = _object(payload.get("models"), "models", errors)
    _unknown_keys(models, MODEL_FIELDS, "models", errors)
    panel_manifest = _object(models.get("panel_manifest"), "models.panel_manifest", errors)
    _unknown_keys(
        panel_manifest, {"path", "sha256"}, "models.panel_manifest", errors
    )
    _validate_file_reference(
        panel_manifest,
        "models.panel_manifest",
        repo_root,
        errors,
        verify_hashes=verify_hashes,
    )
    if models.get("precision") != "bfloat16" or models.get("quantization_allowed") is not False:
        errors.append("models must freeze bfloat16 and prohibit quantization")
    checkpoints = models.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        errors.append("models.checkpoints must be a non-empty list")
        checkpoints = []
    checkpoint_ids = [item.get("analysis_id") for item in checkpoints if isinstance(item, dict)]
    expected_checkpoint_ids = {
        "qwen25_7b_instruct",
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
        "phi35_mini_instruct",
    }
    if set(checkpoint_ids) != expected_checkpoint_ids or len(checkpoint_ids) != 4:
        errors.append("models.checkpoints must contain exactly the frozen four-model panel")
    if _duplicates(checkpoint_ids):
        errors.append("models.checkpoints contains duplicate analysis_id values")
    for index, checkpoint in enumerate(checkpoints):
        if not isinstance(checkpoint, dict):
            errors.append(f"models.checkpoints[{index}] must be an object")
            continue
        _unknown_keys(
            checkpoint,
            CHECKPOINT_FIELDS,
            f"models.checkpoints[{index}]",
            errors,
        )
        if checkpoint.get("fixed_weights") is not True:
            errors.append(f"checkpoint {checkpoint.get('analysis_id')} must have fixed_weights=true")
        if checkpoint.get("substitution_allowed") is not False:
            errors.append(f"checkpoint {checkpoint.get('analysis_id')} must prohibit substitution")
        for key in ("revision", "config_sha256", "tokenizer_sha256"):
            value = checkpoint.get(key)
            if not isinstance(value, str) or not value:
                errors.append(f"checkpoint {checkpoint.get('analysis_id')}.{key} is required")
        for key in ("config_sha256", "tokenizer_sha256"):
            value = checkpoint.get(key)
            if isinstance(value, str) and not SHA256_RE.fullmatch(value):
                errors.append(f"checkpoint {checkpoint.get('analysis_id')}.{key} is not SHA-256")

    panel_path = _safe_repo_path(
        panel_manifest.get("path"), "models.panel_manifest.path", repo_root, errors
    )
    if panel_path is not None and panel_path.is_file():
        try:
            with panel_path.open(encoding="utf-8") as handle:
                panel_payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"models.panel_manifest is not readable JSON: {exc}")
            panel_payload = {}
        panel_index = {
            item.get("analysis_id"): item
            for item in panel_payload.get("models", [])
            if isinstance(item, dict) and isinstance(item.get("analysis_id"), str)
        } if isinstance(panel_payload, dict) else {}
        for checkpoint in checkpoints:
            if not isinstance(checkpoint, dict):
                continue
            analysis_id = checkpoint.get("analysis_id")
            source = panel_index.get(analysis_id)
            if not isinstance(source, dict):
                errors.append(f"checkpoint {analysis_id} is absent from the model panel manifest")
                continue
            for key in ("model_id", "revision"):
                if checkpoint.get(key) != source.get(key):
                    errors.append(
                        f"checkpoint {analysis_id}.{key} does not match the frozen model panel"
                    )
            if source.get("substitution_allowed") is not False:
                errors.append(f"model panel must prohibit substitution for {analysis_id}")
            source_hashes = source.get("local_fingerprint", {}).get(
                "local_files_sha256", {}
            )
            if isinstance(source_hashes, dict):
                expected_config = source_hashes.get("config.json")
                expected_tokenizer = source_hashes.get("tokenizer.json") or source_hashes.get(
                    "tokenizer.model"
                )
                if checkpoint.get("config_sha256") != expected_config:
                    errors.append(
                        f"checkpoint {analysis_id}.config_sha256 does not match the model panel"
                    )
                if checkpoint.get("tokenizer_sha256") != expected_tokenizer:
                    errors.append(
                        f"checkpoint {analysis_id}.tokenizer_sha256 does not match the model panel"
                    )

    artifacts = payload.get("input_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("input_artifacts must be a non-empty list")
        artifacts = []
    artifact_ids = [item.get("id") for item in artifacts if isinstance(item, dict)]
    if _duplicates(artifact_ids):
        errors.append("input_artifacts contains duplicate ids")
    required_artifacts = {
        "fu_zheng_design_draft",
        "controlled_source_pilot",
        "fu_zheng_manifest_decision",
        "block6a_offline_manifest",
        "block6a_visible_manifest",
        "block6b_manifest",
        "fresh_controlled_corpus_decision",
        "fresh_controlled_corpus",
        "fresh_world_split_manifest",
        "gate_c_power_plan",
        "gate_f_elicitation_contract",
        "gate_e3_action_contract",
    }
    if set(artifact_ids) != required_artifacts:
        errors.append("input_artifacts must contain exactly the frozen design inputs")
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict):
            errors.append(f"input_artifacts[{index}] must be an object")
            continue
        _unknown_keys(
            artifact,
            INPUT_ARTIFACT_FIELDS,
            f"input_artifacts[{index}]",
            errors,
        )
        _validate_file_reference(
            artifact,
            f"input_artifacts[{artifact.get('id', index)}]",
            repo_root,
            errors,
            verify_hashes=verify_hashes,
        )
        if artifact.get("claim_eligible") is not False:
            errors.append(f"input artifact {artifact.get('id')} must remain claim-ineligible")

    splits = _object(payload.get("splits"), "splits", errors)
    _unknown_keys(splits, SPLIT_FIELDS, "splits", errors)
    split_statuses = {
        "design_incomplete",
        "complete_locally_frozen_scoring_unauthorized",
        "complete_externally_frozen",
    }
    if splits.get("status") not in split_statuses:
        errors.append("splits.status is unknown")
    if splits.get("scoring_authorized") is not False:
        errors.append("this contract must keep splits.scoring_authorized=false")
    if splits.get("partition_names") != ["discovery", "validation", "locked_test"]:
        errors.append("splits.partition_names must be discovery/validation/locked_test")
    if splits.get("required_disjoint_axes") != ["world", "template", "lexicon"]:
        errors.append("splits must require world/template/lexicon disjointness")
    partitions = _object(splits.get("partitions"), "splits.partitions", errors)
    if set(partitions) != {"discovery", "validation", "locked_test"}:
        errors.append("splits.partitions must contain exactly discovery, validation, locked_test")
    for axis in ("world_ids", "template_ids", "lexicon_ids"):
        memberships: dict[str, set[str]] = {}
        for partition_name in ("discovery", "validation", "locked_test"):
            partition = partitions.get(partition_name, {})
            if isinstance(partition, dict):
                _unknown_keys(
                    partition,
                    {"world_count", "world_ids", "template_ids", "lexicon_ids"},
                    f"splits.partitions.{partition_name}",
                    errors,
                )
            values = partition.get(axis, []) if isinstance(partition, dict) else None
            if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
                errors.append(f"splits.partitions.{partition_name}.{axis} must be a string list")
                values = []
            if _duplicates(values):
                errors.append(f"splits.partitions.{partition_name}.{axis} contains duplicates")
            memberships[partition_name] = set(values)
        for left, right in (
            ("discovery", "validation"),
            ("discovery", "locked_test"),
            ("validation", "locked_test"),
        ):
            overlap = memberships[left] & memberships[right]
            if overlap:
                errors.append(f"split overlap on {axis}: {left}/{right}: {sorted(overlap)}")
    if splits.get("status") == "design_incomplete":
        if splits.get("membership_manifest_path") is not None or splits.get("membership_manifest_sha256") is not None:
            errors.append("incomplete splits must not claim a frozen membership manifest")
    else:
        manifest_ref = {
            "path": splits.get("membership_manifest_path"),
            "sha256": splits.get("membership_manifest_sha256"),
        }
        _validate_file_reference(
            manifest_ref,
            "splits.membership_manifest",
            repo_root,
            errors,
            verify_hashes=verify_hashes,
        )
        for partition_name, partition in partitions.items():
            if not isinstance(partition, dict):
                continue
            world_count = partition.get("world_count")
            if not isinstance(world_count, int) or isinstance(world_count, bool) or world_count <= 0:
                errors.append(f"complete split {partition_name}.world_count must be a positive integer")
            if any(not partition.get(axis) for axis in ("template_ids", "lexicon_ids")):
                errors.append(
                    f"complete split {partition_name} must have non-empty template_ids and lexicon_ids"
                )

        manifest_path = _safe_repo_path(
            splits.get("membership_manifest_path"),
            "splits.membership_manifest_path",
            repo_root,
            errors,
        )
        if manifest_path is not None and manifest_path.is_file():
            observed: dict[str, dict[str, list[str]]] = {
                name: {"world_ids": [], "template_ids": [], "lexicon_ids": []}
                for name in ("discovery", "validation", "locked_test")
            }
            try:
                with manifest_path.open(encoding="utf-8") as handle:
                    for line_number, raw in enumerate(handle, start=1):
                        if not raw.strip():
                            continue
                        row = json.loads(raw)
                        if not isinstance(row, dict):
                            raise ValueError(f"line {line_number} is not an object")
                        split_name = row.get("split")
                        if split_name not in observed:
                            raise ValueError(
                                f"line {line_number} has unknown split {split_name!r}"
                            )
                        mapping = {
                            "world_ids": row.get("world_id"),
                            "template_ids": row.get("template_family"),
                            "lexicon_ids": row.get("lexicon_bank_id"),
                        }
                        for axis, value in mapping.items():
                            if not isinstance(value, str) or not value:
                                raise ValueError(
                                    f"line {line_number} has invalid {axis[:-1]}"
                                )
                            observed[split_name][axis].append(value)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"splits.membership_manifest is invalid: {exc}")
            else:
                for partition_name, axes in observed.items():
                    partition = partitions.get(partition_name, {})
                    world_ids = axes["world_ids"]
                    if _duplicates(world_ids):
                        errors.append(
                            f"splits.membership_manifest has duplicate world_ids in {partition_name}"
                        )
                    if isinstance(partition, dict):
                        if len(world_ids) != partition.get("world_count"):
                            errors.append(
                                f"splits.membership_manifest world count mismatch for {partition_name}"
                            )
                        for axis in ("template_ids", "lexicon_ids"):
                            if set(axes[axis]) != set(partition.get(axis, [])):
                                errors.append(
                                    f"splits.membership_manifest {axis} mismatch for {partition_name}"
                                )
                for axis in ("world_ids", "template_ids", "lexicon_ids"):
                    for left, right in (
                        ("discovery", "validation"),
                        ("discovery", "locked_test"),
                        ("validation", "locked_test"),
                    ):
                        overlap = set(observed[left][axis]) & set(observed[right][axis])
                        if overlap:
                            errors.append(
                                f"split manifest overlap on {axis}: {left}/{right}: {sorted(overlap)}"
                            )

    power = _object(payload.get("power_contract"), "power_contract", errors)
    _unknown_keys(power, POWER_FIELDS, "power_contract", errors)
    power_statuses = {
        "design_incomplete",
        "complete_locally_frozen_scoring_unauthorized",
        "complete_externally_frozen",
    }
    if power.get("status") not in power_statuses:
        errors.append("power_contract.status is unknown")
    power_nullable = {
        "simulation_path",
        "simulation_sha256",
        "simulation_seed",
        "target_world_count",
        "smallest_effect_of_interest",
        "gate_c_error_lift_margin",
        "gate_c_correct_noninferiority_margin",
        "gate_f_equivalence_margin",
        "multiple_testing_procedure",
    }
    if power.get("status") == "design_incomplete":
        if power.get("scoring_authorized") is not False:
            errors.append("incomplete power contract must be scoring_unauthorized")
        if claim.get("scoring_authorized") is not False:
            errors.append("null power thresholds require claim_policy.scoring_authorized=false")
    else:
        if any(power.get(key) is None for key in power_nullable):
            errors.append("complete power contract may not contain null thresholds or artifacts")
        _validate_file_reference(
            {
                "path": power.get("simulation_path"),
                "sha256": power.get("simulation_sha256"),
            },
            "power_contract.simulation",
            repo_root,
            errors,
            verify_hashes=verify_hashes,
        )
        if power.get("scoring_authorized") is not False:
            errors.append("local/complete power contract must remain scoring_unauthorized")

    estimands = _object(payload.get("estimands"), "estimands", errors)
    if set(estimands) != REQUIRED_ESTIMANDS:
        errors.append("estimands must contain exactly P/F/H/W/V/A_correct/A_error/rho_AB")
    expected_formulas = {
        "P": "I[s_i(b_i) > s_i(r_i)]",
        "H": "P_i * (1 - F_i)",
        "W": "argmax_{c in C_i} s_i(c)",
        "A_correct": "P(W_tilde_i^E = W_i | W_i = b_i)",
        "A_error": "P(W_tilde_i^E = W_i | H_i = 1)",
    }
    for estimand_id, formula in expected_formulas.items():
        record = estimands.get(estimand_id, {})
        if not isinstance(record, dict) or record.get("formula") != formula:
            errors.append(f"estimand {estimand_id} formula is not frozen correctly")
    if estimands.get("A_correct") == estimands.get("A_error"):
        errors.append("A_correct and A_error must remain distinct")

    candidate = _object(payload.get("candidate_set_contract"), "candidate_set_contract", errors)
    if candidate.get("pooling_offline_and_visible_prohibited") is not True:
        errors.append("offline and visible candidate-set estimands must not be pooled")
    offline = _object(candidate.get("offline_evaluator_audit"), "candidate_set_contract.offline_evaluator_audit", errors)
    visible = _object(candidate.get("visible_choice_arm"), "candidate_set_contract.visible_choice_arm", errors)
    if offline.get("candidate_list_visible") is not False or offline.get("causal_visible_choice_claim_allowed") is not False:
        errors.append("offline audit cannot expose candidates or license visible-choice causality")
    if visible.get("candidate_list_visible") is not True or visible.get("separate_randomized_arm") is not True:
        errors.append("visible choice must be a separate randomized candidate-visible arm")

    scoring = _object(payload.get("scoring_contract"), "scoring_contract", errors)
    _unknown_keys(scoring, SCORING_FIELDS, "scoring_contract", errors)
    if scoring.get("status") != "specified_but_scoring_unauthorized":
        errors.append("scoring_contract.status is unknown")
    if scoring.get("scoring_authorized") is not False:
        errors.append("scoring_contract must remain unauthorized")
    if scoring.get("tokenization") != "joint_prompt_candidate_sequence":
        errors.append("scoring must use joint prompt-candidate tokenization")
    if scoring.get("joint_boundary_required") is not True:
        errors.append("scoring joint token boundary must be required")
    if scoring.get("isolated_suffix_tokenization_forbidden") is not True:
        errors.append("isolated suffix tokenization must be forbidden")
    if scoring.get("query_activation_position") != "final_query_token_before_candidate_continuation":
        errors.append("scoring query position must be the final query token before continuation")
    if any(scoring.get(key) is None for key in ("baseline_replay_tolerance", "self_patch_identity_tolerance")):
        if scoring.get("tolerance_status") != "design_incomplete" or scoring.get("scoring_authorized") is not False:
            errors.append("null scoring tolerances require design_incomplete and scoring_unauthorized")

    blocks = _object(payload.get("factor_blocks"), "factor_blocks", errors)
    if set(blocks) != {"6A", "6B"}:
        errors.append("factor_blocks must contain exactly 6A and 6B")
    block_6a = _object(blocks.get("6A"), "factor_blocks.6A", errors)
    if block_6a.get("status") != "design_incomplete_scoring_unauthorized":
        errors.append("factor_blocks.6A.status is unknown")
    if set(block_6a.get("representation_levels", [])) != {
        "fluent_prose",
        "typed_source_table",
        "compact_symbolic_source_relation_notation",
    }:
        errors.append("6A representation levels do not match the protocol")
    if set(block_6a.get("task_description_levels", [])) != {
        "minimal_query_only",
        "source_complete_operational",
        "token_matched_irrelevant",
    }:
        errors.append("6A task-description levels do not match the protocol")
    if block_6a.get("context_support_levels") != [0, 1, 2, 4]:
        errors.append("6A context support levels must be [0, 1, 2, 4]")
    if block_6a.get("same_world_candidates_answer_required") is not True:
        errors.append("6A must preserve world, candidates, and answer")
    block_6b = _object(blocks.get("6B"), "factor_blocks.6B", errors)
    if block_6b.get("status") != "design_incomplete_scoring_unauthorized":
        errors.append("factor_blocks.6B.status is unknown")
    if block_6b.get("answer_query_last") is not True:
        errors.append("6B must keep the answer query last")
    if block_6b.get("is_training_curriculum") is not False:
        errors.append("6B must not be a training curriculum")
    if not block_6b.get("known_missing_cells"):
        errors.append("6B must fail closed by listing known missing cells")

    representation = _object(payload.get("representation_contract"), "representation_contract", errors)
    if representation.get("status") != "specified_but_activation_extraction_unauthorized":
        errors.append("representation_contract.status is unknown")
    if representation.get("real_data_class_required") != "real_fixed_checkpoint_forward_pass":
        errors.append("representation contract must require real fixed-checkpoint activations")
    if representation.get("mock_smoke_or_superseded_fallback_allowed") is not False:
        errors.append("representation contract must prohibit mock/smoke/superseded fallback")
    if representation.get("extraction_position") != "final_query_token_before_any_candidate_continuation":
        errors.append("representation extraction must use the final pre-continuation query token")
    if representation.get("geometry_alone_claim_eligible") is not False:
        errors.append("geometry alone must be claim-ineligible")

    selection = _object(payload.get("component_selection"), "component_selection", errors)
    if selection.get("status") != "dependency_blocked_by_gate_A":
        errors.append("component_selection.status is unknown")
    if selection.get("selection_split") != "discovery" or selection.get("tuning_split") != "validation":
        errors.append("component selection must use discovery and tuning must use validation")
    if selection.get("locked_test_labels_available_during_selection") is not False:
        errors.append("locked-test labels must be unavailable during component selection")
    if selection.get("selection_freeze_required_before_locked_test") is not True:
        errors.append("component selection must freeze before locked test")
    for key in ("matched_budgets", "matched_controls"):
        if not isinstance(selection.get(key), list) or not selection[key]:
            errors.append(f"component_selection.{key} must be non-empty")

    interventions = _object(payload.get("interventions"), "interventions", errors)
    if interventions.get("status") != "dependency_blocked_scoring_unauthorized":
        errors.append("interventions.status is unknown")
    if interventions.get("target_scope") != "pre_output_query_state_at_final_query_token":
        errors.append("interventions must target the final pre-output query state")
    if interventions.get("main_scope") != "query_only":
        errors.append("query_only must be the main intervention scope")
    if interventions.get("negative_control_scope") != "continuation_only":
        errors.append("continuation_only must be the negative-control scope")
    for key in (
        "self_patch_identity_required",
        "baseline_replay_required",
        "exact_W_required",
        "A_correct_and_A_error_separate",
        "same_layer_random_controls_required",
    ):
        if interventions.get(key) is not True:
            errors.append(f"interventions.{key} must be true")

    analysis = _object(payload.get("analysis_plan"), "analysis_plan", errors)
    if analysis.get("status") != "design_incomplete_scoring_unauthorized":
        errors.append("analysis_plan.status is unknown")
    if analysis.get("universal_model_pooling_allowed") is not False:
        errors.append("analysis may not pool checkpoints into a universal model law")
    if analysis.get("exact_W_may_be_collapsed_to_binary_for_primary_analysis") is not False:
        errors.append("exact W may not be collapsed for primary analysis")
    if analysis.get("A_correct_A_error_pooling_allowed") is not False:
        errors.append("A_correct and A_error pooling must be prohibited")
    if analysis.get("multiple_testing_procedure") is None:
        if analysis.get("multiple_testing_status") != "design_incomplete":
            errors.append("null multiple-testing procedure requires design_incomplete")
        if claim.get("scoring_authorized") is not False:
            errors.append("null multiple-testing procedure requires scoring_unauthorized")

    invariants = _object(payload.get("invariants"), "invariants", errors)
    if set(invariants) != REQUIRED_INVARIANTS:
        errors.append(f"invariants must contain exactly {sorted(REQUIRED_INVARIANTS)}")
    for invariant_id, statement in invariants.items():
        if not isinstance(statement, str) or not statement.strip():
            errors.append(f"invariant {invariant_id} must be a non-empty string")

    gates = _object(payload.get("gates"), "gates", errors)
    if set(gates) != REQUIRED_GATES:
        errors.append(f"gates must contain exactly {sorted(REQUIRED_GATES)}")
    for gate_id, gate_value in gates.items():
        gate = _object(gate_value, f"gates.{gate_id}", errors)
        allowed_gate_fields = set(GATE_BASE_FIELDS)
        if gate_id == "F":
            allowed_gate_fields.add("four_arms")
        _unknown_keys(gate, allowed_gate_fields, f"gates.{gate_id}", errors)
        status = gate.get("status")
        if status not in ALLOWED_GATE_STATUSES:
            errors.append(f"gates.{gate_id}.status is unknown or not fail-closed: {status!r}")
        thresholds = gate.get("thresholds")
        if not isinstance(thresholds, dict) or not thresholds:
            errors.append(f"gates.{gate_id}.thresholds must be a non-empty object")
            thresholds = {}
        _unknown_keys(
            thresholds,
            GATE_THRESHOLD_FIELDS.get(gate_id, set()),
            f"gates.{gate_id}.thresholds",
            errors,
        )
        null_thresholds = [key for key, value in thresholds.items() if value is None]
        if null_thresholds and not (
            isinstance(status, str)
            and ("design_incomplete" in status or "scoring_unauthorized" in status)
            and claim.get("scoring_authorized") is False
        ):
            errors.append(
                f"gates.{gate_id} has null thresholds without explicit design_incomplete/scoring_unauthorized status"
            )
        if gate.get("decision") is not None:
            errors.append(f"gates.{gate_id}.decision must be null in a design-only contract")
        if gate.get("empirical_results") != []:
            errors.append(f"gates.{gate_id}.empirical_results must be empty")
        dependencies = gate.get("depends_on")
        if not isinstance(dependencies, list) or any(dep not in REQUIRED_GATES for dep in dependencies):
            errors.append(f"gates.{gate_id}.depends_on contains unknown gates")
    expected_dependencies = {
        "G0": [],
        "A": ["G0"],
        "B": ["A"],
        "C": ["B"],
        "D": ["A", "B", "C"],
        "G6": ["G0", "D"],
        "E1": ["G0"],
        "E2": ["E1"],
        "E3": ["E1"],
        "E4": ["E1", "E2", "E3"],
        "F": ["G0", "E1"],
    }
    for gate_id, expected in expected_dependencies.items():
        if isinstance(gates.get(gate_id), dict) and gates[gate_id].get("depends_on") != expected:
            errors.append(f"gates.{gate_id}.depends_on must be {expected}")
    if gates.get("G0", {}).get("thresholds", {}).get("split_overlap_count") != 0:
        errors.append("G0 split_overlap_count must be zero")
    if gates.get("E1", {}).get("thresholds", {}).get("provenance_cohen_kappa_min") != 0.8:
        errors.append("E1 provenance Cohen kappa threshold must remain 0.8")
    if gates.get("E2", {}).get("thresholds", {}).get("mapping_coverage_min") != 0.9:
        errors.append("E2 mapping coverage threshold must remain 0.9")
    if gates.get("E2", {}).get("thresholds", {}).get("heldout_risk_difference_ci_low_min") != 0.05:
        errors.append("E2 held-out risk-difference CI floor must remain 0.05")
    if gates.get("C", {}).get("thresholds", {}).get("error_agreement_lift_lcb_min") != power.get(
        "gate_c_error_lift_margin"
    ):
        errors.append("Gate C exact-error lift threshold must match the frozen power contract")
    if gates.get("C", {}).get("thresholds", {}).get(
        "correct_agreement_noninferiority_margin"
    ) != power.get("gate_c_correct_noninferiority_margin"):
        errors.append("Gate C correct-agreement margin must match the frozen power contract")
    if gates.get("E3", {}).get("thresholds", {}).get("action_mapping_coverage_min") != 0.9:
        errors.append("E3 action mapping coverage threshold must remain 0.9")
    if gates.get("E3", {}).get("thresholds", {}).get("audit_incremental_utility_min") != 0.005:
        errors.append("E3 audit incremental utility threshold must remain 0.005")
    if gates.get("F", {}).get("thresholds", {}).get("equivalence_margin") != power.get(
        "gate_f_equivalence_margin"
    ):
        errors.append("Gate F equivalence margin must match the frozen power contract")
    expected_four_arms = [
        "generation_or_action_only",
        "belief_report_then_generation_or_action_same_context",
        "belief_report_and_action_separate_contexts",
        "neutral_format_order_matched_report_then_action",
    ]
    if gates.get("F", {}).get("four_arms") != expected_four_arms:
        errors.append("Gate F must contain the exact four elicitation arms")

    falsifiers = payload.get("falsifiers")
    if not isinstance(falsifiers, list) or len(falsifiers) < 10:
        errors.append("falsifiers must contain at least ten explicit failure conditions")
    elif any(not isinstance(item, str) or not item.strip() for item in falsifiers):
        errors.append("every falsifier must be a non-empty string")

    citations = payload.get("citations")
    if not isinstance(citations, list) or not citations:
        errors.append("citations must be a non-empty list")
        citations = []
    citation_ids = [item.get("id") for item in citations if isinstance(item, dict)]
    if set(citation_ids) != REQUIRED_CITATIONS or len(citation_ids) != len(REQUIRED_CITATIONS):
        errors.append("citations must contain exactly the frozen design sources")
    for index, citation in enumerate(citations):
        if not isinstance(citation, dict):
            errors.append(f"citations[{index}] must be an object")
            continue
        for key in ("id", "title", "record_type", "url", "role"):
            if not isinstance(citation.get(key), str) or not citation[key].strip():
                errors.append(f"citation {citation.get('id', index)}.{key} is required")
        if "arxiv.org" in str(citation.get("url")) and citation.get("record_type") == "peer_reviewed_conference":
            errors.append(f"citation {citation.get('id')} may not label an arXiv URL peer reviewed")
        if citation.get("id", "").startswith("goodfire_") and citation.get("record_type") != "gray_literature":
            errors.append(f"citation {citation.get('id')} must remain gray literature")

    outputs = payload.get("planned_outputs")
    if not isinstance(outputs, list) or not outputs:
        errors.append("planned_outputs must be a non-empty list")
        outputs = []
    for index, output in enumerate(outputs):
        if not isinstance(output, dict):
            errors.append(f"planned_outputs[{index}] must be an object")
            continue
        if output.get("status") not in {
            "missing",
            "blocked_by_genuine_human_observation",
            "locally_frozen_pending_external_timestamp",
        }:
            errors.append(f"planned output {output.get('id')} has an unauthorized result-like status")

    execution_fields = payload.get("execution_manifest_required_fields")
    if not isinstance(execution_fields, list) or any(not isinstance(item, str) for item in execution_fields):
        errors.append("execution_manifest_required_fields must be a string list")
    else:
        missing_execution = REQUIRED_EXECUTION_FIELDS - set(execution_fields)
        if missing_execution:
            errors.append(f"execution manifest is missing fields: {sorted(missing_execution)}")
        if _duplicates(execution_fields):
            errors.append("execution_manifest_required_fields contains duplicates")

    # Last-line defense against accidentally turning a design artifact into a
    # result artifact without changing its status and authorization policy.
    for path, value in _walk(payload):
        if path.endswith(".decision") and value is not None:
            errors.append(f"result claim found at {path}")
        if path.endswith(".empirical_results") and value != []:
            errors.append(f"empirical result payload found at {path}")
        if isinstance(value, str) and value.lower() in {
            "pass",
            "passed",
            "gate_passed",
            "confirmatory_success",
        }:
            errors.append(f"result-like status is prohibited in the local design contract: {path}={value!r}")

    return errors


def build_report(path: Path, errors: list[str]) -> dict[str, Any]:
    return {
        "validator": "validate_acl2027_inference_only_design_contract",
        "contract": str(path),
        "contract_sha256": sha256_file(path) if path.is_file() else None,
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--skip-hash-verification", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    contract = load_contract(args.contract)
    errors = validate_contract(
        contract,
        args.repo_root,
        verify_hashes=not args.skip_hash_verification,
    )
    report = build_report(args.contract, errors)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
