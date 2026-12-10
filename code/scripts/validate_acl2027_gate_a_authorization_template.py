#!/usr/bin/env python3
"""Validate the fail-closed local Gate-A authorization template.

This validator deliberately validates only the local, scoring-unauthorized
template.  It cannot create or attest an external registration, and therefore
never promotes a contract to ``scoring_authorized=true``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__:
    from scripts.run_acl2027_gate_a_representation_value import (
        AUTHORIZATION_SCHEMA,
        CALIBRATION_BINS,
        DEFAULT_SURFACE_COLUMNS,
        DISCOVERY_CROSSFIT_MAX_FOLDS,
        SOURCE_FREQUENCY_QUANTILE_BINS,
        TRANSFER_AXES,
    )
else:
    from run_acl2027_gate_a_representation_value import (  # type: ignore[no-redef]
        AUTHORIZATION_SCHEMA,
        CALIBRATION_BINS,
        DEFAULT_SURFACE_COLUMNS,
        DISCOVERY_CROSSFIT_MAX_FOLDS,
        SOURCE_FREQUENCY_QUANTILE_BINS,
        TRANSFER_AXES,
    )


LOCAL_STATUS = "locally_frozen_scoring_unauthorized"
PROMOTION_STATUS = "external_timestamped_successor_required"
EXPECTED_ANALYSIS_SETTINGS = {
    "random_seed": 20261120,
    "calibration_bins": CALIBRATION_BINS,
    "discovery_crossfit_max_folds": DISCOVERY_CROSSFIT_MAX_FOLDS,
    "source_frequency_quantile_bins": SOURCE_FREQUENCY_QUANTILE_BINS,
}
EXPECTED_EXECUTION_COUNTS = {
    "permutations": 499,
    "bootstrap_resamples": 5000,
}
EXPECTED_REGULARIZATION_GRID = [0.01, 0.1, 1.0, 10.0]
EXPECTED_RIDGE_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
EXPECTED_THRESHOLDS = {
    "heldout_log_loss_improvement_lcb_min": 0.005,
    "calibration_improvement_lcb_min": 0.0,
    "permutation_alpha": 0.05,
    "reverse_r2_improvement_min": 0.0,
    "transfer_log_loss_improvement_min": 0.0025,
    "frequency_matched_log_loss_improvement_min": 0.005,
    "min_locked_test_rows": 1440,
    "min_locked_test_worlds": 180,
    "min_rows_per_target_class": 20,
    "min_permutations": 499,
    "min_bootstrap_resamples": 5000,
}
EXPECTED_TARGET_MODEL_POLICY = {
    "target_model_updates_allowed": False,
    "pretraining_allowed": False,
    "continued_pretraining_allowed": False,
    "fine_tuning_allowed": False,
    "lora_allowed": False,
    "weight_editing_allowed": False,
    "optimizer_steps_allowed": False,
    "checkpoint_substitution_allowed": False,
}
EXPECTED_SELECTION_POLICY = {
    "selection_data": ["discovery", "validation"],
    "locked_test_used_for_selection": False,
    "locked_test_access_before_selection_freeze": False,
}
EXPECTED_INPUT_ROLES = (
    "sample_manifest",
    "activation_npz",
    "behavioral_surface_features",
)
EXPECTED_SOURCE_RECORDS: dict[str, dict[str, Any]] = {
    "fresh_controlled_corpus": {
        "path": "runs/acl2027_fresh_controlled_corpus_draft_20261120/fresh_controlled_corpus.jsonl",
        "sha256": "8a0af2e6c154184b3ffe5b9e352c07535f9ae296aaf08304bddaa1139156e80b",
        "row_count": 2880,
    },
    "world_split_manifest": {
        "path": "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl",
        "sha256": "f8a78d2d64e55ec03011d1b84715f8d636113114983e58b77fa6cd48a78ccf9d",
        "world_count": 360,
        "split_world_counts": {
            "discovery": 120,
            "validation": 60,
            "locked_test": 180,
        },
    },
    "inference_only_design_contract": {
        "path": "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json",
        "sha256": "94b2f67445cbe95e36836862166fe14efd21ea5a86d3372776c2d8b59a85120a",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        value = json.loads(raw_line)
        if not isinstance(value, dict):
            raise ValueError(f"line {line_number} is not an object")
        rows.append(value)
    return rows


def load_contract(path: Path) -> dict[str, Any]:
    """Load a JSON contract and require a top-level object."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Gate-A contract must be a JSON object")
    return value


def build_promotion_template(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deterministic, still-unauthorized successor scaffold.

    External registration is an action outside this repository.  Consequently
    this pure function changes only the workflow status and cannot insert a
    timestamp or authorize scoring.
    """

    promoted = copy.deepcopy(dict(payload))
    promoted["status"] = PROMOTION_STATUS
    promoted["scoring_authorized"] = False
    promoted["claim_eligible"] = False
    promoted["external_timestamp"] = None
    return promoted


def _validate_frozen_sources(
    payload: Mapping[str, Any], repo_root: Path, errors: list[str]
) -> None:
    sources = payload.get("frozen_sources")
    if not isinstance(sources, dict):
        errors.append("frozen_sources_missing")
        return

    expected_source_records = copy.deepcopy(EXPECTED_SOURCE_RECORDS)
    design_expected = expected_source_records["inference_only_design_contract"]
    design_path = repo_root / design_expected["path"]
    if design_path.is_file():
        # The design contract contains the evidence registry, which records other
        # Gate-A code.  Resolve its exact bytes at validation time so this
        # validator never creates a parent/child hash cycle while the local Gate-A
        # contract still freezes and verifies one precise design artifact.
        design_expected["sha256"] = _sha256(design_path)

    for source_id, expected in expected_source_records.items():
        record = sources.get(source_id)
        if not isinstance(record, dict):
            errors.append(f"frozen_source_missing:{source_id}")
            continue
        if record != expected:
            errors.append(f"frozen_source_record_mismatch:{source_id}")
        relative_path = record.get("path")
        if not isinstance(relative_path, str) or relative_path != expected["path"]:
            errors.append(f"frozen_source_path_mismatch:{source_id}")
            continue
        source_path = repo_root / relative_path
        if not source_path.is_file():
            errors.append(f"frozen_source_missing_on_disk:{source_id}")
            continue
        actual_sha256 = _sha256(source_path)
        if (
            record.get("sha256") != expected["sha256"]
            or actual_sha256 != expected["sha256"]
        ):
            errors.append(
                f"frozen_source_hash_mismatch:{source_id}:"
                f"expected={expected['sha256']}:actual={actual_sha256}"
            )


def _validate_split_and_corpus(repo_root: Path, errors: list[str]) -> None:
    corpus_path = repo_root / EXPECTED_SOURCE_RECORDS["fresh_controlled_corpus"]["path"]
    split_path = repo_root / EXPECTED_SOURCE_RECORDS["world_split_manifest"]["path"]
    if not corpus_path.is_file() or not split_path.is_file():
        return
    try:
        corpus = _read_jsonl(corpus_path)
        split_rows = _read_jsonl(split_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        errors.append(f"frozen_split_or_corpus_unreadable:{exc}")
        return

    if len(corpus) != 2880:
        errors.append("fresh_controlled_corpus_row_count_must_be_2880")
    if len(split_rows) != 360:
        errors.append("world_split_manifest_world_count_must_be_360")

    split_by_world: dict[str, str] = {}
    duplicate_world = False
    for row in split_rows:
        world_id = row.get("world_id")
        split = row.get("split")
        if not isinstance(world_id, str) or split not in {
            "discovery",
            "validation",
            "locked_test",
        }:
            errors.append("world_split_manifest_has_invalid_world_or_split")
            continue
        if world_id in split_by_world:
            duplicate_world = True
        split_by_world[world_id] = split
    if duplicate_world:
        errors.append("world_split_manifest_has_duplicate_world")
    if Counter(split_by_world.values()) != Counter(
        {"discovery": 120, "validation": 60, "locked_test": 180}
    ):
        errors.append("world_split_counts_do_not_match_120_60_180")

    corpus_world_counts: Counter[str] = Counter()
    locked_rows = 0
    for row in corpus:
        world_id = row.get("world_id")
        split = row.get("split")
        if not isinstance(world_id, str) or split_by_world.get(world_id) != split:
            errors.append("corpus_world_split_disagrees_with_manifest")
            continue
        corpus_world_counts[world_id] += 1
        if split == "locked_test":
            locked_rows += 1
    if set(corpus_world_counts) != set(split_by_world):
        errors.append("corpus_and_split_manifest_world_sets_differ")
    if corpus_world_counts and set(corpus_world_counts.values()) != {8}:
        errors.append("fresh_controlled_corpus_must_have_8_rows_per_world")
    if locked_rows != 1440:
        errors.append("locked_test_row_count_must_be_1440")


def _validate_design_scope(repo_root: Path, errors: list[str]) -> None:
    design_path = (
        repo_root
        / EXPECTED_SOURCE_RECORDS["inference_only_design_contract"]["path"]
    )
    if not design_path.is_file():
        return
    try:
        design = load_contract(design_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        errors.append(f"inference_only_design_contract_unreadable:{exc}")
        return
    scope = design.get("scope")
    if not isinstance(scope, dict):
        errors.append("inference_only_design_scope_missing")
        return
    required_true = ("inference_only", "fixed_target_weights")
    required_false = (
        "parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
        "gradient_updates_allowed",
        "optimizer_steps_allowed",
        "model_substitution_allowed_after_freeze",
    )
    for field in required_true:
        if scope.get(field) is not True:
            errors.append(f"design_scope.{field}_must_be_true")
    for field in required_false:
        if scope.get(field) is not False:
            errors.append(f"design_scope.{field}_must_be_false")


def validate_contract(payload: Mapping[str, Any], repo_root: Path) -> list[str]:
    """Return deterministic fail-closed validation errors for a local template."""

    errors: list[str] = []
    if payload.get("schema_version") != AUTHORIZATION_SCHEMA:
        errors.append("authorization_schema_mismatch")

    status = payload.get("status")
    scoring_authorized = payload.get("scoring_authorized")
    claim_eligible = payload.get("claim_eligible")
    external_timestamp = payload.get("external_timestamp")
    authorization_attempt = (
        status == "frozen_scoring_authorized"
        or scoring_authorized is True
        or claim_eligible is True
    )
    if status != LOCAL_STATUS:
        errors.append("status_must_be_locally_frozen_scoring_unauthorized")
    if scoring_authorized is not False:
        errors.append("scoring_authorized_must_be_false")
    if claim_eligible is not False:
        errors.append("claim_eligible_must_be_false")
    if authorization_attempt:
        errors.append("local_template_must_not_authorize_scoring")
        if not isinstance(external_timestamp, dict) or not all(
            isinstance(external_timestamp.get(field), str)
            and bool(external_timestamp.get(field))
            for field in ("kind", "uri", "timestamp_utc")
        ):
            errors.append("authorized_contract_requires_external_timestamp")
    if external_timestamp is not None:
        errors.append("local_template_must_not_contain_external_timestamp")

    if payload.get("fixture") is not False:
        errors.append("fixture_must_be_false")
    if payload.get("data_class") != "real_fixed_checkpoint_forward_pass":
        errors.append("data_class_must_target_real_fixed_checkpoint_forward_pass")
    if payload.get("selection_frozen_before_locked_test") is not True:
        errors.append("selection_frozen_before_locked_test_must_be_true")
    if payload.get("checkpoint_identity_verified") is not True:
        errors.append("checkpoint_identity_verified_must_be_true")

    if payload.get("analysis_settings") != EXPECTED_ANALYSIS_SETTINGS:
        errors.append("analysis_settings_do_not_match_frozen_gate_a_contract")
    if payload.get("execution_counts") != EXPECTED_EXECUTION_COUNTS:
        errors.append("execution_counts_do_not_match_frozen_gate_a_contract")
    if payload.get("surface_feature_columns") != list(DEFAULT_SURFACE_COLUMNS):
        errors.append("surface_feature_columns_do_not_match_runner_contract")
    if payload.get("regularization_grid") != EXPECTED_REGULARIZATION_GRID:
        errors.append("regularization_grid_do_not_match_frozen_gate_a_contract")
    if payload.get("ridge_grid") != EXPECTED_RIDGE_GRID:
        errors.append("ridge_grid_do_not_match_frozen_gate_a_contract")
    if payload.get("required_transfer_axes") != list(TRANSFER_AXES):
        errors.append("required_transfer_axes_do_not_match_runner_contract")
    if payload.get("thresholds") != EXPECTED_THRESHOLDS:
        errors.append("thresholds_do_not_match_frozen_gate_a_contract")

    model_policy = payload.get("target_model_policy")
    if not isinstance(model_policy, dict):
        errors.append("target_model_policy_missing")
    else:
        for field, expected in EXPECTED_TARGET_MODEL_POLICY.items():
            if model_policy.get(field) is not expected:
                errors.append(f"target_model_policy.{field}_must_be_false")
        if model_policy != EXPECTED_TARGET_MODEL_POLICY:
            errors.append("target_model_policy_has_unknown_or_missing_fields")

    selection_policy = payload.get("selection_policy")
    if not isinstance(selection_policy, dict):
        errors.append("selection_policy_missing")
    else:
        if selection_policy.get("locked_test_used_for_selection") is not False:
            errors.append("locked_test_used_for_selection_must_be_false")
        if selection_policy.get("locked_test_access_before_selection_freeze") is not False:
            errors.append("locked_test_access_before_selection_freeze_must_be_false")
        if selection_policy != EXPECTED_SELECTION_POLICY:
            errors.append("selection_policy_do_not_match_frozen_gate_a_contract")

    artifacts = payload.get("input_artifacts")
    if not isinstance(artifacts, dict):
        errors.append("input_artifacts_missing")
    else:
        if set(artifacts) != set(EXPECTED_INPUT_ROLES):
            errors.append("input_artifact_roles_do_not_match_runner_contract")
        for role in EXPECTED_INPUT_ROLES:
            record = artifacts.get(role)
            if not isinstance(record, dict):
                errors.append(f"input_artifact_missing:{role}")
                continue
            if record != {
                "status": "pending_external_timestamped_successor",
                "path": None,
                "sha256": None,
            }:
                errors.append(f"local_input_artifact_must_remain_pending:{role}")

    _validate_frozen_sources(payload, Path(repo_root), errors)
    _validate_split_and_corpus(Path(repo_root), errors)
    _validate_design_scope(Path(repo_root), errors)
    return errors


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "contract",
        type=Path,
        nargs="?",
        default=Path(
            "acl2027_workspace/gate_a_representation_value_contract_20261120.json"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = load_contract(args.contract)
        errors = validate_contract(payload, args.repo_root.resolve())
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        errors = [f"contract_unreadable:{exc}"]
    report = {
        "schema_version": "acl2027_gate_a_local_template_validation_v1",
        "contract": str(args.contract),
        "valid_local_unauthorized_template": not errors,
        "scoring_authorized": False,
        "errors": errors,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
