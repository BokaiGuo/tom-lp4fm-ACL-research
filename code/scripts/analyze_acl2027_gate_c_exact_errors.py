#!/usr/bin/env python3
"""Fail-closed Gate-C exact-error and correct-decision causal replay analysis.

This CPU analyzer never runs or trains a language model.  It consumes paired
world-level intervention records produced by a separately authorized fixed-
checkpoint run.  Diagnostic metrics are always reported, but a scientific
Gate-C pass additionally requires real evidence, immutable upstream Gate-A/B
decisions, an external timestamp, zero target-model updates, and successful
replay/identity controls.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = REPO_ROOT / "acl2027_workspace/gate_c_exact_error_contract_20261120.json"
DEFAULT_DESIGN = REPO_ROOT / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
REAL_EVIDENCE_CLASS = "real_fixed_checkpoint_causal_intervention"
RUN_SCHEMA = "acl2027_gate_c_run_manifest_v1"
SHA256_KEYS = {
    "prompt_sha256",
    "world_semantics_sha256",
    "component_set_sha256",
    "selection_freeze_sha256",
}
EXPECTED_OUTCOME_CLASSES = ["correct", "hidden_error"]
EXPECTED_MATCHED_CONTROLS = [
    "random_same_layer",
    "high_activation",
    "magnitude_matched",
]
EXPECTED_REQUIRED_ROW_FIELDS = [
    "model_id",
    "model_revision",
    "world_id",
    "split",
    "template_family",
    "lexicon_family",
    "rewrite_family",
    "heldout_rewrite_family",
    "outcome_class",
    "comparison_control",
    "target_winner",
    "target_winner_type",
    "matched_post_winner",
    "control_post_winner",
    "matched_exact_agreement",
    "control_exact_agreement",
    "prompt_sha256",
    "world_semantics_sha256",
    "component_set_sha256",
    "selection_freeze_sha256",
    "intervention_position",
]
EXPECTED_DEPENDENCY_FLAGS = {
    "gate_a_scientific_pass_required": True,
    "gate_b_scientific_pass_required": True,
    "component_selection_frozen_before_locked_test": True,
    "locked_test_may_select_or_tune_components": False,
    "external_timestamp_required": True,
    "scoring_authorized": False,
    "intervention_authorized": False,
}
CANONICAL_DESIGN_RELATIVE_PATH = (
    "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
)
FROZEN_LOCKED_SPLIT_REFERENCE = {
    "path": "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl",
    "sha256": "f8a78d2d64e55ec03011d1b84715f8d636113114983e58b77fa6cd48a78ccf9d",
}
FROZEN_POWER_PLAN_REFERENCE = {
    "path": "results/acl2027/gate_c_power_draft_20261120/power_plan.json",
    "sha256": "b5e23b7a397d91c7fa3c6b500c11e497c0843dc81e5d5e2bce2f720d30872f1f",
}
EXPECTED_ANALYSIS_SETTINGS = {
    "confidence_level_one_sided": 0.95,
    "world_cluster_bootstrap_seed": 20261120,
    "world_cluster_bootstrap_resamples": 20000,
    "error_agreement_lift_lcb_min": 0.05,
    "correct_agreement_noninferiority_margin": 0.05,
    "heldout_rewrite_families_min": 1,
    "all_three_control_families_must_pass": True,
    "baseline_replay_max_abs_logprob_tolerance": 0.00001,
    "self_patch_max_abs_logprob_tolerance": 0.00001,
    "strict_inequality_at_threshold": True,
}


class GateCInputError(ValueError):
    """Raised when a Gate-C scientific invariant is not evaluable."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GateCInputError(f"{path}: expected a JSON object")
    return payload


def load_rows(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".jsonl", ".ndjson"}:
        frame = pd.read_json(path, lines=True)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("rows")
        if not isinstance(payload, list):
            raise GateCInputError("JSON rows input must be a list or {'rows': [...]} object")
        frame = pd.DataFrame(payload)
    else:
        raise GateCInputError(f"unsupported rows format: {path.suffix}")
    if frame.empty:
        raise GateCInputError("Gate-C rows are empty")
    return frame


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _repo_file(relative: Any, name: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise GateCInputError(f"{name}.path must be a non-empty repository-relative path")
    raw = Path(relative)
    if raw.is_absolute() or ".." in raw.parts:
        raise GateCInputError(f"{name}.path must stay inside the repository")
    path = (REPO_ROOT / raw).resolve()
    try:
        path.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise GateCInputError(f"{name}.path resolves outside the repository") from exc
    if not path.is_file():
        raise GateCInputError(f"{name}.path does not exist: {relative}")
    return path


def validate_reference(record: Any, name: str) -> tuple[Path | None, list[str]]:
    reasons: list[str] = []
    if not isinstance(record, dict):
        return None, [f"{name}_record_missing"]
    try:
        path = _repo_file(record.get("path"), name)
    except GateCInputError as exc:
        return None, [str(exc)]
    expected = record.get("sha256")
    if not _is_sha256(expected):
        reasons.append(f"{name}_sha256_invalid")
    elif sha256(path) != expected:
        reasons.append(f"{name}_sha256_mismatch")
    return path, reasons


def current_design_reference() -> dict[str, str]:
    """Bind Gate C to the canonical design bytes without a hash dependency cycle.

    The evidence registry records this analyzer, while the design contract records
    the registry.  Hard-coding the design hash in this analyzer would therefore
    make the two artifacts recursively change one another.  The child Gate-C
    contract still freezes an exact design hash; this helper independently checks
    that the frozen record names the one canonical path and the bytes currently at
    that path.
    """

    path = _repo_file(CANONICAL_DESIGN_RELATIVE_PATH, "design_contract")
    return {
        "path": CANONICAL_DESIGN_RELATIVE_PATH,
        "sha256": sha256(path),
    }


def _valid_external_timestamp(record: Any) -> bool:
    if not isinstance(record, dict) or not all(
        isinstance(record.get(field), str) and bool(record.get(field))
        for field in ("kind", "uri", "timestamp_utc")
    ):
        return False
    parsed_uri = urlparse(record["uri"])
    if parsed_uri.scheme != "https" or not parsed_uri.netloc:
        return False
    if any(token in record["kind"].lower() for token in ("local", "fixture", "mock")):
        return False
    try:
        timestamp = datetime.fromisoformat(record["timestamp_utc"].replace("Z", "+00:00"))
    except ValueError:
        return False
    return timestamp.tzinfo is not None and timestamp.utcoffset() == timezone.utc.utcoffset(timestamp)


def validate_contract(contract: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if contract.get("schema_version") != "acl2027_gate_c_exact_error_contract_v1":
        reasons.append("contract_schema_mismatch")
    if contract.get("status") != "locally_frozen_design_draft_not_preregistered":
        reasons.append("checked_in_contract_status_mismatch")
    if contract.get("external_timestamp") is not None:
        reasons.append("checked_in_contract_may_not_claim_external_timestamp")
    if contract.get("claim_eligible") is not False:
        reasons.append("checked_in_contract_must_remain_claim_ineligible")
    scope = contract.get("scope")
    if not isinstance(scope, dict):
        reasons.append("contract_scope_missing")
        scope = {}
    required_false = (
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
        "target_model_parameter_updates_allowed",
        "target_model_optimizer_steps_allowed",
        "analyzer_runs_model",
        "analyzer_fits_components",
        "pretraining_origin_claim_allowed",
    )
    for field in required_false:
        if scope.get(field) is not False:
            reasons.append(f"contract_scope_{field}_must_be_false")
    if scope.get("inference_only") is not True or scope.get("fixed_target_checkpoint") is not True:
        reasons.append("contract_must_be_fixed_checkpoint_inference_only")

    dependencies = contract.get("dependencies")
    if not isinstance(dependencies, dict):
        reasons.append("contract_dependencies_missing")
        dependencies = {}
    for field, expected in EXPECTED_DEPENDENCY_FLAGS.items():
        if dependencies.get(field) is not expected:
            reasons.append(f"contract_dependencies_{field}_drift")
    try:
        expected_design_reference = current_design_reference()
    except GateCInputError as exc:
        reasons.append(str(exc))
        expected_design_reference = None
    if (
        expected_design_reference is not None
        and dependencies.get("design_contract") != expected_design_reference
    ):
        reasons.append("contract_dependencies_design_contract_drift")
    _, design_reference_reasons = validate_reference(
        dependencies.get("design_contract"), "design_contract"
    )
    reasons.extend(design_reference_reasons)

    if dependencies.get("locked_split_manifest") != FROZEN_LOCKED_SPLIT_REFERENCE:
        reasons.append("contract_dependencies_locked_split_manifest_drift")
    _, split_reference_reasons = validate_reference(
        dependencies.get("locked_split_manifest"), "locked_split_manifest"
    )
    reasons.extend(split_reference_reasons)

    input_contract = contract.get("input_contract")
    if not isinstance(input_contract, dict):
        reasons.append("contract_input_contract_missing")
        input_contract = {}
    expected_input_values: dict[str, Any] = {
        "split": "locked_test",
        "independent_unit": "world_id",
        "minimum_worlds_per_outcome_class": 180,
        "minimum_worlds_per_heldout_rewrite_family": 30,
        "outcome_classes": EXPECTED_OUTCOME_CLASSES,
        "matched_controls": EXPECTED_MATCHED_CONTROLS,
        "required_row_fields": EXPECTED_REQUIRED_ROW_FIELDS,
        "intervention_position": "final_query_token_before_candidate_continuation",
        "exact_winner_required": True,
        "ties_are_never_success": True,
        "correct_and_hidden_error_must_remain_separate": True,
        "models_may_not_be_pooled": True,
        "checkpoints_may_not_be_pooled": True,
    }
    for field, expected in expected_input_values.items():
        if input_contract.get(field) != expected:
            reasons.append(f"contract_input_{field}_drift")

    analysis = contract.get("analysis")
    if not isinstance(analysis, dict):
        reasons.append("contract_analysis_missing")
        analysis = {}
    for field, expected in EXPECTED_ANALYSIS_SETTINGS.items():
        if analysis.get(field) != expected:
            reasons.append(f"contract_analysis_{field}_drift")
    if analysis.get("power_plan") != FROZEN_POWER_PLAN_REFERENCE:
        reasons.append("contract_analysis_power_plan_drift")
    power_path, power_reasons = validate_reference(analysis.get("power_plan"), "power_plan")
    reasons.extend(power_reasons)
    if power_path is not None and not power_reasons:
        power = load_json(power_path)
        assumptions = power.get("planning_assumptions", {})
        sizes = power.get("selected_split_sizes", {})
        if assumptions.get("exact_transfer_minimally_important_effect") != 0.05:
            reasons.append("power_plan_exact_transfer_margin_mismatch")
        if assumptions.get("correct_noninferiority_margin") != 0.05:
            reasons.append("power_plan_correct_noninferiority_margin_mismatch")
        if sizes.get("locked_test_worlds") != 180:
            reasons.append("power_plan_locked_test_size_mismatch")
    required_manifest_fields = contract.get("run_manifest_required_fields")
    if not isinstance(required_manifest_fields, list):
        reasons.append("run_manifest_required_fields_missing")
    elif "gate_c_contract_sha256" not in required_manifest_fields:
        reasons.append("run_manifest_must_require_gate_c_contract_sha256")
    return reasons


def validate_rows(
    frame: pd.DataFrame, contract: Mapping[str, Any], manifest: Mapping[str, Any]
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    reasons: list[str] = []
    input_contract = contract["input_contract"]
    required = set(input_contract["required_row_fields"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise GateCInputError(f"rows missing required fields: {missing}")
    frame = frame.copy()
    text_fields = required - {"heldout_rewrite_family", "matched_exact_agreement", "control_exact_agreement"}
    for field in text_fields:
        if frame[field].isna().any():
            reasons.append(f"rows_missing_values:{field}")
        frame[field] = frame[field].astype(str)
    for field in ("heldout_rewrite_family", "matched_exact_agreement", "control_exact_agreement"):
        if not frame[field].map(lambda value: isinstance(value, (bool, np.bool_))).all():
            reasons.append(f"rows_{field}_must_be_boolean")
        frame[field] = frame[field].astype(bool)

    if set(frame["split"]) != {input_contract["split"]}:
        reasons.append("rows_must_be_locked_test_only")
    if set(frame["outcome_class"]) != set(input_contract["outcome_classes"]):
        reasons.append("rows_must_contain_exact_correct_and_hidden_error_classes")
    if set(frame["comparison_control"]) != set(input_contract["matched_controls"]):
        reasons.append("rows_must_contain_exact_three_control_families")
    if set(frame["intervention_position"]) != {input_contract["intervention_position"]}:
        reasons.append("rows_intervention_position_mismatch")
    for field in SHA256_KEYS:
        if not frame[field].map(_is_sha256).all():
            reasons.append(f"rows_invalid_sha256:{field}")

    model_ids = set(frame["model_id"])
    revisions = set(frame["model_revision"])
    if len(model_ids) != 1 or len(revisions) != 1:
        reasons.append("rows_may_not_pool_models_or_revisions")
    if model_ids != {str(manifest.get("model_id"))}:
        reasons.append("rows_model_id_mismatch")
    if revisions != {str(manifest.get("model_revision"))}:
        reasons.append("rows_model_revision_mismatch")

    recomputed_matched = (
        (frame["matched_post_winner"] == frame["target_winner"])
        & (frame["target_winner"] != "TIE")
    )
    recomputed_control = (
        (frame["control_post_winner"] == frame["target_winner"])
        & (frame["target_winner"] != "TIE")
    )
    if not np.array_equal(recomputed_matched.to_numpy(), frame["matched_exact_agreement"].to_numpy()):
        reasons.append("matched_exact_agreement_does_not_match_winners")
    if not np.array_equal(recomputed_control.to_numpy(), frame["control_exact_agreement"].to_numpy()):
        reasons.append("control_exact_agreement_does_not_match_winners")
    correct = frame["outcome_class"] == "correct"
    hidden = frame["outcome_class"] == "hidden_error"
    if not (frame.loc[correct, "target_winner_type"] == "queried_belief").all():
        reasons.append("correct_rows_must_target_queried_belief")
    if frame.loc[hidden, "target_winner_type"].isin({"queried_belief", "TIE"}).any():
        reasons.append("hidden_error_rows_must_target_an_exact_nonbelief_winner")

    unique_fields = [
        "model_id",
        "model_revision",
        "world_id",
        "rewrite_family",
        "outcome_class",
        "comparison_control",
    ]
    if frame.duplicated(unique_fields).any():
        reasons.append("rows_have_duplicate_world_rewrite_outcome_control_keys")

    paired_keys = [
        "model_id",
        "model_revision",
        "world_id",
        "rewrite_family",
        "outcome_class",
    ]
    paired = frame.groupby(paired_keys, sort=False, dropna=False)
    control_sets = paired["comparison_control"].agg(lambda values: frozenset(values))
    expected_control_set = frozenset(input_contract["matched_controls"])
    if not control_sets.map(lambda values: values == expected_control_set).all():
        reasons.append("paired_rows_must_contain_each_exact_control_once")
    paired_invariants = (
        "template_family",
        "lexicon_family",
        "heldout_rewrite_family",
        "target_winner",
        "target_winner_type",
        "matched_post_winner",
        "prompt_sha256",
        "world_semantics_sha256",
        "component_set_sha256",
        "selection_freeze_sha256",
        "intervention_position",
    )
    for field in paired_invariants:
        if (paired[field].nunique(dropna=False) != 1).any():
            reasons.append(f"paired_controls_disagree:{field}")

    heldout_marker_counts = frame.groupby("rewrite_family", sort=False)[
        "heldout_rewrite_family"
    ].nunique(dropna=False)
    if (heldout_marker_counts != 1).any():
        reasons.append(
            "heldout_rewrite_family_marker_must_be_constant_within_rewrite_family"
        )
    observed_heldout_families = set(
        frame.loc[frame["heldout_rewrite_family"], "rewrite_family"]
    )
    component_record = manifest.get("component_selection")
    declared_heldout = (
        component_record.get("heldout_rewrite_families")
        if isinstance(component_record, dict)
        else None
    )
    if (
        not isinstance(declared_heldout, list)
        or any(not isinstance(value, str) or not value for value in declared_heldout)
        or set(declared_heldout) != observed_heldout_families
    ):
        reasons.append("heldout_rewrite_families_do_not_match_frozen_selection")

    world_sets: dict[str, set[str]] = {}
    minimum_worlds = int(input_contract["minimum_worlds_per_outcome_class"])
    for outcome in input_contract["outcome_classes"]:
        outcome_rows = frame[frame["outcome_class"] == outcome]
        worlds = set(outcome_rows["world_id"])
        world_sets[outcome] = worlds
        if len(worlds) < minimum_worlds:
            reasons.append(f"insufficient_worlds:{outcome}:{len(worlds)}<{minimum_worlds}")
        control_worlds = {
            control: set(outcome_rows.loc[outcome_rows["comparison_control"] == control, "world_id"])
            for control in input_contract["matched_controls"]
        }
        if any(values != worlds for values in control_worlds.values()):
            reasons.append(f"unpaired_control_world_coverage:{outcome}")

    selection_hashes = set(frame["selection_freeze_sha256"])
    component_hashes = set(frame["component_set_sha256"])
    if len(selection_hashes) != 1:
        reasons.append("rows_must_use_one_frozen_selection_hash")
    if len(component_hashes) != 1:
        reasons.append("rows_must_use_one_component_set_hash")
    component = manifest.get("component_selection", {})
    if isinstance(component, dict):
        if component.get("selection_freeze_sha256") not in selection_hashes:
            reasons.append("component_selection_freeze_hash_mismatch")
        if component.get("component_set_sha256") not in component_hashes:
            reasons.append("component_set_hash_mismatch")

    audit = {
        "rows": int(len(frame)),
        "model_ids": sorted(model_ids),
        "model_revisions": sorted(revisions),
        "worlds_by_outcome": {key: len(value) for key, value in world_sets.items()},
        "rewrite_families": sorted(set(frame["rewrite_family"])),
        "heldout_rewrite_families": sorted(
            set(frame.loc[frame["heldout_rewrite_family"], "rewrite_family"])
        ),
        "control_families": sorted(set(frame["comparison_control"])),
    }
    return frame, reasons, audit


def validate_run_manifest(
    manifest: Mapping[str, Any],
    contract: Mapping[str, Any],
    rows_path: Path,
    *,
    contract_path: Path | None = None,
    expected_identity_rows: int | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    required = set(contract["run_manifest_required_fields"])
    missing = sorted(required - set(manifest))
    if missing:
        reasons.append(f"run_manifest_missing_fields:{','.join(missing)}")
    if manifest.get("schema_version") != RUN_SCHEMA:
        reasons.append("run_manifest_schema_mismatch")
    if manifest.get("status") != "externally_timestamped_and_authorized":
        reasons.append("run_manifest_not_externally_timestamped_and_authorized")
    if manifest.get("evidence_class") != REAL_EVIDENCE_CLASS:
        reasons.append("run_manifest_evidence_class_not_real")
    if manifest.get("claim_eligible") is not True:
        reasons.append("run_manifest_claim_eligible_not_true")
    if manifest.get("fixture") is not False:
        reasons.append("fixture_cannot_pass_gate_c")
    if manifest.get("mock_fallback_used") is not False:
        reasons.append("mock_fallback_prohibited")
    if manifest.get("scoring_authorized") is not True:
        reasons.append("scoring_not_authorized")
    if manifest.get("intervention_authorized") is not True:
        reasons.append("intervention_not_authorized")
    external = manifest.get("external_timestamp")
    if not _valid_external_timestamp(external):
        reasons.append("external_timestamp_missing_or_incomplete")

    resolved_contract_path = Path(contract_path or DEFAULT_CONTRACT).resolve()
    if (
        not resolved_contract_path.is_file()
        or manifest.get("gate_c_contract_sha256") != sha256(resolved_contract_path)
    ):
        reasons.append("gate_c_contract_sha256_mismatch")
    if resolved_contract_path.is_file():
        try:
            on_disk_contract = load_json(resolved_contract_path)
        except (OSError, json.JSONDecodeError, GateCInputError) as exc:
            reasons.append(f"contract_path_unreadable:{exc}")
        else:
            if dict(contract) != on_disk_contract:
                reasons.append("contract_payload_does_not_match_contract_path")

    dependencies = contract.get("dependencies", {})
    frozen_design = (
        dependencies.get("design_contract") if isinstance(dependencies, dict) else None
    )
    frozen_design_hash = (
        frozen_design.get("sha256") if isinstance(frozen_design, dict) else None
    )
    if manifest.get("design_contract_sha256") != frozen_design_hash:
        reasons.append("design_contract_sha256_mismatch")
    references: dict[str, Any] = {}
    for name in ("gate_a_decision", "gate_b_decision", "split_manifest", "rows_artifact"):
        path, ref_reasons = validate_reference(manifest.get(name), name)
        reasons.extend(ref_reasons)
        references[name] = str(path) if path is not None else None
    rows_record = manifest.get("rows_artifact")
    if isinstance(rows_record, dict):
        try:
            referenced_rows = _repo_file(rows_record.get("path"), "rows_artifact")
            if referenced_rows != rows_path.resolve():
                reasons.append("rows_artifact_path_does_not_match_cli_input")
        except GateCInputError:
            pass

    frozen_split = (
        dependencies.get("locked_split_manifest")
        if isinstance(dependencies, dict)
        else None
    )
    split_record = manifest.get("split_manifest")
    if not isinstance(frozen_split, dict) or not isinstance(split_record, dict) or any(
        split_record.get(field) != frozen_split.get(field) for field in ("path", "sha256")
    ):
        reasons.append("split_manifest_does_not_match_frozen_contract")

    for gate_name, pass_fields in (
        ("gate_a_decision", ("scientific_gate_pass",)),
        ("gate_b_decision", ("scientific_gate_b_pass", "scientific_gate_pass")),
    ):
        record = manifest.get(gate_name)
        if not isinstance(record, dict) or record.get("scientific_pass") is not True:
            reasons.append(f"{gate_name}_not_attested_pass")
            continue
        path_string = references.get(gate_name)
        if path_string is None:
            continue
        try:
            payload = load_json(Path(path_string))
        except (OSError, json.JSONDecodeError, GateCInputError) as exc:
            reasons.append(f"{gate_name}_unreadable:{exc}")
            continue
        observed = any(payload.get(field) is True for field in pass_fields)
        verdict = payload.get("verdict")
        if isinstance(verdict, dict):
            observed = observed or any(verdict.get(field) is True for field in pass_fields)
        if not observed:
            reasons.append(f"{gate_name}_artifact_does_not_record_scientific_pass")

    component = manifest.get("component_selection")
    if not isinstance(component, dict):
        reasons.append("component_selection_record_missing")
    else:
        component_path, component_reasons = validate_reference(
            component, "component_selection"
        )
        reasons.extend(component_reasons)
        if component.get("frozen_before_locked_test") is not True:
            reasons.append("component_selection_not_frozen_before_locked_test")
        if component.get("locked_test_used_for_selection_or_tuning") is not False:
            reasons.append("locked_test_leakage_into_component_selection")
        for field in ("selection_freeze_sha256", "component_set_sha256"):
            if not _is_sha256(component.get(field)):
                reasons.append(f"component_selection_{field}_invalid")

        declared_heldout = component.get("heldout_rewrite_families")
        if (
            not isinstance(declared_heldout, list)
            or not declared_heldout
            or any(not isinstance(value, str) or not value for value in declared_heldout)
            or len(set(declared_heldout)) != len(declared_heldout)
        ):
            reasons.append("component_selection_heldout_rewrite_families_invalid")

        if component_path is not None and not component_reasons:
            try:
                component_artifact = load_json(component_path)
            except (OSError, json.JSONDecodeError, GateCInputError) as exc:
                reasons.append(f"component_selection_artifact_unreadable:{exc}")
            else:
                for field in (
                    "selection_freeze_sha256",
                    "component_set_sha256",
                    "frozen_before_locked_test",
                    "locked_test_used_for_selection_or_tuning",
                    "heldout_rewrite_families",
                    "model_id",
                    "model_revision",
                ):
                    if component_artifact.get(field) != component.get(field, manifest.get(field)):
                        reasons.append(
                            f"component_selection_artifact_{field}_mismatch"
                        )

    design_path: Path | None = None
    if isinstance(frozen_design, dict):
        design_path, design_reasons = validate_reference(
            frozen_design, "design_contract"
        )
        reasons.extend(design_reasons)
    if design_path is not None:
        try:
            design = load_json(design_path)
        except (OSError, json.JSONDecodeError, GateCInputError) as exc:
            reasons.append(f"design_contract_unreadable:{exc}")
        else:
            checkpoints = design.get("models", {}).get("checkpoints", [])
            checkpoint_pairs = {
                (item.get("model_id"), item.get("revision"))
                for item in checkpoints
                if isinstance(item, dict)
            }
            if (manifest.get("model_id"), manifest.get("model_revision")) not in checkpoint_pairs:
                reasons.append("model_checkpoint_not_in_frozen_design_contract")

    if manifest.get("precision") != "bfloat16":
        reasons.append("precision_must_be_bfloat16")
    if not _is_sha256(manifest.get("tokenizer_sha256")):
        reasons.append("tokenizer_sha256_invalid")
    if manifest.get("no_grad_or_inference_mode") is not True:
        reasons.append("no_grad_or_inference_mode_not_attested")
    if manifest.get("pre_run_weight_fingerprint") != manifest.get("post_run_weight_fingerprint"):
        reasons.append("target_model_weight_fingerprint_changed")
    if not _is_sha256(manifest.get("pre_run_weight_fingerprint")):
        reasons.append("target_model_weight_fingerprint_invalid")
    if not _is_sha256(manifest.get("post_run_weight_fingerprint")):
        reasons.append("target_model_post_run_weight_fingerprint_invalid")
    update_count = manifest.get("parameter_update_count")
    if type(update_count) is not int or update_count != 0:
        reasons.append("target_model_parameter_updates_detected")

    analysis = contract["analysis"]
    control_audit: dict[str, Any] = {}
    for name, tolerance_key in (
        ("baseline_replay", "baseline_replay_max_abs_logprob_tolerance"),
        ("self_patch_identity", "self_patch_max_abs_logprob_tolerance"),
    ):
        record = manifest.get(name)
        if not isinstance(record, dict):
            reasons.append(f"{name}_missing")
            control_audit[name] = {
                "rows": None,
                "winner_matches": None,
                "max_abs_logprob_difference": None,
                "tolerance": analysis[tolerance_key],
                "expected_rows": expected_identity_rows,
                "pass": False,
            }
            continue
        rows = record.get("rows")
        matches = record.get("winner_matches")
        difference = record.get("max_abs_logprob_difference")
        try:
            numerical_pass = (
                int(rows) > 0
                and (
                    expected_identity_rows is None
                    or int(rows) == int(expected_identity_rows)
                )
                and int(matches) == int(rows)
                and math.isfinite(float(difference))
                and float(difference) <= float(analysis[tolerance_key])
            )
        except (TypeError, ValueError):
            numerical_pass = False
        control_audit[name] = {
            "rows": rows,
            "winner_matches": matches,
            "max_abs_logprob_difference": difference,
            "tolerance": analysis[tolerance_key],
            "expected_rows": expected_identity_rows,
            "pass": numerical_pass,
        }
        if not numerical_pass:
            reasons.append(f"{name}_failed")
    return not reasons, reasons, {"references": references, "controls": control_audit}


def _bootstrap_summary(
    world_differences: pd.Series, *, resamples: int, seed: int, confidence: float
) -> dict[str, Any]:
    values = world_differences.to_numpy(dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise GateCInputError("world differences are empty or non-finite")
    rng = np.random.default_rng(seed)
    chunk = 2000
    means: list[np.ndarray] = []
    remaining = resamples
    while remaining:
        current = min(chunk, remaining)
        indices = rng.integers(0, len(values), size=(current, len(values)))
        means.append(values[indices].mean(axis=1))
        remaining -= current
    boot = np.concatenate(means)
    alpha = 1.0 - confidence
    return {
        "n_worlds": int(len(values)),
        "mean": float(values.mean()),
        "one_sided_ci_low": float(np.quantile(boot, alpha)),
        "confidence": confidence,
        "resamples": int(resamples),
        "seed": int(seed),
    }


def _stable_seed(base: int, *parts: str) -> int:
    suffix = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int((base + int.from_bytes(suffix[:4], "big")) % (2**32))


def summarize_subset(
    frame: pd.DataFrame,
    contract: Mapping[str, Any],
    *,
    require_minimum_worlds: int,
    label: str,
) -> dict[str, Any]:
    analysis = contract["analysis"]
    input_contract = contract["input_contract"]
    results: dict[str, Any] = {}
    for outcome in input_contract["outcome_classes"]:
        results[outcome] = {}
        for control in input_contract["matched_controls"]:
            cell = frame[
                (frame["outcome_class"] == outcome)
                & (frame["comparison_control"] == control)
            ].copy()
            cell["difference"] = (
                cell["matched_exact_agreement"].astype(float)
                - cell["control_exact_agreement"].astype(float)
            )
            world_values = cell.groupby("world_id", sort=True)["difference"].mean()
            if len(world_values) < require_minimum_worlds:
                results[outcome][control] = {
                    "evaluable": False,
                    "n_worlds": int(len(world_values)),
                    "required_worlds": int(require_minimum_worlds),
                    "pass": False,
                }
                continue
            summary = _bootstrap_summary(
                world_values,
                resamples=int(analysis["world_cluster_bootstrap_resamples"]),
                seed=_stable_seed(
                    int(analysis["world_cluster_bootstrap_seed"]), label, outcome, control
                ),
                confidence=float(analysis["confidence_level_one_sided"]),
            )
            if outcome == "hidden_error":
                threshold = float(analysis["error_agreement_lift_lcb_min"])
                passed = summary["one_sided_ci_low"] > threshold
                rule = "one_sided_ci_low_strictly_above_error_lift_min"
            else:
                threshold = -float(analysis["correct_agreement_noninferiority_margin"])
                passed = summary["one_sided_ci_low"] > threshold
                rule = "one_sided_ci_low_strictly_above_negative_noninferiority_margin"
            results[outcome][control] = {
                "evaluable": True,
                **summary,
                "threshold": threshold,
                "rule": rule,
                "pass": bool(passed),
            }
    all_cells = [
        results[outcome][control]
        for outcome in input_contract["outcome_classes"]
        for control in input_contract["matched_controls"]
    ]
    return {
        "label": label,
        "outcomes": results,
        "all_required_cells_pass": bool(all(cell.get("pass") is True for cell in all_cells)),
    }


def analyze(
    frame: pd.DataFrame,
    contract: Mapping[str, Any],
    manifest: Mapping[str, Any],
    rows_path: Path,
    *,
    contract_path: Path | None = None,
) -> dict[str, Any]:
    contract_reasons = validate_contract(contract)
    aligned, row_reasons, row_audit = validate_rows(frame, contract, manifest)
    try:
        on_disk_rows = load_rows(rows_path)
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True),
            on_disk_rows.reset_index(drop=True),
            check_dtype=False,
            check_like=True,
        )
    except (OSError, json.JSONDecodeError, GateCInputError, AssertionError):
        row_reasons.append("rows_payload_does_not_match_rows_artifact")
    identity_keys = [
        "model_id",
        "model_revision",
        "world_id",
        "rewrite_family",
        "outcome_class",
    ]
    expected_identity_rows = int(len(aligned[identity_keys].drop_duplicates()))
    authorized, authorization_reasons, authorization_audit = validate_run_manifest(
        manifest,
        contract,
        rows_path,
        contract_path=contract_path,
        expected_identity_rows=expected_identity_rows,
    )

    overall = summarize_subset(
        aligned,
        contract,
        require_minimum_worlds=int(contract["input_contract"]["minimum_worlds_per_outcome_class"]),
        label="overall",
    )
    heldout_results: dict[str, Any] = {}
    heldout = aligned[aligned["heldout_rewrite_family"]]
    for rewrite_family, subset in heldout.groupby("rewrite_family", sort=True):
        heldout_results[str(rewrite_family)] = summarize_subset(
            subset,
            contract,
            require_minimum_worlds=int(
                contract["input_contract"]["minimum_worlds_per_heldout_rewrite_family"]
            ),
            label=f"heldout:{rewrite_family}",
        )
    passing_rewrites = sorted(
        name
        for name, result in heldout_results.items()
        if result["all_required_cells_pass"] is True
    )
    identity_controls = authorization_audit.get("controls", {})
    required_identity_controls = {"baseline_replay", "self_patch_identity"}
    identity_controls_pass = bool(
        isinstance(identity_controls, dict)
        and set(identity_controls) == required_identity_controls
        and all(
            identity_controls[name].get("pass") is True
            for name in sorted(required_identity_controls)
        )
    )
    diagnostic_success = bool(
        not contract_reasons
        and not row_reasons
        and overall["all_required_cells_pass"]
        and len(passing_rewrites) >= int(contract["analysis"]["heldout_rewrite_families_min"])
        and identity_controls_pass
    )
    scientific_pass = bool(diagnostic_success and authorized)
    all_reasons = contract_reasons + row_reasons + authorization_reasons
    if scientific_pass:
        status = "scientific_gate_c_pass"
        reason = "All frozen exact-error, correct-decision, held-out rewrite, authorization, and identity requirements pass."
    elif diagnostic_success:
        status = "diagnostic_thresholds_pass_authorization_failed"
        reason = "Numerical diagnostics pass, but scientific authorization or real-evidence requirements are incomplete."
    else:
        status = "gate_c_not_passed"
        reason = "At least one frozen diagnostic, integrity, sample-size, or authorization requirement fails."

    resolved_contract_path = Path(contract_path or DEFAULT_CONTRACT).resolve()
    try:
        reported_contract_path = str(resolved_contract_path.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        reported_contract_path = str(resolved_contract_path)
    return {
        "schema_version": "acl2027_gate_c_exact_error_verdict_v1",
        "artifact_type": "acl2027_gate_c_exact_error_verdict",
        "evidence_class": manifest.get("evidence_class"),
        "claim_eligible": scientific_pass,
        "contract": {
            "path": reported_contract_path,
            "sha256": sha256(resolved_contract_path),
            "validation_reasons": contract_reasons,
        },
        "authorization": {
            "authorized": authorized,
            "reasons": authorization_reasons,
            **authorization_audit,
        },
        "input_audit": {
            **row_audit,
            "row_validation_reasons": row_reasons,
            "rows_artifact": {
                "path": str(rows_path.resolve()),
                "sha256": sha256(rows_path),
            },
        },
        "overall": overall,
        "heldout_rewrite_results": heldout_results,
        "heldout_rewrite_families_passing": passing_rewrites,
        "diagnostic_thresholds_pass": diagnostic_success,
        "scientific_gate_c_pass": scientific_pass,
        "verdict": {
            "status": status,
            "reason": reason,
            "all_failure_reasons": all_reasons,
        },
        "claim_boundary": contract["gate_rule"]["claim_boundary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    print(
        "Gate C tests whether a frozen component set reproduces the model's exact "
        "hidden wrong winner beyond three matched controls while preserving exact "
        "correct decisions within the frozen non-inferiority margin."
    )
    contract = load_json(args.contract.resolve())
    manifest = load_json(args.run_manifest.resolve())
    rows_path = args.rows.resolve()
    result = analyze(
        load_rows(rows_path),
        contract,
        manifest,
        rows_path,
        contract_path=args.contract.resolve(),
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "diagnostic_thresholds_pass": result["diagnostic_thresholds_pass"],
                "scientific_gate_c_pass": result["scientific_gate_c_pass"],
                "status": result["verdict"]["status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
