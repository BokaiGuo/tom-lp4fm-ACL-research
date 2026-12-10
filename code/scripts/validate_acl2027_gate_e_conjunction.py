#!/usr/bin/env python3
"""Validate the four-way ACL 2027 Gate-E external-validity conjunction.

This is a read-only evidence validator.  It never runs a model, creates human
annotations, or repairs a failed subgate.  E1--E4 remain separately reported,
and Gate E can pass only when every artifact, dependency, evidence boundary,
and authorization check passes under one frozen study boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


CONTRACT_SCHEMA = "acl2027_gate_e_conjunction_contract_v1"
MANIFEST_SCHEMA = "acl2027_gate_e_conjunction_input_manifest_v1"
SUBGATES = ("E1", "E2", "E3", "E4")


class GateEValidationError(ValueError):
    """Raised for a malformed top-level contract or manifest."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GateEValidationError(f"{path}: expected a JSON object")
    return payload


def timestamp_complete(value: Any, required_fields: Sequence[str]) -> bool:
    return isinstance(value, dict) and all(
        isinstance(value.get(field), str) and bool(value[field].strip())
        for field in required_fields
    )


def resolve_repo_path(repo_root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise GateEValidationError("artifact path must be a non-empty string")
    path = Path(raw_path)
    if path.is_absolute():
        raise GateEValidationError("artifact paths must be repository-relative")
    root = repo_root.resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise GateEValidationError("artifact path escapes the repository root")
    return resolved


def validate_contract(contract: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        errors.append("contract_schema_mismatch")
    if contract.get("required_subgates") != list(SUBGATES):
        errors.append("contract_required_subgates_must_be_E1_E2_E3_E4")
    subgates = contract.get("subgates")
    if not isinstance(subgates, dict) or set(subgates) != set(SUBGATES):
        errors.append("contract_subgate_specs_must_be_exactly_E1_E2_E3_E4")
    else:
        expected_dependencies = {
            "E1": [],
            "E2": ["E1"],
            "E3": ["E1"],
            "E4": ["E1", "E2", "E3"],
        }
        for gate in SUBGATES:
            spec = subgates[gate]
            if not isinstance(spec, dict):
                errors.append(f"contract_subgate_spec_not_object:{gate}")
                continue
            for field in ("name", "artifact_type", "evidence_class", "pass_field"):
                if not isinstance(spec.get(field), str) or not spec[field]:
                    errors.append(f"contract_subgate_field_missing:{gate}:{field}")
            if spec.get("dependencies") != expected_dependencies[gate]:
                errors.append(f"contract_dependency_graph_mismatch:{gate}")
    manifest_contract = contract.get("input_manifest_contract")
    if not isinstance(manifest_contract, dict):
        errors.append("input_manifest_contract_missing")
    elif manifest_contract.get("schema_version") != MANIFEST_SCHEMA:
        errors.append("input_manifest_schema_mismatch")
    for section in (
        "artifact_contract",
        "genuine_human_validation_contract",
        "study_boundary_contract",
        "e4_transport_boundary_contract",
    ):
        if not isinstance(contract.get(section), dict):
            errors.append(f"contract_section_missing:{section}")
    if contract.get("target_model_parameter_updates_allowed") is not False:
        errors.append("contract_must_prohibit_target_model_updates")
    return errors


def contract_authorization(contract: Mapping[str, Any]) -> dict[str, Any]:
    authorization = contract.get("authorization")
    timestamp_fields = (
        contract.get("input_manifest_contract", {}).get("external_timestamp_fields")
        or ["kind", "uri", "timestamp_utc"]
    )
    reasons: list[str] = []
    if not isinstance(authorization, dict):
        reasons.append("contract_authorization_missing")
    else:
        if authorization.get("scientific_gate_pass_authorized") is not True:
            reasons.append("contract_scientific_gate_pass_not_authorized")
        if not timestamp_complete(authorization.get("external_timestamp"), timestamp_fields):
            reasons.append("contract_external_timestamp_missing_or_incomplete")
    return {"authorized": not reasons, "reasons": reasons}


def validate_manifest(
    manifest: Mapping[str, Any], contract: Mapping[str, Any], contract_path: Path
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    manifest_contract = contract["input_manifest_contract"]
    if manifest.get("schema_version") != manifest_contract["schema_version"]:
        errors.append("manifest_schema_mismatch")
    if manifest.get("status") != manifest_contract["status"]:
        errors.append("manifest_status_not_frozen")
    if manifest.get("contract_sha256") != sha256(contract_path):
        errors.append("manifest_contract_hash_mismatch")
    if manifest.get("fixture") is not False:
        errors.append("manifest_fixture_must_be_false")
    if manifest.get("scientific_gate_evaluation_authorized") is not True:
        errors.append("manifest_scientific_evaluation_not_authorized")
    timestamp_fields = manifest_contract["external_timestamp_fields"]
    if not timestamp_complete(manifest.get("external_timestamp"), timestamp_fields):
        errors.append("manifest_external_timestamp_missing_or_incomplete")
    artifacts = manifest.get("subgate_artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(SUBGATES):
        errors.append("manifest_subgate_artifacts_must_be_exactly_E1_E2_E3_E4")
    else:
        for gate in SUBGATES:
            record = artifacts[gate]
            if not isinstance(record, dict):
                errors.append(f"manifest_artifact_record_not_object:{gate}")
                continue
            if not isinstance(record.get("path"), str) or not record["path"]:
                errors.append(f"manifest_artifact_path_missing:{gate}")
            if not is_sha256(record.get("sha256")):
                errors.append(f"manifest_artifact_hash_invalid:{gate}")
    expected = manifest.get("expected_boundary_hashes")
    required_hashes = (
        "study_boundary_sha256",
        "renderer_sha256",
        "model_panel_sha256",
    )
    if not isinstance(expected, dict):
        errors.append("manifest_expected_boundary_hashes_missing")
    else:
        for field in required_hashes:
            if not is_sha256(expected.get(field)):
                errors.append(f"manifest_expected_boundary_hash_invalid:{field}")
    authorization = {
        "authorized": not any(
            error
            in {
                "manifest_fixture_must_be_false",
                "manifest_scientific_evaluation_not_authorized",
                "manifest_external_timestamp_missing_or_incomplete",
                "manifest_status_not_frozen",
                "manifest_contract_hash_mismatch",
            }
            for error in errors
        ),
        "reasons": [
            error
            for error in errors
            if error.startswith("manifest_")
            and (
                "authorized" in error
                or "timestamp" in error
                or "fixture" in error
                or "status" in error
                or "contract_hash" in error
            )
        ],
    }
    return errors, authorization


def validate_study_boundary(
    boundary: Any, contract: Mapping[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    summary: dict[str, Any] = {}
    rules = contract["study_boundary_contract"]
    if not isinstance(boundary, dict):
        return ["study_boundary_missing_or_not_object"], summary
    for section in rules["required_sections"]:
        if not isinstance(boundary.get(section), dict):
            errors.append(f"study_boundary_section_missing:{section}")

    renderer = boundary.get("renderer", {})
    for field in rules["renderer_required_fields"]:
        if field.endswith("sha256"):
            if not is_sha256(renderer.get(field)):
                errors.append(f"renderer_hash_invalid:{field}")
        elif not isinstance(renderer.get(field), str) or not renderer[field]:
            errors.append(f"renderer_field_missing:{field}")

    panel = boundary.get("model_panel", {})
    for field in rules["model_panel_required_fields"]:
        if field == "models":
            continue
        if field.endswith("sha256"):
            if not is_sha256(panel.get(field)):
                errors.append(f"model_panel_hash_invalid:{field}")
        elif not isinstance(panel.get(field), str) or not panel[field]:
            errors.append(f"model_panel_field_missing:{field}")
    models = panel.get("models")
    model_ids: list[str] = []
    model_families: list[str] = []
    if not isinstance(models, list) or not models:
        errors.append("model_panel_models_missing")
    else:
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                errors.append(f"model_record_not_object:{index}")
                continue
            for field in rules["model_required_fields"]:
                if field.endswith("sha256"):
                    if not is_sha256(model.get(field)):
                        errors.append(f"model_hash_invalid:{index}:{field}")
                elif not isinstance(model.get(field), str) or not model[field]:
                    errors.append(f"model_field_missing:{index}:{field}")
            if isinstance(model.get("model_id"), str):
                model_ids.append(model["model_id"])
            if isinstance(model.get("model_family"), str):
                model_families.append(model["model_family"])
        if len(model_ids) != len(set(model_ids)):
            errors.append("model_ids_not_unique")
        if len(set(model_families)) < int(rules["minimum_distinct_model_families"]):
            errors.append("model_family_boundary_too_narrow")

    natural = boundary.get("natural_data", {})
    for field in rules["natural_data_required_fields"]:
        value = natural.get(field)
        if field.endswith("sha256"):
            if not is_sha256(value):
                errors.append(f"natural_data_hash_invalid:{field}")
        elif field == "dataset_ids":
            if not isinstance(value, list) or not value or len(value) != len(set(value)):
                errors.append("natural_data_dataset_ids_invalid")
    summary = {
        "study_boundary_sha256": canonical_sha256(boundary),
        "renderer_sha256": renderer.get("renderer_sha256"),
        "model_panel_sha256": panel.get("panel_sha256"),
        "model_ids": sorted(model_ids),
        "model_families": sorted(set(model_families)),
        "human_validation_gate_sha256": natural.get("human_validation_gate_sha256"),
    }
    return errors, summary


def verify_hashed_input_artifacts(
    artifact: Mapping[str, Any], repo_root: Path
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    verified: dict[str, Any] = {}
    records = artifact.get("input_artifacts")
    if not isinstance(records, dict) or not records:
        return ["input_artifacts_missing_or_empty"], verified
    for role, record in sorted(records.items()):
        if not isinstance(record, dict):
            errors.append(f"input_artifact_record_not_object:{role}")
            continue
        try:
            path = resolve_repo_path(repo_root, record.get("path"))
        except GateEValidationError as exc:
            errors.append(f"input_artifact_path_invalid:{role}:{exc}")
            continue
        expected = record.get("sha256")
        exists = path.is_file()
        observed = sha256(path) if exists else None
        match = bool(exists and is_sha256(expected) and expected == observed)
        verified[role] = {
            "path": str(record.get("path")),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "exists": exists,
            "hash_match": match,
        }
        if not match:
            errors.append(f"input_artifact_hash_or_existence_failure:{role}")
    return errors, verified


def validate_human_gate(
    artifact: Mapping[str, Any], boundary: Mapping[str, Any], contract: Mapping[str, Any]
) -> list[str]:
    errors: list[str] = []
    human = artifact.get("genuine_human_validation")
    rules = contract["genuine_human_validation_contract"]
    if not isinstance(human, dict):
        return ["genuine_human_validation_metadata_missing"]
    if human.get("decision") != rules["decision"]:
        errors.append("human_validation_decision_not_pass")
    if human.get("gate_pass") is not True:
        errors.append("human_validation_gate_not_passed")
    if human.get("genuine_independent_humans") is not True:
        errors.append("human_validation_not_genuine_independent_humans")
    for field, minimum in (
        ("independent_annotators", rules["independent_annotators_min"]),
        ("human_adjudicators", rules["human_adjudicators_min"]),
    ):
        try:
            if int(human.get(field, -1)) < int(minimum):
                errors.append(f"human_validation_count_below_minimum:{field}")
        except (TypeError, ValueError):
            errors.append(f"human_validation_count_invalid:{field}")
    for field, minimum in (
        ("provenance_cohen_kappa", rules["provenance_cohen_kappa_min"]),
        (
            "insertion_validity_agreement",
            rules["insertion_validity_agreement_min"],
        ),
    ):
        try:
            value = float(human.get(field))
            if not math.isfinite(value) or value < float(minimum):
                errors.append(f"human_validation_metric_below_minimum:{field}")
        except (TypeError, ValueError):
            errors.append(f"human_validation_metric_invalid:{field}")
    boundary_hash = (
        boundary.get("natural_data", {}).get("human_validation_gate_sha256")
        if isinstance(boundary, dict)
        else None
    )
    if human.get("gate_artifact_sha256") != boundary_hash:
        errors.append("human_gate_hash_does_not_match_study_boundary")
    input_artifacts = artifact.get("input_artifacts", {})
    input_gate = input_artifacts.get("human_validation_gate", {})
    if input_gate.get("sha256") != boundary_hash:
        errors.append("human_gate_hash_does_not_match_input_artifact")
    candidate_hash = boundary.get("natural_data", {}).get("candidate_key_sha256")
    if input_artifacts.get("candidate_key", {}).get("sha256") != candidate_hash:
        errors.append("candidate_key_hash_does_not_match_study_boundary")
    adjudication_hash = boundary.get("natural_data", {}).get("adjudication_sha256")
    if input_artifacts.get("adjudication", {}).get("sha256") != adjudication_hash:
        errors.append("adjudication_hash_does_not_match_study_boundary")
    return errors


def validate_e4_transport_boundary(
    artifact: Mapping[str, Any],
    boundary_summary: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    rules = contract["e4_transport_boundary_contract"]
    transport = artifact.get("transport_boundary")
    if not isinstance(transport, dict):
        return ["e4_transport_boundary_missing"]
    boolean_rules = (
        ("renderer_interface_boundary_predeclared", "renderer_interface_boundary_predeclared_required"),
        ("model_family_boundary_predeclared", "model_family_boundary_predeclared_required"),
        ("renderer_hash_match", "renderer_hash_match_required"),
        ("interface_transport_pass", "interface_transport_pass_required"),
        ("model_family_transport_pass", "model_family_transport_pass_required"),
    )
    for field, rule in boolean_rules:
        if rules.get(rule) is True and transport.get(field) is not True:
            errors.append(f"e4_transport_requirement_failed:{field}")
    if transport.get("primary_renderer_sha256") != boundary_summary.get("renderer_sha256"):
        errors.append("e4_primary_renderer_hash_mismatch")
    interfaces = transport.get("tested_interfaces")
    if not isinstance(interfaces, list) or len(interfaces) < int(
        rules["minimum_tested_interfaces"]
    ):
        errors.append("e4_tested_interfaces_below_minimum")
    else:
        interface_ids: list[str] = []
        for index, interface in enumerate(interfaces):
            if not isinstance(interface, dict):
                errors.append(f"e4_interface_record_invalid:{index}")
                continue
            if not isinstance(interface.get("interface_id"), str) or not interface["interface_id"]:
                errors.append(f"e4_interface_id_missing:{index}")
            else:
                interface_ids.append(interface["interface_id"])
            if not is_sha256(interface.get("renderer_sha256")):
                errors.append(f"e4_interface_renderer_hash_invalid:{index}")
        if len(interface_ids) != len(set(interface_ids)):
            errors.append("e4_interface_ids_not_unique")
    families = transport.get("evaluated_model_families")
    if not isinstance(families, list) or set(families) != set(
        boundary_summary.get("model_families", [])
    ):
        errors.append("e4_model_family_boundary_mismatch")
    boundary_manifest_hash = transport.get("boundary_manifest_sha256")
    if not is_sha256(boundary_manifest_hash):
        errors.append("e4_boundary_manifest_hash_invalid")
    input_hash = (
        artifact.get("input_artifacts", {})
        .get("transport_boundary_manifest", {})
        .get("sha256")
    )
    if input_hash != boundary_manifest_hash:
        errors.append("e4_boundary_manifest_input_hash_mismatch")
    return errors


def initial_subgate_report(gate: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "gate": gate,
        "name": spec.get("name"),
        "artifact": None,
        "artifact_declared_pass": False,
        "claim_eligible": False,
        "evidence_class": None,
        "artifact_validation_pass": False,
        "boundary_match": False,
        "dependency_checks": {},
        "dependencies_satisfied": False,
        "subgate_conjunct_pass": False,
        "validation_errors": [],
    }


def validate_subgate_artifact(
    gate: str,
    artifact: Mapping[str, Any],
    artifact_hash: str,
    spec: Mapping[str, Any],
    contract: Mapping[str, Any],
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    report = initial_subgate_report(gate, spec)
    errors: list[str] = []
    report["evidence_class"] = artifact.get("evidence_class")
    report["claim_eligible"] = artifact.get("claim_eligible") is True
    report["artifact_declared_pass"] = artifact.get(spec["pass_field"]) is True
    if artifact.get("artifact_type") != spec["artifact_type"]:
        errors.append("artifact_type_mismatch")
    if artifact.get("evidence_class") != spec["evidence_class"]:
        errors.append("evidence_class_mismatch")
    if artifact.get("claim_eligible") is not True:
        errors.append("claim_eligible_not_true")
    if artifact.get("fixture") is not False:
        errors.append("artifact_fixture_must_be_false")
    if artifact.get("target_model_parameters_updated") is not False:
        errors.append("target_model_parameters_updated_not_false")
    if artifact.get("renderer_model_boundary_verified") is not True:
        errors.append("renderer_model_boundary_not_verified")
    decision_field = spec.get("decision_field")
    if report["artifact_declared_pass"] and decision_field:
        if artifact.get(decision_field) != spec.get("pass_decision"):
            errors.append("pass_decision_token_mismatch")

    boundary = artifact.get("study_boundary")
    boundary_errors, boundary_summary = validate_study_boundary(boundary, contract)
    errors.extend(boundary_errors)
    boundary_hash = canonical_sha256(boundary) if isinstance(boundary, dict) else None
    if artifact.get("study_boundary_sha256") != boundary_hash:
        errors.append("study_boundary_internal_hash_mismatch")
    evaluated_models = artifact.get("evaluated_model_ids")
    if not isinstance(evaluated_models, list) or set(evaluated_models) != set(
        boundary_summary.get("model_ids", [])
    ) or len(evaluated_models) != len(set(evaluated_models)):
        errors.append("evaluated_model_ids_do_not_equal_frozen_panel")

    input_errors, verified_inputs = verify_hashed_input_artifacts(artifact, repo_root)
    errors.extend(input_errors)
    if spec.get("requires_genuine_human_validation") is True:
        errors.extend(validate_human_gate(artifact, boundary, contract))
    if gate == "E4":
        errors.extend(validate_e4_transport_boundary(artifact, boundary_summary, contract))

    report["artifact"] = {
        "sha256": artifact_hash,
        "study_boundary_sha256": boundary_hash,
        "verified_input_artifacts": verified_inputs,
    }
    report["validation_errors"] = sorted(set(errors))
    report["artifact_validation_pass"] = not report["validation_errors"]
    return report, boundary_summary


def fatal_report(message: str, contract_path: Path | None = None) -> dict[str, Any]:
    return {
        "artifact_type": "acl2027_gate_e_conjunction_verdict",
        "evidence_class": "gate_e_validator_failure",
        "claim_eligible": False,
        "contract": {"path": str(contract_path) if contract_path else None},
        "subgates": {
            gate: {
                "gate": gate,
                "artifact_validation_pass": False,
                "subgate_conjunct_pass": False,
                "validation_errors": ["top_level_validation_failure"],
            }
            for gate in SUBGATES
        },
        "all_four_subgates_reported_separately": True,
        "gate_e_pass": False,
        "verdict": {
            "status": "fail_closed_top_level_input_error",
            "allowed_claim": "No Gate-E external-validity claim is licensed.",
        },
        "fatal_error": message,
    }


def build_gate_e_verdict(
    contract_path: Path, manifest_path: Path, repo_root: Path
) -> dict[str, Any]:
    contract = load_json(contract_path)
    contract_errors = validate_contract(contract)
    specs = contract.get("subgates") if isinstance(contract.get("subgates"), dict) else {}
    if contract_errors:
        report = fatal_report(";".join(contract_errors), contract_path)
        report["contract_validation"] = {"pass": False, "errors": contract_errors}
        return report
    manifest = load_json(manifest_path)
    manifest_errors, manifest_authorization = validate_manifest(
        manifest, contract, contract_path
    )
    top_contract_authorization = contract_authorization(contract)
    reports = {
        gate: initial_subgate_report(gate, specs[gate]) for gate in SUBGATES
    }
    artifacts: dict[str, dict[str, Any]] = {}
    artifact_hashes: dict[str, str] = {}
    boundary_summaries: dict[str, dict[str, Any]] = {}

    records = manifest.get("subgate_artifacts")
    if isinstance(records, dict):
        for gate in SUBGATES:
            record = records.get(gate)
            if not isinstance(record, dict):
                reports[gate]["validation_errors"].append("manifest_record_missing")
                continue
            try:
                path = resolve_repo_path(repo_root, record.get("path"))
            except GateEValidationError as exc:
                reports[gate]["validation_errors"].append(f"artifact_path_invalid:{exc}")
                continue
            expected = record.get("sha256")
            observed = sha256(path) if path.is_file() else None
            hash_match = bool(path.is_file() and expected == observed and is_sha256(expected))
            reports[gate]["artifact"] = {
                "path": str(record.get("path")),
                "expected_sha256": expected,
                "observed_sha256": observed,
                "exists": path.is_file(),
                "hash_match": hash_match,
            }
            if not hash_match:
                reports[gate]["validation_errors"].append("manifest_artifact_hash_or_existence_failure")
                continue
            try:
                artifact = load_json(path)
            except (OSError, json.JSONDecodeError, GateEValidationError) as exc:
                reports[gate]["validation_errors"].append(f"artifact_json_invalid:{exc}")
                continue
            artifacts[gate] = artifact
            artifact_hashes[gate] = observed
            report, boundary_summary = validate_subgate_artifact(
                gate, artifact, observed, specs[gate], contract, repo_root
            )
            report["artifact"]["path"] = str(record.get("path"))
            report["artifact"]["expected_sha256"] = expected
            report["artifact"]["observed_sha256"] = observed
            report["artifact"]["hash_match"] = True
            reports[gate] = report
            boundary_summaries[gate] = boundary_summary

    expected_boundary = manifest.get("expected_boundary_hashes", {})
    supplied_boundary_hashes = {
        gate: report.get("artifact", {}).get("study_boundary_sha256")
        if isinstance(report.get("artifact"), dict)
        else None
        for gate, report in reports.items()
    }
    non_null_boundaries = [value for value in supplied_boundary_hashes.values() if value]
    exact_boundary_equality = bool(
        len(non_null_boundaries) == len(SUBGATES)
        and len(set(non_null_boundaries)) == 1
    )
    boundary_expected_match = bool(
        exact_boundary_equality
        and non_null_boundaries[0] == expected_boundary.get("study_boundary_sha256")
        and all(
            summary.get("renderer_sha256") == expected_boundary.get("renderer_sha256")
            and summary.get("model_panel_sha256")
            == expected_boundary.get("model_panel_sha256")
            for summary in boundary_summaries.values()
        )
        and len(boundary_summaries) == len(SUBGATES)
    )
    shared_boundary_pass = exact_boundary_equality and boundary_expected_match
    for gate in SUBGATES:
        reports[gate]["boundary_match"] = bool(
            shared_boundary_pass and supplied_boundary_hashes[gate] in non_null_boundaries
        )
        if not reports[gate]["boundary_match"]:
            reports[gate]["validation_errors"] = sorted(
                set(reports[gate]["validation_errors"] + ["shared_study_boundary_mismatch"])
            )
        reports[gate]["artifact_validation_pass"] = not reports[gate]["validation_errors"]

    for gate in SUBGATES:
        expected_dependencies = specs[gate]["dependencies"]
        dependency_records = artifacts.get(gate, {}).get("dependencies")
        if not isinstance(dependency_records, dict):
            dependency_records = {}
        dependency_checks: dict[str, Any] = {}
        exact_keys = set(dependency_records) == set(expected_dependencies)
        if not exact_keys:
            reports[gate]["validation_errors"] = sorted(
                set(reports[gate]["validation_errors"] + ["dependency_key_set_mismatch"])
            )
        for dependency in expected_dependencies:
            supplied = dependency_records.get(dependency)
            supplied_hash = (
                supplied.get("artifact_sha256") if isinstance(supplied, dict) else None
            )
            expected_hash = artifact_hashes.get(dependency)
            hash_match = bool(expected_hash and supplied_hash == expected_hash)
            dependency_checks[dependency] = {
                "supplied_sha256": supplied_hash,
                "expected_sha256": expected_hash,
                "hash_match": hash_match,
            }
            if not hash_match:
                reports[gate]["validation_errors"] = sorted(
                    set(
                        reports[gate]["validation_errors"]
                        + [f"dependency_hash_mismatch:{dependency}"]
                    )
                )
        reports[gate]["dependency_checks"] = dependency_checks
        reports[gate]["artifact_validation_pass"] = not reports[gate]["validation_errors"]

    conjunct_passes: dict[str, bool] = {}
    for gate in SUBGATES:
        dependencies_satisfied = all(
            conjunct_passes.get(dependency, False)
            for dependency in specs[gate]["dependencies"]
        )
        if not specs[gate]["dependencies"]:
            dependencies_satisfied = True
        reports[gate]["dependencies_satisfied"] = dependencies_satisfied
        reports[gate]["subgate_conjunct_pass"] = bool(
            reports[gate]["artifact_validation_pass"]
            and reports[gate]["artifact_declared_pass"]
            and reports[gate]["claim_eligible"]
            and reports[gate]["boundary_match"]
            and dependencies_satisfied
        )
        conjunct_passes[gate] = reports[gate]["subgate_conjunct_pass"]

    all_artifacts_valid = all(
        reports[gate]["artifact_validation_pass"] for gate in SUBGATES
    )
    all_subgates_pass = all(conjunct_passes.values())
    gate_e_pass = bool(
        not contract_errors
        and not manifest_errors
        and top_contract_authorization["authorized"]
        and manifest_authorization["authorized"]
        and shared_boundary_pass
        and all_subgates_pass
    )
    claim_eligible = bool(
        not contract_errors
        and not manifest_errors
        and top_contract_authorization["authorized"]
        and manifest_authorization["authorized"]
        and shared_boundary_pass
        and all_artifacts_valid
    )
    return {
        "artifact_type": "acl2027_gate_e_conjunction_verdict",
        "evidence_class": (
            "human_validated_gate_e_conjunction_analysis"
            if claim_eligible
            else "gate_e_conjunction_validation_incomplete"
        ),
        "claim_eligible": claim_eligible,
        "target_model_parameters_updated": False,
        "contract": {
            "path": str(contract_path),
            "sha256": sha256(contract_path),
            "validation_pass": not contract_errors,
            "validation_errors": contract_errors,
            "authorization": top_contract_authorization,
        },
        "input_manifest": {
            "path": str(manifest_path),
            "sha256": sha256(manifest_path),
            "validation_pass": not manifest_errors,
            "validation_errors": manifest_errors,
            "authorization": manifest_authorization,
        },
        "study_boundary": {
            "exact_e1_e2_e3_e4_equality": exact_boundary_equality,
            "matches_frozen_manifest_hashes": boundary_expected_match,
            "pass": shared_boundary_pass,
            "subgate_boundary_sha256": supplied_boundary_hashes,
            "expected": expected_boundary,
        },
        "subgates": reports,
        "all_four_subgates_reported_separately": set(reports) == set(SUBGATES),
        "all_four_subgate_conjuncts_pass": all_subgates_pass,
        "gate_e_pass": gate_e_pass,
        "verdict": {
            "status": "pass" if gate_e_pass else "fail_closed_or_incomplete",
            "conjunction": "E1 AND E2 AND E3 AND E4",
            "allowed_claim": (
                "External validity passed under the frozen human, renderer, interface, model-family, and dataset boundaries."
                if gate_e_pass
                else "No Gate-E external-validity claim is licensed. Report each E1-E4 outcome separately."
            ),
            "forbidden_claims_if_failed": [
                "natural benchmark decision consequence is established",
                "candidate-set audit predicts option-free generation across datasets",
                "candidate-set audit predicts independently verified action failure",
                "the result transports across the renderer/interface and model-family boundary",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(
        "Validating the strict E1 AND E2 AND E3 AND E4 conjunction; no model "
        "execution or human-data substitution is performed."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = build_gate_e_verdict(
            args.contract, args.input_manifest, args.repo_root
        )
        exit_code = 0
    except (OSError, json.JSONDecodeError, GateEValidationError, KeyError) as exc:
        result = fatal_report(f"{type(exc).__name__}: {exc}", args.contract)
        exit_code = 2
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"gate_e_pass": result["gate_e_pass"]}, indent=2))
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
