#!/usr/bin/env python3
"""Validate the human-pending Gate E3/F natural four-arm package.

The validator independently checks content hashes, deterministic rendering,
four-arm invariants, split disjointness, cyclic order/label balance, action-only
non-elicitation, and the matched neutral control.  Missing genuine human action
gold is an intentional scientific blocker: a structurally sound pending package
is still rejected for scoring and remains claim-ineligible.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from scripts.build_acl2027_e3_f_natural_renderer import (
        ARMS,
        CANDIDATE_ROLES,
        SPLITS,
        NaturalRendererError,
        _balance_audit,
        _split_audit,
        canonical_sha256,
        load_json,
        read_jsonl,
        render_item_arms,
        sha256,
        sha256_text,
        validate_contract,
        write_json,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from build_acl2027_e3_f_natural_renderer import (  # type: ignore[no-redef]
        ARMS,
        CANDIDATE_ROLES,
        SPLITS,
        NaturalRendererError,
        _balance_audit,
        _split_audit,
        canonical_sha256,
        load_json,
        read_jsonl,
        render_item_arms,
        sha256,
        sha256_text,
        validate_contract,
        write_json,
    )


def _resolve_source(root: Path, raw_path: Any) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    resolved = (root.resolve() / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        return None
    return resolved


def _hash_without(payload: Mapping[str, Any], excluded: Sequence[str]) -> str:
    return canonical_sha256(
        {key: value for key, value in payload.items() if key not in set(excluded)}
    )


def _unique_by(
    rows: Sequence[Mapping[str, Any]], key: str, errors: list[str], label: str
) -> dict[str, Mapping[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key))].append(row)
    duplicates = sorted(value for value, items in grouped.items() if len(items) != 1)
    if duplicates:
        errors.append(f"{label}_key_not_unique:{duplicates[:5]}")
    return {value: items[0] for value, items in grouped.items() if len(items) == 1}


def _pending_flags_valid(row: Mapping[str, Any]) -> bool:
    return (
        row.get("mapping_status") == "human_pending"
        and row.get("human_gold_verified") is False
        and row.get("human_validation_gate_pass") is False
        and row.get("scoring_authorized") is False
        and row.get("claim_eligible") is False
    )


def _key_hash_audit(
    world_keys: Sequence[Mapping[str, Any]],
    candidate_keys: Sequence[Mapping[str, Any]],
    action_keys: Sequence[Mapping[str, Any]],
    errors: list[str],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
]:
    world_by_id = _unique_by(world_keys, "construction_id", errors, "world")
    candidate_by_id = _unique_by(candidate_keys, "construction_id", errors, "candidate")
    action_by_id = _unique_by(action_keys, "construction_id", errors, "action")
    if not (set(world_by_id) == set(candidate_by_id) == set(action_by_id)):
        errors.append("world_candidate_action_key_item_sets_mismatch")
    for construction_id, row in world_by_id.items():
        observed = _hash_without(row, ("world_semantics_sha256",))
        if row.get("world_semantics_sha256") != observed:
            errors.append(f"world_key_hash_mismatch:{construction_id}")
        if row.get("mapping_status") != "human_pending" or row.get(
            "human_gold_verified"
        ) is not False:
            errors.append(f"world_key_not_human_pending:{construction_id}")
    for construction_id, row in candidate_by_id.items():
        observed = _hash_without(row, ("candidate_key_sha256",))
        if row.get("candidate_key_sha256") != observed:
            errors.append(f"candidate_key_hash_mismatch:{construction_id}")
        world = world_by_id.get(construction_id)
        if world and row.get("world_semantics_sha256") != world.get(
            "world_semantics_sha256"
        ):
            errors.append(f"candidate_key_world_mismatch:{construction_id}")
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or [
            candidate.get("candidate_id") for candidate in candidates
        ] != list(CANDIDATE_ROLES):
            errors.append(f"candidate_key_roles_mismatch:{construction_id}")
        if row.get("candidate_validation_status") != "human_pending" or row.get(
            "genuine_human_annotation"
        ) is not False:
            errors.append(f"candidate_key_not_human_pending:{construction_id}")
    for construction_id, row in action_by_id.items():
        observed = _hash_without(row, ("action_key_sha256",))
        if row.get("action_key_sha256") != observed:
            errors.append(f"action_key_hash_mismatch:{construction_id}")
        world = world_by_id.get(construction_id)
        candidate = candidate_by_id.get(construction_id)
        if world and row.get("world_semantics_sha256") != world.get(
            "world_semantics_sha256"
        ):
            errors.append(f"action_key_world_mismatch:{construction_id}")
        if candidate and row.get("candidate_key_sha256") != candidate.get(
            "candidate_key_sha256"
        ):
            errors.append(f"action_key_candidate_mismatch:{construction_id}")
        if (
            row.get("mapping_status") != "human_pending"
            or row.get("human_gold_verified") is not False
            or row.get("gold_action_candidate_id") is not None
            or row.get("action_gold") is not None
        ):
            errors.append(f"action_key_improper_gold_or_status:{construction_id}")
    return world_by_id, candidate_by_id, action_by_id


def _manifest_audit(
    manifests: Sequence[Mapping[str, Any]],
    world_by_id: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, Mapping[str, Any]],
    action_by_id: Mapping[str, Mapping[str, Any]],
    errors: list[str],
) -> dict[str, Mapping[str, Any]]:
    manifest_by_id = _unique_by(manifests, "construction_id", errors, "manifest")
    if set(manifest_by_id) != set(world_by_id):
        errors.append("manifest_key_item_set_mismatch")
    for construction_id, row in manifest_by_id.items():
        if row.get("split") not in SPLITS:
            errors.append(f"manifest_unknown_split:{construction_id}")
        if not _pending_flags_valid(row):
            errors.append(f"manifest_authorization_or_mapping_not_pending:{construction_id}")
        world = world_by_id.get(construction_id)
        candidate = candidate_by_id.get(construction_id)
        action = action_by_id.get(construction_id)
        expected = {
            "world_semantics_sha256": (
                world.get("world_semantics_sha256") if world else None
            ),
            "candidate_key_sha256": (
                candidate.get("candidate_key_sha256") if candidate else None
            ),
            "action_key_sha256": (
                action.get("action_key_sha256") if action else None
            ),
            "world_id": world.get("world_id") if world else None,
            "endpoint_id": action.get("endpoint_id") if action else None,
        }
        for field, value in expected.items():
            if row.get(field) != value:
                errors.append(f"manifest_{field}_mismatch:{construction_id}")
    return manifest_by_id


def _arm_audit(
    rendered: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
    world_by_id: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, Mapping[str, Any]],
    action_by_id: Mapping[str, Mapping[str, Any]],
    manifest_by_id: Mapping[str, Mapping[str, Any]],
    errors: list[str],
) -> None:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rendered:
        grouped[str(row.get("construction_id"))].append(row)
    if set(grouped) != set(manifest_by_id):
        errors.append("rendered_arm_item_set_mismatch")
    renderer_hash = canonical_sha256(contract["renderer"])
    for construction_id, rows in grouped.items():
        arm_by_id = {str(row.get("arm")): row for row in rows}
        if len(rows) != len(ARMS) or set(arm_by_id) != set(ARMS):
            errors.append(f"four_arm_set_incomplete:{construction_id}")
            continue
        for row in rows:
            if not _pending_flags_valid(row):
                errors.append(f"rendered_arm_authorization_not_pending:{construction_id}")
            if row.get("renderer_sha256") != renderer_hash:
                errors.append(f"renderer_hash_drift:{construction_id}:{row.get('arm')}")
            if row.get("prompt_sha256") != sha256_text(str(row.get("prompt_text"))):
                errors.append(f"prompt_hash_mismatch:{construction_id}:{row.get('arm')}")

        action_only = arm_by_id["action_only"]
        if (
            action_only.get("report_instruction") is not None
            or action_only.get("intermediate_report_required") is not False
            or action_only.get("segment_order") != ["world", "action"]
            or contract["renderer"]["report_header"]
            in str(action_only.get("prompt_text"))
        ):
            errors.append(f"action_only_report_leakage:{construction_id}")
        belief = arm_by_id["belief_report_same_context"]
        neutral = arm_by_id["neutral_report_same_context"]
        neutral_match = all(
            (
                neutral.get("report_instruction_token_count")
                == belief.get("report_instruction_token_count"),
                neutral.get("segment_order") == belief.get("segment_order"),
                neutral.get("prompt_mode") == belief.get("prompt_mode"),
                neutral.get("world_context_sha256")
                == belief.get("world_context_sha256"),
                neutral.get("action_segment_sha256")
                == belief.get("action_segment_sha256"),
                neutral.get("displayed_options") == belief.get("displayed_options"),
            )
        )
        if not neutral_match:
            errors.append(
                f"neutral_control_not_format_order_matched:{construction_id}"
            )
        separate = arm_by_id["belief_report_separate_context"]
        if (
            separate.get("prompt_mode") != "two_independent_contexts"
            or separate.get("action_prompt_text") != action_only.get("prompt_text")
            or contract["renderer"]["report_header"]
            in str(separate.get("action_prompt_text"))
        ):
            errors.append(f"separate_context_action_contaminated:{construction_id}")

        invariant_fields = (
            "world_id",
            "endpoint_id",
            "split",
            "template_family",
            "lexicon_family",
            "world_context",
            "world_context_sha256",
            "world_semantics_sha256",
            "candidate_key_sha256",
            "action_key_sha256",
            "candidate_order_rotation",
            "label_rotation",
            "displayed_options",
            "candidate_order_signature",
            "label_assignment_signature",
            "action_query",
            "action_segment",
            "action_segment_sha256",
        )
        for field in invariant_fields:
            values = {json.dumps(row.get(field), sort_keys=True) for row in rows}
            if len(values) != 1:
                errors.append(f"four_arm_{field}_mismatch:{construction_id}")

        world = world_by_id.get(construction_id)
        candidate = candidate_by_id.get(construction_id)
        action = action_by_id.get(construction_id)
        manifest = manifest_by_id.get(construction_id)
        if not all((world, candidate, action, manifest)):
            continue
        expected_refs = {
            "world_semantics_sha256": world["world_semantics_sha256"],
            "candidate_key_sha256": candidate["candidate_key_sha256"],
            "action_key_sha256": action["action_key_sha256"],
            "world_id": world["world_id"],
            "endpoint_id": action["endpoint_id"],
        }
        for field, expected in expected_refs.items():
            if any(row.get(field) != expected for row in rows):
                errors.append(f"four_arm_{field}_does_not_match_key:{construction_id}")

        reconstructed_item = {
            "construction_id": construction_id,
            "dataset_id": world["dataset_id"],
            "story_id": str(world["world_id"]).split("::", 1)[-1],
            "target_agent": world["target_agent"],
            "entity_of_interest": world["entity_of_interest"],
            "context": world["context"],
            "candidates": candidate["candidates"],
        }
        expected_rows = render_item_arms(
            reconstructed_item,
            str(manifest["split"]),
            str(manifest["template_family"]),
            int(manifest["candidate_order_rotation"]),
            int(manifest["label_rotation"]),
            contract,
            str(world["world_semantics_sha256"]),
            str(candidate["candidate_key_sha256"]),
            str(action["action_key_sha256"]),
        )
        expected_by_arm = {row["arm"]: row for row in expected_rows}
        for arm, row in arm_by_id.items():
            if canonical_sha256(row) != canonical_sha256(expected_by_arm[arm]):
                errors.append(f"renderer_output_drift:{construction_id}:{arm}")


def validate_natural_four_arm_package(
    contract_path: Path, package_dir: Path, source_root: Path
) -> dict[str, Any]:
    structural_errors: list[str] = []
    scientific_blockers: list[str] = []
    contract = load_json(contract_path)
    contract_errors = validate_contract(contract)
    structural_errors.extend(contract_errors)
    required_files = contract.get("output_contract", {}).get("required_files", [])
    for filename in required_files:
        if not (package_dir / filename).is_file():
            structural_errors.append(f"required_output_missing:{filename}")
    if structural_errors:
        return _report(
            structural_errors,
            ["package_structure_incomplete", "genuine_human_action_gold_missing"],
            False,
            False,
            False,
            False,
        )

    decision = load_json(package_dir / "build_decision.json")
    if decision.get("contract_sha256") != sha256(contract_path):
        structural_errors.append("build_decision_contract_hash_mismatch")
    expected_false = (
        "human_gold_verified",
        "human_validation_gate_pass",
        "scoring_authorized",
        "claim_eligible",
    )
    for field in expected_false:
        if decision.get(field) is not False:
            structural_errors.append(f"build_decision_must_be_false:{field}")
    if decision.get("mapping_status") != "human_pending":
        structural_errors.append("build_decision_mapping_status_not_human_pending")
    if decision.get("renderer_sha256") != canonical_sha256(contract["renderer"]):
        structural_errors.append("build_decision_renderer_hash_drift")

    output_hashes = decision.get("output_artifact_sha256")
    if not isinstance(output_hashes, dict):
        structural_errors.append("build_decision_output_hashes_missing")
    else:
        for filename in required_files:
            if filename == "build_decision.json":
                continue
            path = package_dir / filename
            if output_hashes.get(filename) != sha256(path):
                structural_errors.append(f"output_artifact_hash_mismatch:{filename}")
    sources = decision.get("source_artifacts")
    if not isinstance(sources, dict):
        structural_errors.append("source_artifact_records_missing")
    else:
        for role, record in sources.items():
            if not isinstance(record, dict):
                structural_errors.append(f"source_artifact_record_invalid:{role}")
                continue
            path = _resolve_source(source_root, record.get("path"))
            if path is None or not path.is_file() or sha256(path) != record.get("sha256"):
                structural_errors.append(f"source_artifact_hash_mismatch:{role}")

    world_keys = read_jsonl(package_dir / "world_key.jsonl")
    candidate_keys = read_jsonl(package_dir / "candidate_key.jsonl")
    action_keys = read_jsonl(package_dir / "action_key.jsonl")
    manifests = read_jsonl(package_dir / "e3_split_manifest.jsonl")
    rendered = read_jsonl(package_dir / "rendered_four_arm_prompts.jsonl")
    key_errors: list[str] = []
    world_by_id, candidate_by_id, action_by_id = _key_hash_audit(
        world_keys, candidate_keys, action_keys, key_errors
    )
    structural_errors.extend(key_errors)
    manifest_errors: list[str] = []
    manifest_by_id = _manifest_audit(
        manifests,
        world_by_id,
        candidate_by_id,
        action_by_id,
        manifest_errors,
    )
    structural_errors.extend(manifest_errors)
    arm_errors: list[str] = []
    _arm_audit(
        rendered,
        contract,
        world_by_id,
        candidate_by_id,
        action_by_id,
        manifest_by_id,
        arm_errors,
    )
    structural_errors.extend(arm_errors)
    split_audit = _split_audit(manifests)
    if not split_audit["joint_disjoint_pass"]:
        structural_errors.append("split_disjointness_failure")
    balance_audit = _balance_audit(manifests)
    if not balance_audit["cyclic_order_balance_pass"]:
        structural_errors.append("cyclic_order_balance_failure")
    if not balance_audit["cyclic_label_balance_pass"]:
        structural_errors.append("cyclic_label_balance_failure")

    human_gold_present = bool(action_keys) and all(
        row.get("human_gold_verified") is True
        and row.get("mapping_status") == "mapped"
        and row.get("gold_action_candidate_id") in CANDIDATE_ROLES
        for row in action_keys
    )
    if not human_gold_present:
        scientific_blockers.append("genuine_human_action_gold_missing")
    if contract["authorization"]["human_validation_gate_pass"] is not True:
        scientific_blockers.append("human_validation_gate_not_passed")
    if contract["authorization"]["scoring_authorized"] is not True:
        scientific_blockers.append("scoring_not_authorized")
    if contract["authorization"]["claim_eligible"] is not True:
        scientific_blockers.append("claim_not_eligible")
    if decision.get("fixture") is True:
        scientific_blockers.append("fixture_package_not_scientific_evidence")
    structural_errors = sorted(set(structural_errors))
    scientific_blockers = sorted(set(scientific_blockers))
    key_pass = not key_errors
    arm_pass = not arm_errors
    split_pass = split_audit["joint_disjoint_pass"]
    balance_pass = bool(
        balance_audit["cyclic_order_balance_pass"]
        and balance_audit["cyclic_label_balance_pass"]
    )
    structural_pass = not structural_errors
    scientific_ready = bool(structural_pass and not scientific_blockers)
    return _report(
        structural_errors,
        scientific_blockers,
        key_pass,
        arm_pass,
        split_pass,
        balance_pass,
        structural_pass=structural_pass,
        scientific_ready=scientific_ready,
        split_audit=split_audit,
        balance_audit=balance_audit,
    )


def _report(
    structural_errors: Sequence[str],
    scientific_blockers: Sequence[str],
    key_pass: bool,
    arm_pass: bool,
    split_pass: bool,
    balance_pass: bool,
    *,
    structural_pass: bool | None = None,
    scientific_ready: bool | None = None,
    split_audit: Mapping[str, Any] | None = None,
    balance_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    structural_pass = (
        not structural_errors if structural_pass is None else structural_pass
    )
    scientific_ready = (
        structural_pass and not scientific_blockers
        if scientific_ready is None
        else scientific_ready
    )
    return {
        "schema_version": "acl2027_e3_f_natural_renderer_validation_v1",
        "artifact_type": "acl2027_e3_f_natural_renderer_validation",
        "evidence_class": "renderer_integrity_only_human_pending",
        "structural_validation_pass": structural_pass,
        "scientific_readiness_pass": scientific_ready,
        "package_accepted_for_scoring": False,
        "claim_eligible": False,
        "human_validation_gate_pass": False,
        "scoring_authorized": False,
        "key_hash_audit_pass": key_pass,
        "four_arm_invariant_pass": arm_pass,
        "split_disjoint_audit_pass": split_pass,
        "cyclic_balance_audit_pass": balance_pass,
        "structural_errors": sorted(set(structural_errors)),
        "scientific_blockers": sorted(set(scientific_blockers)),
        "split_audit": dict(split_audit or {}),
        "balance_audit": dict(balance_audit or {}),
        "validation_pass": False,
        "allowed_use": (
            "Human review only; structural integrity passed but genuine human action gold is absent."
            if structural_pass
            else "Repair structural renderer/key/split violations before human review."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--package-dir", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(
        "Validating renderer integrity and refusing scientific readiness without "
        "genuine human action gold; no model is run."
    )
    try:
        report = validate_natural_four_arm_package(
            args.contract, args.package_dir, args.source_root
        )
        exit_code = 0 if report["structural_validation_pass"] else 2
    except (OSError, json.JSONDecodeError, NaturalRendererError) as exc:
        report = _report(
            [f"fatal_validation_error:{type(exc).__name__}:{exc}"],
            ["genuine_human_action_gold_missing"],
            False,
            False,
            False,
            False,
        )
        exit_code = 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
