#!/usr/bin/env python3
"""Validate the ACL 2027 evidence registry and block mock-to-claim leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


NON_EMPIRICAL_MARKERS = (
    "mock",
    "proxy",
    "smoke",
    "exploratory",
    "superseded",
    "invalid_tokenization",
    "hand_parameterized",
    "invalid_scientific_axis",
    "incomplete_human_gate",
)

EXPECTED_CLAIM_LEVELS = {
    "L0": "association",
    "L1": "locked_out_of_world_prediction",
    "L2": "matched_control_causal_effect",
    "L3": "error_complete_mechanistic_explanation",
    "L4": "fixed_checkpoint_structural_transfer",
    "L5": "human_validated_external_generalization",
}

ALLOWED_EVIDENCE_CLASSES = {
    "controlled_behavioral",
    "controlled_behavioral_boundary",
    "design_draft_no_execution",
    "incomplete_human_gate",
    "hand_parameterized_proxy",
    "mock",
    "mock_derived_fixture",
    "mock_derived_invalid_scientific_axis",
    "real_data_exploratory_paired_patching",
    "real_data_exploratory_paired_patching_analysis",
    "real_data_exploratory_smoke",
    "real_data_exploratory_smoke_comparison",
    "reproducibility_infrastructure",
    "superseded_exploratory_estimand_mismatch",
    "superseded_exploratory_identity_gate_failure",
    "superseded_exploratory_missing_identity_control",
    "superseded_invalid_tokenization",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_path(repo_root: Path, value: Any) -> tuple[Path | None, str | None]:
    if not isinstance(value, str) or not value:
        return None, "must be a non-empty string"
    relative = Path(value)
    if relative.is_absolute():
        return None, "must be repository-relative"
    root = repo_root.resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        return None, "must resolve inside the repository"
    return resolved, None


def load_registry(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Evidence registry must be a JSON object")
    return payload


def validate_registry(payload: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []
    if payload.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    if not isinstance(payload.get("as_of"), str) or not payload["as_of"]:
        errors.append("as_of must be a non-empty date string")
    if payload.get("claim_levels") != EXPECTED_CLAIM_LEVELS:
        errors.append(
            "claim_levels must match the active fixed-checkpoint evidence ladder"
        )
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("Registry must contain a non-empty artifacts list")
        artifacts = []

    seen_ids: set[str] = set()
    for index, artifact in enumerate(artifacts):
        prefix = f"artifacts[{index}]"
        if not isinstance(artifact, dict):
            errors.append(f"{prefix} must be an object")
            continue

        artifact_id = artifact.get("id")
        if not isinstance(artifact_id, str) or not artifact_id:
            errors.append(f"{prefix}.id must be a non-empty string")
        elif artifact_id in seen_ids:
            errors.append(f"Duplicate artifact id: {artifact_id}")
        else:
            seen_ids.add(artifact_id)

        relative_path = artifact.get("path")
        artifact_path, path_error = repository_path(repo_root, relative_path)
        if path_error:
            errors.append(f"{prefix}.path {path_error}")
        elif artifact_path is not None and not artifact_path.exists():
            errors.append(f"Missing registered artifact: {relative_path}")

        evidence_class = str(artifact.get("evidence_class", "")).lower()
        if evidence_class not in ALLOWED_EVIDENCE_CLASSES:
            errors.append(
                f"{artifact_id}: unknown evidence_class {evidence_class!r}"
            )
        claim_eligible = artifact.get("claim_eligible")
        max_level = artifact.get("max_claim_level")

        if not isinstance(claim_eligible, bool):
            errors.append(f"{prefix}.claim_eligible must be boolean")
            continue

        is_non_empirical = any(
            marker in evidence_class for marker in NON_EMPIRICAL_MARKERS
        )
        if is_non_empirical and claim_eligible:
            errors.append(
                f"{artifact_id}: non-empirical class {evidence_class!r} "
                "cannot be claim eligible"
            )
        if not claim_eligible and max_level != "none":
            errors.append(
                f"{artifact_id}: claim-ineligible artifact must have "
                "max_claim_level='none'"
            )
        if claim_eligible and not artifact.get("licensed_claim"):
            errors.append(
                f"{artifact_id}: claim-eligible artifact needs licensed_claim"
            )
        if claim_eligible and max_level not in EXPECTED_CLAIM_LEVELS:
            errors.append(
                f"{artifact_id}: claim-eligible max_claim_level must be one of "
                f"{sorted(EXPECTED_CLAIM_LEVELS)}"
            )
        if claim_eligible and artifact.get("claim_domain") != "behavioral_measurement":
            errors.append(
                f"{artifact_id}: current claim-eligible assets must declare "
                "claim_domain='behavioral_measurement'"
            )
        forbidden = artifact.get("forbidden_claims")
        if claim_eligible and not (
            isinstance(forbidden, list)
            and forbidden
            and all(isinstance(item, str) and item for item in forbidden)
        ):
            errors.append(
                f"{artifact_id}: claim-eligible artifact needs non-empty forbidden_claims"
            )
        locked_sha = artifact.get("sha256")
        if claim_eligible:
            if not (
                isinstance(locked_sha, str)
                and len(locked_sha) == 64
                and all(char in "0123456789abcdef" for char in locked_sha)
            ):
                errors.append(
                    f"{artifact_id}: claim-eligible artifact needs lowercase sha256"
                )
            elif artifact_path is None or not artifact_path.is_file():
                errors.append(
                    f"{artifact_id}: claim-eligible path must be a regular file"
                )
        if locked_sha is not None:
            if not (
                isinstance(locked_sha, str)
                and len(locked_sha) == 64
                and all(char in "0123456789abcdef" for char in locked_sha)
            ):
                errors.append(f"{artifact_id}: sha256 must be lowercase hex or null")
            elif artifact_path is None or not artifact_path.is_file():
                errors.append(
                    f"{artifact_id}: a registered sha256 requires a regular file"
                )
            elif sha256_file(artifact_path) != locked_sha:
                errors.append(f"{artifact_id}: registered sha256 does not match bytes")
        if (
            claim_eligible
            and evidence_class == "controlled_behavioral"
            and artifact.get("scoring_contract")
            != "joint_prompt_space_candidate_suffix_v2"
        ):
            errors.append(
                f"{artifact_id}: controlled behavioral score evidence must use "
                "the joint prompt-candidate tokenization contract"
            )

    active_protocol = payload.get("active_protocol")
    protocol_path, protocol_error = repository_path(repo_root, active_protocol)
    if protocol_error or protocol_path is None or not protocol_path.is_file():
        errors.append("active_protocol must resolve to an existing file")

    global_forbidden = payload.get("global_forbidden_uses")
    if not (
        isinstance(global_forbidden, list)
        and global_forbidden
        and all(isinstance(item, str) and item for item in global_forbidden)
    ):
        errors.append("global_forbidden_uses must be a non-empty string list")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("acl2027_workspace/evidence_status_20261119.json"),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    registry_path = args.registry
    if not registry_path.is_absolute():
        registry_path = args.repo_root / registry_path

    payload = load_registry(registry_path)
    errors = validate_registry(payload, args.repo_root)
    report = {
        "registry": str(registry_path),
        "artifact_count": len(payload.get("artifacts", [])),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
