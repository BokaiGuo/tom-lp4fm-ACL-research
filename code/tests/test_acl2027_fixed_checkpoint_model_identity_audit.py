from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import validate_acl2027_fixed_checkpoint_model_identities as identity  # noqa: E402


AUDIT_PATH = (
    REPO_ROOT
    / "acl2027_workspace/acl2027_fixed_checkpoint_model_identity_audit_20261120.json"
)


def _audit() -> dict:
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def _model(payload: dict, analysis_id: str) -> dict:
    return payload["models"][analysis_id]


def test_checked_in_audit_is_valid_without_rehashing_large_shards() -> None:
    assert identity.validate_audit(_audit(), REPO_ROOT, verify_large_files=False) == []


def test_audit_is_permanently_non_claim_and_offline() -> None:
    payload = _audit()
    payload["claim_eligible"] = True
    payload["scoring_authorized"] = True
    payload["network_access_performed_by_validator"] = True
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "claim_eligible_must_be_false" in reasons
    assert "scoring_authorized_must_be_false" in reasons
    assert "network_access_performed_by_validator_must_be_false" in reasons


def test_null_panel_verification_cannot_be_promoted() -> None:
    for analysis_id in (
        "qwen25_7b_instruct",
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
    ):
        payload = _audit()
        _model(payload, analysis_id)["panel_exact_snapshot_verified"] = True
        reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
        assert any("panel_exact_snapshot_verified" in reason for reason in reasons)


def test_qwen_is_hf_mirror_verified_without_direct_huggingface_claim() -> None:
    payload = _audit()
    qwen = _model(payload, "qwen25_7b_instruct")
    qwen["upstream_identity_evidence"]["provider"] = "huggingface.co"
    qwen["upstream_identity_evidence"]["direct_huggingface_co_verified"] = True
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "qwen_upstream_identity_evidence_mismatch" in reasons
    assert "qwen_direct_huggingface_claim_forbidden" in reasons


def test_qwen_mirror_manifest_source_is_frozen() -> None:
    payload = _audit()
    payload["sources"]["qwen_hf_mirror_api_manifest"]["sha256"] = "0" * 64
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "qwen_hf_mirror_api_manifest_reference_mismatch" in reasons


def test_captured_manifest_may_not_be_misrepresented_as_live() -> None:
    payload = _audit()
    _model(payload, "llama32_3b_instruct")["verification_status"][
        "live_upstream_query_verified"
    ] = True
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "llama32_3b_instruct_live_upstream_query_must_be_false" in reasons


def test_mistral_missing_remote_alias_is_fail_closed() -> None:
    payload = _audit()
    mistral = _model(payload, "mistral7b_instruct_v03")
    mistral["verification_status"][
        "captured_upstream_full_runtime_filename_set_verified"
    ] = True
    mistral["captured_manifest_reconciliation"]["missing_local_remote_runtime_files"] = []
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "mistral_remote_tokenizer_alias_gap_must_be_recorded" in reasons


def test_frozen_model_identity_revision_and_path_cannot_drift() -> None:
    payload = _audit()
    llama = _model(payload, "llama32_3b_instruct")
    llama["revision"] = "0" * 40
    llama["local_path"] = "runs/substituted/model"
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "llama32_3b_instruct_revision_mismatch" in reasons
    assert "llama32_3b_instruct_local_path_mismatch" in reasons


def test_self_consistent_source_substitution_is_rejected() -> None:
    payload = _audit()
    payload["sources"]["frozen_model_panel"] = {
        "path": "acl2027_workspace/acl2027_fixed_checkpoint_model_identity_audit_20261120.json",
        "sha256": identity.sha256(AUDIT_PATH),
    }
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "frozen_model_panel_reference_mismatch" in reasons


def test_recorded_runtime_file_hash_drift_is_rejected() -> None:
    payload = _audit()
    qwen = _model(payload, "qwen25_7b_instruct")
    qwen["runtime_files"]["config.json"]["sha256"] = "0" * 64
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "qwen25_7b_instruct_config.json_panel_sha256_mismatch" in reasons


def test_weight_index_shard_completeness_cannot_be_fabricated() -> None:
    payload = _audit()
    phi = _model(payload, "phi35_mini_instruct")
    phi["weight_index"]["present_shards"] = phi["weight_index"]["present_shards"][:-1]
    phi["weight_index"]["missing_shards"] = []
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "phi35_mini_instruct_present_shards_mismatch" in reasons


def test_symlink_or_external_blob_claim_cannot_replace_regular_files() -> None:
    payload = _audit()
    qwen = _model(payload, "qwen25_7b_instruct")
    qwen["storage"]["symlink_count"] = 1
    qwen["runtime_files"]["config.json"]["storage_kind"] = "symlink"
    qwen["runtime_files"]["config.json"]["symlink_target"] = "/tmp/fake"
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "qwen25_7b_instruct_symlink_count_mismatch" in reasons
    assert "qwen25_7b_instruct_config.json_storage_kind_mismatch" in reasons


def test_phi_panel_true_is_limited_to_frozen_critical_files() -> None:
    payload = _audit()
    phi = _model(payload, "phi35_mini_instruct")
    phi["verification_status"]["full_repository_snapshot_verified"] = True
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "phi_full_repository_snapshot_must_not_be_claimed" in reasons


def test_external_timestamp_cannot_be_fabricated() -> None:
    payload = _audit()
    payload["external_timestamp"] = {
        "kind": "local_fixture",
        "uri": "file:///tmp/fake",
        "timestamp_utc": "2026-11-20T00:00:00Z",
    }
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "external_timestamp_must_be_null" in reasons


def test_non_claim_boundary_and_summary_cannot_be_rewritten_as_claims() -> None:
    payload = _audit()
    payload["non_claim_boundary"] = "Upstream verified; safe for claims."
    payload["summary"]["live_upstream_verified"] = ["qwen25_7b_instruct"]
    reasons = identity.validate_audit(payload, REPO_ROOT, verify_large_files=False)
    assert "non_claim_boundary_mismatch" in reasons
    assert "summary_mismatch" in reasons


def test_validation_is_deterministic() -> None:
    payload = _audit()
    first = identity.validate_audit(copy.deepcopy(payload), REPO_ROOT, False)
    second = identity.validate_audit(copy.deepcopy(payload), REPO_ROOT, False)
    assert first == second == []
