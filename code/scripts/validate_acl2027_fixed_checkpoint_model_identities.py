#!/usr/bin/env python3
"""Validate the offline, non-claim ACL-2027 fixed-checkpoint identity audit.

The validator performs no network access and never changes model files.  The
checked-in audit distinguishes current local byte identity from a previously
captured provider manifest and from live upstream verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickletools
from pathlib import Path
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = (
    REPO_ROOT
    / "acl2027_workspace/acl2027_fixed_checkpoint_model_identity_audit_20261120.json"
)
SCHEMA = "acl2027_fixed_checkpoint_model_identity_audit_v1"

EXPECTED_SOURCES = {
    "frozen_model_panel": {
        "path": "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json",
        "sha256": "72ab3437c237254c30617bcc6037ec6aceffc15c13afd5e2436e8c1ea69513c5",
    },
    "captured_modelscope_manifest_audit": {
        "path": "results/coling2027/reproducibility_lock_20261011/model_panel_modelscope_manifest_audit.json",
        "sha256": "eb12d45efcfea2852e0ebde1c7f284d760024b42e84edc72f0dc85b8576e46dd",
    },
    "qwen_hf_mirror_api_manifest": {
        "path": "acl2027_workspace/model_identity_manifests/qwen25_7b_instruct_a09_hf_mirror_api_blobs_20261120.json",
        "sha256": "2a2f22be421c869ee6ce5a270990504e521c37815afbf9e35ba7bc662960ba73",
    },
}

EXPECTED_MODELS: dict[str, dict[str, Any]] = {
    "qwen25_7b_instruct": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "local_path": "runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
        "panel_exact_snapshot_verified": None,
        "top_level_regular_file_count": 12,
        "runtime_files": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
        "shards": [
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        ],
        "index_tensor_bytes": 15_231_233_024,
        "shard_file_bytes": 15_231_271_888,
        "status": {
            "local_runtime_bytes_verified": True,
            "captured_cross_provider_runtime_byte_match": True,
            "captured_upstream_required_runtime_bytes_verified": True,
            "captured_upstream_full_runtime_filename_set_verified": True,
            "frozen_revision_bound_upstream_manifest_verified": True,
            "live_upstream_query_verified": True,
            "full_repository_snapshot_verified": False,
        },
        "missing_remote_runtime": [],
        "presence_conflicts": [],
    },
    "llama32_3b_instruct": {
        "model_id": "LLM-Research/Llama-3.2-3B-Instruct",
        "revision": "e443548a5da3c59ed14484f4bf4a3c61cccd7cab",
        "local_path": "runs/stage65_llama32_3b_cross_family_20260930/model",
        "panel_exact_snapshot_verified": None,
        "top_level_regular_file_count": 10,
        "runtime_files": [
            ".msc",
            ".mv",
            "config.json",
            "generation_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        "shards": [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        "index_tensor_bytes": 6_425_499_648,
        "shard_file_bytes": 6_425_529_048,
        "status": {
            "local_runtime_bytes_verified": True,
            "captured_cross_provider_runtime_byte_match": False,
            "captured_upstream_required_runtime_bytes_verified": True,
            "captured_upstream_full_runtime_filename_set_verified": True,
            "frozen_revision_bound_upstream_manifest_verified": True,
            "live_upstream_query_verified": False,
            "full_repository_snapshot_verified": False,
        },
        "missing_remote_runtime": [],
        "presence_conflicts": [],
    },
    "mistral7b_instruct_v03": {
        "model_id": "LLM-Research/Mistral-7B-Instruct-v0.3",
        "revision": "weights:1636781052754611a9d5d96c5b8684dbcef260a2;config:f2dab2b66b262f0fdf9f5001fe4072ac3960ba69",
        "local_path": "runs/stage64_mistral7b_independent_topology_20260930/model",
        "panel_exact_snapshot_verified": None,
        "top_level_regular_file_count": 12,
        "runtime_files": [
            ".msc",
            ".mv",
            "config.json",
            "generation_config.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
            "model.safetensors.index.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ],
        "shards": [
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ],
        "index_tensor_bytes": 14_496_047_104,
        "shard_file_bytes": 14_496_080_928,
        "status": {
            "local_runtime_bytes_verified": True,
            "captured_cross_provider_runtime_byte_match": False,
            "captured_upstream_required_runtime_bytes_verified": True,
            "captured_upstream_full_runtime_filename_set_verified": False,
            "frozen_revision_bound_upstream_manifest_verified": True,
            "live_upstream_query_verified": False,
            "full_repository_snapshot_verified": False,
        },
        "missing_remote_runtime": ["tokenizer.model.v3"],
        "presence_conflicts": ["tokenizer.model.v3"],
    },
    "phi35_mini_instruct": {
        "model_id": "microsoft/Phi-3.5-mini-instruct",
        "revision": "2fe192450127e6a83f7441aef6e3ca586c338b77",
        "local_path": "runs/coling2027_frozen_model_panel_20261008/phi35_model",
        "panel_exact_snapshot_verified": True,
        "top_level_regular_file_count": 23,
        "runtime_files": [
            "added_tokens.json",
            "config.json",
            "generation_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ],
        "shards": [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        "index_tensor_bytes": 7_642_159_104,
        "shard_file_bytes": 7_642_181_880,
        "status": {
            "local_runtime_bytes_verified": True,
            "captured_cross_provider_runtime_byte_match": True,
            "captured_upstream_required_runtime_bytes_verified": True,
            "captured_upstream_full_runtime_filename_set_verified": False,
            "frozen_revision_bound_upstream_manifest_verified": True,
            "live_upstream_query_verified": False,
            "full_repository_snapshot_verified": False,
        },
        "missing_remote_runtime": [],
        "presence_conflicts": [],
    },
}

EXPECTED_PROVENANCE = {
    "qwen25_7b_instruct": {
        "kind": "huggingface_mirror_cache_ref_and_download_manifest",
        "cache_ref": {
            "path": "runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/refs/main",
            "sha256": "093186ae54b3aee1732dda07e2f9822294c6a985223e52cd50b184c7b37854ba",
            "bytes": 40,
            "content": "a09a35458c702b33eeacc393d103063234e8bc28",
        },
        "download_manifest": {
            "path": "runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28/mirror_download_manifest.json",
            "sha256": "00799706c7a0344a37a14310c9f08438d8c429744d219555e83e83f28d786b5e",
            "bytes": 690,
            "mirror": "https://hf-mirror.com",
            "independent_upstream_evidence": False,
        },
    },
    "llama32_3b_instruct": {
        "kind": "modelscope_cache_metadata",
        "msc": {"sha256": "b97a58a2512a7934ec7ca8dba2d2dab6afb4f4094e422d480a91b5ce28dea8c1", "bytes": 673},
        "mv": {"sha256": "f61c3d6ded58fd267d379dafea0e74cd84e0149aefef16464fb1c9bf0cf768da", "bytes": 36, "content": "Revision:master,CreatedAt:1740594750"},
        "runtime_revisions": ["e443548a5da3c59ed14484f4bf4a3c61cccd7cab"],
    },
    "mistral7b_instruct_v03": {
        "kind": "modelscope_cache_metadata",
        "msc": {"sha256": "d32d0ccdd28956aeaf744a37d5f5bd64076188e66f0fa8020f4e0e0dbca35eba", "bytes": 842},
        "mv": {"sha256": "2b4db94d331503511848887feebbe2b6d073d1a8d9fa9973a665f8a4bdd2f03e", "bytes": 36, "content": "Revision:master,CreatedAt:1726035964"},
        "runtime_revisions": [
            "0072a8caf1282a42c8d823a0a5b40d69548a580a",
            "1636781052754611a9d5d96c5b8684dbcef260a2",
            "f2dab2b66b262f0fdf9f5001fe4072ac3960ba69",
        ],
    },
    "phi35_mini_instruct": {
        "kind": "modelscope_cache_metadata_plus_huggingface_commit_metadata",
        "msc": {"sha256": "02a9db4be3598ca40eb73e06ade80c3fd869c744362b4763c39cd1eb7137a0e2", "bytes": 1500},
        "mv": {"sha256": "6d2b9bd4df73fef5cf852f0d3498781860e4245409ad0b44eee1eeb45a3ef2e1", "bytes": 36, "content": "Revision:master,CreatedAt:1784005837"},
        "modelscope_runtime_revisions": ["587caa7dcc3598f0660243d04c17d8c24bbb1e0e"],
        "modelscope_cache_revisions": [
            "08756d77eca83b8d0971729012b44a38e74adc99",
            "587caa7dcc3598f0660243d04c17d8c24bbb1e0e",
        ],
        "huggingface_metadata_commit": "2fe192450127e6a83f7441aef6e3ca586c338b77",
        "huggingface_metadata_file_count": 11,
        "weight_metadata_present": False,
    },
}

QWEN_MIRROR_EVIDENCE = {
    "provider": "hf-mirror.com",
    "endpoint": (
        "https://hf-mirror.com/api/models/Qwen/Qwen2.5-7B-Instruct/revision/"
        "a09a35458c702b33eeacc393d103063234e8bc28?blobs=true"
    ),
    "raw_manifest": EXPECTED_SOURCES["qwen_hf_mirror_api_manifest"],
    "response_model_id": "Qwen/Qwen2.5-7B-Instruct",
    "response_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "response_last_modified": "2025-01-12T02:10:10.000Z",
    "sibling_count": 14,
    "local_required_file_count": 11,
    "lfs_file_count": 4,
    "git_blob_file_count": 7,
    "local_required_file_set_verified": True,
    "lfs_sha256_and_size_verified": True,
    "non_lfs_git_blob_id_and_size_verified": True,
    "direct_huggingface_co_verified": False,
    "remote_repository_files_absent_locally": [
        ".gitattributes",
        "LICENSE",
        "README.md",
    ],
}
NON_CLAIM_BOUNDARY = (
    "This artifact records a 2026-11-20 offline rehash and reconciliation of "
    "already-local fixed-checkpoint files plus a supplied hf-mirror API response. "
    "It does not authorize scoring, alter frozen panel fields, create an external "
    "timestamp, or claim direct huggingface.co verification."
)
EXPECTED_SUMMARY = {
    "captured_provider_required_runtime_verified": [
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
        "phi35_mini_instruct",
        "qwen25_7b_instruct",
    ],
    "direct_huggingface_co_verified": [],
    "frozen_upstream_critical_files_verified": ["phi35_mini_instruct"],
    "local_runtime_bytes_verified": [
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
        "phi35_mini_instruct",
        "qwen25_7b_instruct",
    ],
    "provider_api_revision_file_set_verified": {
        "hf-mirror.com": ["qwen25_7b_instruct"]
    },
    "upstream_exact_revision_blocked": [],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_path(root: Path, relative: str) -> Path | None:
    if not isinstance(relative, str):
        return None
    raw = Path(relative)
    if raw.is_absolute() or ".." in raw.parts:
        return None
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _source_payloads(
    root: Path, reasons: list[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_SOURCES.items():
        path = _safe_path(root, expected["path"])
        if path is None or not path.is_file():
            reasons.append(f"{name}_source_missing")
            loaded[name] = {}
        elif sha256(path) != expected["sha256"]:
            reasons.append(f"{name}_source_hash_drift")
            loaded[name] = {}
        else:
            loaded[name] = _load_object(path)
    return (
        loaded.get("frozen_model_panel", {}),
        loaded.get("captured_modelscope_manifest_audit", {}),
        loaded.get("qwen_hf_mirror_api_manifest", {}),
    )


def _validate_qwen_mirror_manifest(
    manifest: Mapping[str, Any],
    runtime: Mapping[str, Any],
    local_dir: Path,
    reasons: list[str],
) -> None:
    if (
        manifest.get("id") != QWEN_MIRROR_EVIDENCE["response_model_id"]
        or manifest.get("sha") != QWEN_MIRROR_EVIDENCE["response_revision"]
        or manifest.get("lastModified")
        != QWEN_MIRROR_EVIDENCE["response_last_modified"]
    ):
        reasons.append("qwen_hf_mirror_response_identity_mismatch")
    siblings = manifest.get("siblings")
    if not isinstance(siblings, list):
        reasons.append("qwen_hf_mirror_siblings_missing")
        return
    remote = {
        item.get("rfilename"): item
        for item in siblings
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
    }
    if len(siblings) != QWEN_MIRROR_EVIDENCE["sibling_count"] or len(remote) != len(
        siblings
    ):
        reasons.append("qwen_hf_mirror_sibling_count_mismatch")
    if set(runtime) - set(remote):
        reasons.append("qwen_hf_mirror_required_file_set_incomplete")
    lfs_count = 0
    git_count = 0
    for name, local_record in runtime.items():
        remote_record = remote.get(name)
        if not isinstance(remote_record, dict):
            continue
        path = local_dir / name
        if remote_record.get("size") != local_record.get("bytes"):
            reasons.append(f"qwen_{name}_hf_mirror_size_mismatch")
        lfs = remote_record.get("lfs")
        if isinstance(lfs, dict):
            lfs_count += 1
            if (
                lfs.get("sha256") != local_record.get("sha256")
                or lfs.get("size") != local_record.get("bytes")
            ):
                reasons.append(f"qwen_{name}_hf_mirror_lfs_mismatch")
        else:
            git_count += 1
            if not path.is_file() or git_blob_sha1(path) != remote_record.get("blobId"):
                reasons.append(f"qwen_{name}_hf_mirror_git_blob_mismatch")
    if lfs_count != QWEN_MIRROR_EVIDENCE["lfs_file_count"]:
        reasons.append("qwen_hf_mirror_lfs_file_count_mismatch")
    if git_count != QWEN_MIRROR_EVIDENCE["git_blob_file_count"]:
        reasons.append("qwen_hf_mirror_git_blob_file_count_mismatch")
    absent = sorted(name for name in remote if not (local_dir / name).is_file())
    if absent != QWEN_MIRROR_EVIDENCE["remote_repository_files_absent_locally"]:
        reasons.append("qwen_hf_mirror_remote_absent_file_set_mismatch")


def _validate_provenance(
    analysis_id: str,
    model: Mapping[str, Any],
    local_dir: Path,
    root: Path,
    reasons: list[str],
) -> None:
    actual = model.get("revision_provenance")
    expected = EXPECTED_PROVENANCE[analysis_id]
    if actual != expected:
        reasons.append(f"{analysis_id}_revision_provenance_mismatch")
        return
    if analysis_id == "qwen25_7b_instruct":
        for field in ("cache_ref", "download_manifest"):
            record = expected[field]
            path = _safe_path(root, record["path"])
            if path is None or not path.is_file() or path.stat().st_size != record["bytes"]:
                reasons.append(f"qwen_{field}_missing_or_size_drift")
            elif sha256(path) != record["sha256"]:
                reasons.append(f"qwen_{field}_hash_drift")
        ref_path = _safe_path(root, expected["cache_ref"]["path"])
        if ref_path and ref_path.is_file() and ref_path.read_text() != expected["cache_ref"]["content"]:
            reasons.append("qwen_cache_ref_content_drift")
        manifest_path = _safe_path(root, expected["download_manifest"]["path"])
        if manifest_path and manifest_path.is_file():
            manifest = _load_object(manifest_path)
            if (
                manifest.get("commit")
                != EXPECTED_MODELS[analysis_id]["revision"]
                or manifest.get("model") != EXPECTED_MODELS[analysis_id]["model_id"]
                or manifest.get("mirror") != expected["download_manifest"]["mirror"]
            ):
                reasons.append("qwen_download_manifest_content_mismatch")
        return
    for name in ("msc", "mv"):
        record = expected[name]
        path = local_dir / (".msc" if name == "msc" else ".mv")
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            reasons.append(f"{analysis_id}_{name}_missing_or_size_drift")
        elif sha256(path) != record["sha256"]:
            reasons.append(f"{analysis_id}_{name}_hash_drift")
        if name == "mv" and path.is_file() and path.read_text().strip() != record["content"]:
            reasons.append(f"{analysis_id}_mv_content_drift")
    msc_path = local_dir / ".msc"
    if msc_path.is_file():
        try:
            cache_revisions = sorted(
                {
                    argument
                    for _opcode, argument, _position in pickletools.genops(
                        msc_path.read_bytes()
                    )
                    if isinstance(argument, str)
                    and len(argument) == 40
                    and all(character in "0123456789abcdef" for character in argument)
                }
            )
        except (OSError, ValueError):
            reasons.append(f"{analysis_id}_msc_metadata_unreadable")
            cache_revisions = []
        expected_revisions = expected.get(
            "modelscope_cache_revisions", expected.get("runtime_revisions", [])
        )
        if cache_revisions != expected_revisions:
            reasons.append(f"{analysis_id}_msc_revision_set_mismatch")
    if analysis_id == "phi35_mini_instruct":
        metadata_dir = local_dir / ".cache/huggingface/download"
        metadata_files = sorted(metadata_dir.glob("*.metadata"))
        if len(metadata_files) != expected["huggingface_metadata_file_count"]:
            reasons.append("phi_huggingface_metadata_file_count_mismatch")
        for metadata_path in metadata_files:
            first_line = metadata_path.read_text(encoding="utf-8").splitlines()[0]
            if first_line != expected["huggingface_metadata_commit"]:
                reasons.append("phi_huggingface_metadata_commit_mismatch")
                break
        weight_metadata = list(metadata_dir.glob("*.safetensors.metadata"))
        if bool(weight_metadata) != expected["weight_metadata_present"]:
            reasons.append("phi_weight_metadata_presence_mismatch")


def validate_audit(
    audit: Mapping[str, Any],
    repo_root: Path = REPO_ROOT,
    verify_large_files: bool = False,
) -> list[str]:
    reasons: list[str] = []
    if audit.get("schema_version") != SCHEMA:
        reasons.append("schema_version_mismatch")
    if audit.get("status") != "offline_local_identity_audit_non_claim":
        reasons.append("status_mismatch")
    for field in (
        "claim_eligible",
        "scoring_authorized",
        "external_registration_verified",
        "network_access_performed_by_validator",
        "model_files_modified",
    ):
        if audit.get(field) is not False:
            reasons.append(f"{field}_must_be_false")
    if audit.get("external_timestamp") is not None:
        reasons.append("external_timestamp_must_be_null")
    if audit.get("non_claim_boundary") != NON_CLAIM_BOUNDARY:
        reasons.append("non_claim_boundary_mismatch")
    if audit.get("summary") != EXPECTED_SUMMARY:
        reasons.append("summary_mismatch")

    sources = audit.get("sources")
    if not isinstance(sources, dict):
        reasons.append("sources_missing")
        sources = {}
    for name, expected in EXPECTED_SOURCES.items():
        if sources.get(name) != expected:
            reasons.append(f"{name}_reference_mismatch")
    if audit.get("provided_network_manifest_ingested") is not True:
        reasons.append("provided_network_manifest_ingested_must_be_true")
    panel, captured, qwen_mirror_manifest = _source_payloads(repo_root, reasons)
    panel_models = {
        item.get("analysis_id"): item
        for item in panel.get("models", [])
        if isinstance(item, dict)
    }
    captured_models = captured.get("models", {}) if isinstance(captured, dict) else {}

    models = audit.get("models")
    if not isinstance(models, dict):
        return reasons + ["models_missing"]
    if set(models) != set(EXPECTED_MODELS):
        reasons.append("model_set_mismatch")

    for analysis_id, expected in EXPECTED_MODELS.items():
        model = models.get(analysis_id)
        if not isinstance(model, dict):
            reasons.append(f"{analysis_id}_record_missing")
            continue
        for field in ("model_id", "revision", "local_path", "panel_exact_snapshot_verified"):
            if model.get(field) != expected[field]:
                reasons.append(f"{analysis_id}_{field}_mismatch")
        panel_model = panel_models.get(analysis_id, {})
        if panel_model.get("model_id") != expected["model_id"]:
            reasons.append(f"{analysis_id}_panel_model_id_drift")
        if panel_model.get("revision") != expected["revision"]:
            reasons.append(f"{analysis_id}_panel_revision_drift")
        panel_exact = panel_model.get("local_fingerprint", {}).get(
            "exact_snapshot_verified"
        )
        if panel_exact != expected["panel_exact_snapshot_verified"]:
            reasons.append(f"{analysis_id}_panel_exact_snapshot_verified_source_drift")

        local_dir = _safe_path(repo_root, expected["local_path"])
        if local_dir is None or not local_dir.is_dir():
            reasons.append(f"{analysis_id}_local_directory_missing")
            continue
        storage = model.get("storage", {})
        symlink_count = sum(path.is_symlink() for path in local_dir.rglob("*"))
        top_level_regular = sum(
            path.is_file() and not path.is_symlink() for path in local_dir.iterdir()
        )
        if storage.get("symlink_count") != symlink_count or symlink_count != 0:
            reasons.append(f"{analysis_id}_symlink_count_mismatch")
        if storage.get("top_level_regular_file_count") != top_level_regular:
            reasons.append(f"{analysis_id}_top_level_regular_file_count_mismatch")
        if top_level_regular != expected["top_level_regular_file_count"]:
            reasons.append(f"{analysis_id}_unexpected_top_level_regular_file_count")
        if storage.get("blob_backed_runtime_file_count") != 0:
            reasons.append(f"{analysis_id}_blob_backed_runtime_file_count_mismatch")
        if storage.get("runtime_storage_mode") != "regular_files_no_symlinks_or_blob_targets":
            reasons.append(f"{analysis_id}_runtime_storage_mode_mismatch")

        runtime = model.get("runtime_files")
        if not isinstance(runtime, dict):
            reasons.append(f"{analysis_id}_runtime_files_missing")
            continue
        if set(runtime) != set(expected["runtime_files"]):
            reasons.append(f"{analysis_id}_runtime_file_set_mismatch")
        panel_hashes = panel_model.get("local_fingerprint", {}).get(
            "local_files_sha256", {}
        )
        for name in expected["runtime_files"]:
            record = runtime.get(name)
            path = local_dir / name
            if not isinstance(record, dict):
                reasons.append(f"{analysis_id}_{name}_record_missing")
                continue
            if record.get("sha256") != panel_hashes.get(name):
                reasons.append(f"{analysis_id}_{name}_panel_sha256_mismatch")
            if record.get("storage_kind") != "regular_file":
                reasons.append(f"{analysis_id}_{name}_storage_kind_mismatch")
            if record.get("symlink_target") is not None:
                reasons.append(f"{analysis_id}_{name}_symlink_target_must_be_null")
            if not path.is_file() or path.is_symlink():
                reasons.append(f"{analysis_id}_{name}_not_regular_file")
                continue
            if record.get("bytes") != path.stat().st_size:
                reasons.append(f"{analysis_id}_{name}_size_mismatch")
            is_large = name.endswith(".safetensors")
            if (verify_large_files or not is_large) and record.get("sha256") != sha256(path):
                reasons.append(f"{analysis_id}_{name}_sha256_mismatch")

        index_path = local_dir / "model.safetensors.index.json"
        try:
            index = _load_object(index_path)
            index_shards = sorted(set(index.get("weight_map", {}).values()))
            index_tensor_bytes = index.get("metadata", {}).get("total_size")
        except (OSError, ValueError, json.JSONDecodeError):
            reasons.append(f"{analysis_id}_weight_index_unreadable")
            index_shards = []
            index_tensor_bytes = None
        present_shards = sorted(path.name for path in local_dir.glob("*.safetensors"))
        weight = model.get("weight_index", {})
        if weight.get("index_file") != "model.safetensors.index.json":
            reasons.append(f"{analysis_id}_weight_index_filename_mismatch")
        if weight.get("indexed_shards") != index_shards or index_shards != expected["shards"]:
            reasons.append(f"{analysis_id}_indexed_shards_mismatch")
        if weight.get("present_shards") != present_shards or present_shards != expected["shards"]:
            reasons.append(f"{analysis_id}_present_shards_mismatch")
        if weight.get("missing_shards") != [] or weight.get("extra_shards") != []:
            reasons.append(f"{analysis_id}_weight_shard_completeness_mismatch")
        if weight.get("index_tensor_payload_bytes") != index_tensor_bytes or index_tensor_bytes != expected["index_tensor_bytes"]:
            reasons.append(f"{analysis_id}_index_tensor_bytes_mismatch")
        actual_shard_bytes = sum((local_dir / name).stat().st_size for name in present_shards)
        if weight.get("shard_file_bytes_total") != actual_shard_bytes or actual_shard_bytes != expected["shard_file_bytes"]:
            reasons.append(f"{analysis_id}_shard_file_bytes_total_mismatch")
        if weight.get("complete_against_index") is not True:
            reasons.append(f"{analysis_id}_weight_index_completeness_not_true")

        if model.get("verification_status") != expected["status"]:
            if model.get("verification_status", {}).get("live_upstream_query_verified") is not False:
                reasons.append(f"{analysis_id}_live_upstream_query_must_be_false")
            reasons.append(f"{analysis_id}_verification_status_mismatch")
        if analysis_id == "qwen25_7b_instruct":
            evidence = model.get("upstream_identity_evidence")
            if evidence != QWEN_MIRROR_EVIDENCE:
                reasons.append("qwen_upstream_identity_evidence_mismatch")
            if isinstance(evidence, dict) and evidence.get(
                "direct_huggingface_co_verified"
            ) is not False:
                reasons.append("qwen_direct_huggingface_claim_forbidden")
            if model.get("upstream_blocker") is not None:
                reasons.append("qwen_upstream_blocker_must_be_cleared")
            if model.get("proposed_network_command_not_executed") is not None:
                reasons.append("qwen_proposed_network_command_must_be_null")
            _validate_qwen_mirror_manifest(
                qwen_mirror_manifest, runtime, local_dir, reasons
            )
        elif model.get("upstream_blocker") is not None:
            reasons.append(f"{analysis_id}_unexpected_upstream_blocker")
        if analysis_id == "phi35_mini_instruct" and model.get(
            "verification_status", {}
        ).get("full_repository_snapshot_verified") is not False:
            reasons.append("phi_full_repository_snapshot_must_not_be_claimed")

        reconciliation = model.get("captured_manifest_reconciliation", {})
        if reconciliation.get("captured_at_utc") != "2026-10-11T06:13:55.577310+00:00":
            reasons.append(f"{analysis_id}_capture_timestamp_mismatch")
        captured_model = captured_models.get(analysis_id, {})
        if reconciliation.get("provider_manifest_sha256") != captured_model.get(
            "modelscope_manifest_sha256"
        ):
            reasons.append(f"{analysis_id}_provider_manifest_sha256_mismatch")
        if reconciliation.get("full_provider_repository_match") is not False:
            reasons.append(f"{analysis_id}_full_provider_repository_match_must_be_false")
        if captured_model.get("all_modelscope_files_match") is not False:
            reasons.append(f"{analysis_id}_captured_full_provider_status_drift")
        captured_files = captured_model.get("files", {})
        for name, runtime_record in runtime.items():
            captured_record = captured_files.get(name)
            if captured_record is None:
                continue
            if (
                captured_record.get("matches") is not True
                or captured_record.get("local_sha256") != runtime_record.get("sha256")
                or captured_record.get("remote_sha256") != runtime_record.get("sha256")
                or captured_record.get("local_size") != runtime_record.get("bytes")
                or captured_record.get("remote_size") != runtime_record.get("bytes")
            ):
                reasons.append(f"{analysis_id}_{name}_captured_manifest_mismatch")
        if reconciliation.get("missing_local_remote_runtime_files") != expected[
            "missing_remote_runtime"
        ]:
            if analysis_id == "mistral7b_instruct_v03":
                reasons.append("mistral_remote_tokenizer_alias_gap_must_be_recorded")
            else:
                reasons.append(f"{analysis_id}_missing_remote_runtime_files_mismatch")
        if reconciliation.get("source_audit_local_presence_conflicts") != expected[
            "presence_conflicts"
        ]:
            if analysis_id == "mistral7b_instruct_v03":
                reasons.append("mistral_remote_tokenizer_alias_gap_must_be_recorded")
            else:
                reasons.append(f"{analysis_id}_source_presence_conflicts_mismatch")
        _validate_provenance(analysis_id, model, local_dir, repo_root, reasons)

    return list(dict.fromkeys(reasons))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument(
        "--verify-large-files",
        action="store_true",
        help="rehash every multi-gigabyte safetensors shard",
    )
    args = parser.parse_args()
    audit = _load_object(args.audit)
    reasons = validate_audit(audit, REPO_ROOT, args.verify_large_files)
    print(
        json.dumps(
            {
                "audit": str(args.audit),
                "valid": not reasons,
                "large_files_rehashed": args.verify_large_files,
                "reasons": reasons,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if not reasons else 1


if __name__ == "__main__":
    raise SystemExit(main())
