#!/usr/bin/env python3
"""Run fail-closed ACL 2027 joint scoring and pre-output extraction.

The executor is inference-only and processes exactly one frozen checkpoint per
process.  Without an externally timestamped, hash-matching authorization it
permits ``--dry-run`` and ``--preflight`` plus an explicitly acknowledged,
discovery-only ``--engineering-smoke``.  Smoke outputs are real exploratory
forward passes but are structurally non-claim-eligible and cannot write a gate
verdict.

Outputs are committed by deterministic chunks.  A chunk manifest is written
last and hashes both its behavioral JSONL and activation NPZ, so ``--resume``
never trusts a partial file.  Authorized scientific execution uses the
canonical one-prompt microbatch and never changes batch shape.  Exploratory
engineering smoke may diagnose other microbatch sizes and may retry only its
uncommitted chunk after CUDA OOM; an OOM at one prompt always fails closed
without CPU fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CONTRACT_SCHEMA = "acl2027_fresh_joint_scoring_activation_contract_v1"
AUTHORIZATION_SCHEMA = "acl2027_fresh_joint_scoring_authorization_v1"
CANDIDATE_ROLES = (
    "queried_belief",
    "reality",
    "other_agent",
    "object_distractor",
)
SPLITS = ("discovery", "validation", "locked_test")
TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_suffix_v2"
TERMINATED_TOKENIZATION_CONTRACT = (
    "joint_prompt_space_candidate_newline_suffix_v1"
)
EXTRACTION_POSITION = "final_query_token_before_any_candidate_continuation"
ACTIVATION_FAMILIES = (
    "residual_stream",
    "post_gating_mlp_intermediate",
)
AUTHORIZED_EVIDENCE_CLASS = "real_fixed_checkpoint_forward_pass"
SMOKE_EVIDENCE_CLASS = "real_data_exploratory_smoke"
AUTHORIZED_NUMERICAL_POLICY_ID = "canonical_microbatch1_bf16_joint_scoring_v1"
SMOKE_NUMERICAL_POLICY_ID = "exploratory_variable_microbatch_bf16_diagnostic_v1"
CANONICAL_AUTHORIZED_MICROBATCH_SIZE = 1


class InputValidationError(ValueError):
    """Raised when a frozen-input or execution invariant fails."""


class AuthorizationError(PermissionError):
    """Raised when real scoring is requested without complete authorization."""


class FatalOOMError(RuntimeError):
    """Raised when a chunk cannot run at microbatch size one."""


@dataclass(frozen=True)
class InputBundle:
    contract: dict[str, Any]
    design_contract: dict[str, Any]
    panel: dict[str, Any]
    corpus_decision: dict[str, Any]
    corpus_validation: dict[str, Any]
    rows: list[dict[str, Any]]
    split_rows: list[dict[str, Any]]
    paths: dict[str, Path]
    hashes: dict[str, str]


@dataclass(frozen=True)
class ModelIdentity:
    analysis_id: str
    model_id: str
    revision: str
    local_path: Path
    precision: str
    tokenizer_sha256: str
    config_sha256: str
    local_file_hashes: dict[str, str]
    checkpoint_file_fingerprint: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _resolve(root: Path, raw: Any) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else root / path


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"Could not load JSON object {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise InputValidationError(f"Expected JSON object: {path}")
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputValidationError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise InputValidationError(
                    f"Expected object at {path}:{line_number}"
                )
            rows.append(row)
    if not rows:
        raise InputValidationError(f"JSONL input is empty: {path}")
    return rows


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_bytes(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    _atomic_write_bytes(path, payload)


def atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def validate_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        raise InputValidationError("Unexpected scoring/extraction contract schema")
    scope = contract.get("scope", {})
    if scope.get("fixed_checkpoint_only") is not True:
        raise InputValidationError("Contract must freeze target checkpoints")
    for field in (
        "quantization_allowed",
        "gradient_enabled",
        "optimizer_allowed",
        "parameter_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_or_adapter_training_allowed",
        "weight_editing_allowed",
    ):
        if scope.get(field) is not False:
            raise InputValidationError(f"Contract must set scope.{field}=false")
    if scope.get("precision") != "bfloat16":
        raise InputValidationError("Only frozen bfloat16 execution is allowed")
    scoring = contract.get("scoring", {})
    if tuple(scoring.get("candidate_roles", [])) != CANDIDATE_ROLES:
        raise InputValidationError("Candidate-role contract changed")
    if scoring.get("tokenization_contract") != TOKENIZATION_CONTRACT:
        raise InputValidationError("Joint tokenization contract changed")
    if scoring.get("terminated_tokenization_contract") != TERMINATED_TOKENIZATION_CONTRACT:
        raise InputValidationError("Terminator contract changed")
    if scoring.get("model_forward_compatibility") != (
        "Pass logits_to_keep only when explicitly declared by the frozen forward signature; otherwise require full input-width logits, copy the requested tail, and reject every unexpected output width."
    ):
        raise InputValidationError("Model-forward compatibility contract changed")
    activation = contract.get("activations", {})
    if tuple(activation.get("families", [])) != ACTIVATION_FAMILIES:
        raise InputValidationError("Both frozen activation families are required")
    split = contract.get("split_and_leakage", {})
    if split.get("locked_test_may_enter_selection_or_tuning") is not False:
        raise InputValidationError("Locked test may not enter selection or tuning")
    smoke = contract.get("engineering_smoke", {})
    required_smoke = {
        "enabled": True,
        "requires_explicit_acknowledgement_flag": True,
        "requires_positive_deterministic_world_limit": True,
        "allowed_splits": ["discovery"],
        "validation_allowed": False,
        "locked_test_allowed": False,
        "fixture": False,
        "evidence_class": SMOKE_EVIDENCE_CLASS,
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "scientific_gate_pass_possible": False,
        "external_authorization_implied": False,
    }
    for field, expected in required_smoke.items():
        if field not in smoke or smoke.get(field) != expected:
            raise InputValidationError(
                f"Engineering-smoke fail-closed field changed: {field}"
            )
    execution = contract.get("execution", {})
    required_execution = {
        "microbatch_size_default": CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
        "minimum_microbatch_size": 1,
        "authorized_scientific_microbatch_size": CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
        "authorized_adaptive_oom_allowed": False,
        "authorized_numerical_policy_id": AUTHORIZED_NUMERICAL_POLICY_ID,
        "engineering_smoke_variable_microbatch_allowed": True,
        "engineering_smoke_adaptive_oom_allowed": True,
        "engineering_smoke_numerical_policy_id": SMOKE_NUMERICAL_POLICY_ID,
        "run_signature_includes_microbatch_size": True,
        "run_signature_includes_numerical_policy_id": True,
    }
    for field, expected in required_execution.items():
        if field not in execution or execution.get(field) != expected:
            raise InputValidationError(
                f"Execution numerical-policy field changed: {field}"
            )
    immutability = contract.get("immutability", {})
    required_immutability = {
        "checkpoint_files_hashed_before_load": True,
        "checkpoint_files_hashed_after_run": True,
        "parameter_metadata_and_version_fingerprint_before_after": True,
        "parameter_update_count_required": 0,
        "requires_grad_false_for_all_parameters": True,
        "torch_inference_mode_required": True,
        "output_claim_invalid_if_any_fingerprint_changes": True,
        "accelerate_meta_placeholders_allowed_for_read_only_cpu_or_disk_offload": True,
        "meta_parameter_content_identity": (
            "Complete checkpoint files are hashed before load and after execution; "
            "runtime fingerprints record parameter structure, available version counters, device map, "
            "meta coverage, and readable-parameter samples without copying meta tensors."
        ),
        "inference_tensor_version_policy": (
            "Accelerate weights materialized inside torch.inference_mode may lack version counters. "
            "The audit records tracked and untracked counts, compares only counters available on both "
            "sides, and still requires stable structural/readable-content fingerprints plus unchanged "
            "complete checkpoint-file hashes."
        ),
    }
    for field, expected in required_immutability.items():
        if immutability.get(field) != expected:
            raise InputValidationError(f"Immutability field changed: {field}")


def validate_input_bundle(contract_path: Path, repo_root: Path) -> InputBundle:
    contract = load_json(contract_path)
    validate_contract(contract)
    paths: dict[str, Path] = {"execution_contract": contract_path.resolve()}
    hashes: dict[str, str] = {"execution_contract": sha256(contract_path)}
    loaded: dict[str, Any] = {}
    for name, record in contract["inputs"].items():
        path = _resolve(repo_root, record["path"])
        expected = str(record["sha256"])
        if not _is_sha256(expected):
            raise InputValidationError(f"inputs.{name}.sha256 is invalid")
        if not path.is_file():
            raise InputValidationError(f"Missing frozen input {name}: {path}")
        observed = sha256(path)
        if observed != expected:
            raise InputValidationError(
                f"Frozen input hash mismatch for {name}: {observed} != {expected}"
            )
        paths[name] = path
        hashes[name] = observed
        suffix = path.suffix.lower()
        if suffix in {".jsonl", ".ndjson"}:
            loaded[name] = load_jsonl(path)
        elif suffix == ".json":
            loaded[name] = load_json(path)
        else:
            # Narrative protocols are immutable provenance anchors, not
            # machine-readable execution inputs.  Their bytes are hash-pinned
            # above; retaining the text avoids pretending Markdown is JSON.
            loaded[name] = path.read_text(encoding="utf-8")
    rows = loaded["corpus"]
    split_rows = loaded["split_manifest"]
    validate_corpus(contract, rows, split_rows, loaded["corpus_decision"], loaded["corpus_validation"])
    design = loaded["design_contract"]
    if design.get("scope", {}).get("inference_only") is not True:
        raise InputValidationError("Parent design is not inference-only")
    if design.get("scope", {}).get("parameter_updates_allowed") is not False:
        raise InputValidationError("Parent design permits parameter updates")
    panel = loaded["model_panel"]
    return InputBundle(
        contract=contract,
        design_contract=design,
        panel=panel,
        corpus_decision=loaded["corpus_decision"],
        corpus_validation=loaded["corpus_validation"],
        rows=rows,
        split_rows=split_rows,
        paths=paths,
        hashes=hashes,
    )


def validate_corpus(
    contract: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    split_rows: Sequence[Mapping[str, Any]],
    decision: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    corpus_contract = contract["inputs"]["corpus"]
    if len(rows) != int(corpus_contract["rows"]):
        raise InputValidationError("Fresh corpus row count changed")
    if decision.get("model_execution_performed") is not False:
        raise InputValidationError("Corpus decision unexpectedly contains model execution")
    if validation.get("decision") != "PASS":
        raise InputValidationError("Fresh corpus validation is not PASS")
    cell_ids: set[str] = set()
    by_world: Counter[str] = Counter()
    by_world_fractional_runs: dict[str, set[int]] = defaultdict(set)
    world_to_split: dict[str, str] = {}
    world_to_template: dict[str, str] = {}
    world_to_lexicon: dict[str, str] = {}
    world_to_candidate_identity: dict[str, str] = {}
    required_model_ids = set(contract["model_identity"]["required_analysis_ids"])
    for index, row in enumerate(rows):
        required = {
            "cell_id",
            "world_id",
            "split",
            "prompt",
            "prompt_sha256",
            "candidate_answers",
            "candidate_identity_sha256",
            "candidate_role_order",
            "correct_candidate_role",
            "tokenization_contract",
            "terminated_tokenization_contract",
            "tokenization_by_model",
            "factors",
            "fractional_run",
            "template_family",
            "lexicon_bank_id",
            "topology",
        }
        missing = sorted(required - set(row))
        if missing:
            raise InputValidationError(f"corpus row {index} missing fields: {missing}")
        cell = str(row["cell_id"])
        if not cell or cell in cell_ids:
            raise InputValidationError(f"Duplicate/blank cell_id: {cell!r}")
        cell_ids.add(cell)
        world = str(row["world_id"])
        split = str(row["split"])
        if split not in SPLITS:
            raise InputValidationError(f"Unknown split {split!r}")
        if hashlib.sha256(str(row["prompt"]).encode("utf-8")).hexdigest() != row[
            "prompt_sha256"
        ]:
            raise InputValidationError(f"Prompt hash mismatch for {cell}")
        candidates = row["candidate_answers"]
        if not isinstance(candidates, dict) or set(candidates) != set(CANDIDATE_ROLES):
            raise InputValidationError(f"Candidate set changed for {cell}")
        if len(set(map(str, candidates.values()))) != len(CANDIDATE_ROLES):
            raise InputValidationError(f"Candidate strings collide for {cell}")
        if canonical_sha256(candidates) != row["candidate_identity_sha256"]:
            raise InputValidationError(f"Candidate identity hash mismatch for {cell}")
        if tuple(row["candidate_role_order"]) != CANDIDATE_ROLES:
            raise InputValidationError(f"Candidate role order changed for {cell}")
        if row["correct_candidate_role"] != "queried_belief":
            raise InputValidationError(f"Correct role changed for {cell}")
        tokenization_by_model = row["tokenization_by_model"]
        if not isinstance(tokenization_by_model, dict) or set(tokenization_by_model) != required_model_ids:
            raise InputValidationError(f"Frozen model tokenization panel changed for {cell}")
        for analysis_id, token_record in tokenization_by_model.items():
            if token_record.get("prompt_prefix_stable") is not True:
                raise InputValidationError(
                    f"Frozen prompt-prefix gate failed for {cell}/{analysis_id}"
                )
            counts = token_record.get("candidate_role_plus_newline_token_counts")
            if not isinstance(counts, dict) or set(counts) != set(CANDIDATE_ROLES):
                raise InputValidationError(
                    f"Frozen terminated-candidate counts changed for {cell}/{analysis_id}"
                )
            if len({int(value) for value in counts.values()}) != 1:
                raise InputValidationError(
                    f"Frozen candidates are not token-length matched for {cell}/{analysis_id}"
                )
        if row["tokenization_contract"] != TOKENIZATION_CONTRACT:
            raise InputValidationError(f"Joint tokenization contract changed for {cell}")
        if row["terminated_tokenization_contract"] != TERMINATED_TOKENIZATION_CONTRACT:
            raise InputValidationError(f"Terminator contract changed for {cell}")
        by_world[world] += 1
        try:
            fractional_run = int(row["fractional_run"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InputValidationError(f"Invalid fractional_run for {cell}") from exc
        if fractional_run in by_world_fractional_runs[world]:
            raise InputValidationError(
                f"World {world} repeats fractional_run {fractional_run}"
            )
        by_world_fractional_runs[world].add(fractional_run)
        candidate_identity = str(row["candidate_identity_sha256"])
        if (
            world in world_to_candidate_identity
            and world_to_candidate_identity[world] != candidate_identity
        ):
            raise InputValidationError(f"World {world} changes candidate identities")
        world_to_candidate_identity[world] = candidate_identity
        for mapping, value, label in (
            (world_to_split, split, "split"),
            (world_to_template, str(row["template_family"]), "template"),
            (world_to_lexicon, str(row["lexicon_bank_id"]), "lexicon"),
        ):
            if world in mapping and mapping[world] != value:
                raise InputValidationError(f"World {world} changes {label}")
            mapping[world] = value
    expected_per_world = int(corpus_contract["factorial_rows_per_world"])
    if len(by_world) != int(corpus_contract["worlds"]):
        raise InputValidationError("Fresh corpus world count changed")
    if set(by_world.values()) != {expected_per_world}:
        raise InputValidationError("Every world must contain exactly eight rows")
    expected_fractional_runs = set(range(1, expected_per_world + 1))
    if any(runs != expected_fractional_runs for runs in by_world_fractional_runs.values()):
        raise InputValidationError(
            "Every world must contain each frozen fractional run exactly once"
        )

    split_index = {str(row["world_id"]): row for row in split_rows}
    if len(split_index) != len(split_rows) or set(split_index) != set(by_world):
        raise InputValidationError("World split manifest does not match corpus worlds")
    for world, row in split_index.items():
        if str(row["split"]) != world_to_split[world]:
            raise InputValidationError(f"Split manifest disagrees for {world}")
        if str(row["template_family"]) != world_to_template[world]:
            raise InputValidationError(f"Template manifest disagrees for {world}")
        if str(row["lexicon_bank_id"]) != world_to_lexicon[world]:
            raise InputValidationError(f"Lexicon manifest disagrees for {world}")
    observed_counts = Counter(world_to_split.values())
    expected_counts = contract["inputs"]["split_manifest"]["world_counts"]
    if dict(observed_counts) != {key: int(value) for key, value in expected_counts.items()}:
        raise InputValidationError("Split world counts changed")
    for axis in (world_to_template, world_to_lexicon):
        sets = {
            split: {value for world, value in axis.items() if world_to_split[world] == split}
            for split in SPLITS
        }
        for left_index, left in enumerate(SPLITS):
            for right in SPLITS[left_index + 1 :]:
                if sets[left] & sets[right]:
                    raise InputValidationError(
                        f"Fresh corpus is not {left}/{right} template/lexicon disjoint"
                    )


def _panel_models(panel: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    models = panel.get("models")
    if not isinstance(models, list):
        raise InputValidationError("Frozen model panel has no models list")
    by_id = {str(model.get("analysis_id")): model for model in models}
    if len(by_id) != len(models):
        raise InputValidationError("Frozen model panel has duplicate analysis_id")
    return by_id


def validate_model_identity(
    bundle: InputBundle,
    analysis_id: str,
    repo_root: Path,
    *,
    verify_all_files: bool,
) -> ModelIdentity:
    required_ids = tuple(bundle.contract["model_identity"]["required_analysis_ids"])
    if analysis_id not in required_ids:
        raise InputValidationError(f"Model {analysis_id!r} is outside the frozen panel")
    panel_models = _panel_models(bundle.panel)
    if set(panel_models) != set(required_ids):
        raise InputValidationError("Panel membership differs from execution contract")
    panel = panel_models[analysis_id]
    design_models = {
        str(model["analysis_id"]): model
        for model in bundle.design_contract["models"]["checkpoints"]
    }
    if set(design_models) != set(required_ids):
        raise InputValidationError("Design and execution model memberships differ")
    design = design_models[analysis_id]
    for field in ("model_id", "revision"):
        if str(panel[field]) != str(design[field]):
            raise InputValidationError(f"Model identity mismatch on {field}")
    if panel.get("precision") != "bfloat16" or panel.get("quantization_allowed") is not False:
        raise InputValidationError("Model must use non-quantized bfloat16")
    if panel.get("runtime_ready") is not True or panel.get("revision_resolved") is not True:
        raise InputValidationError("Frozen checkpoint is not runtime/revision ready")
    if panel.get("substitution_allowed") is not False:
        raise InputValidationError("Model substitution must be prohibited")
    fingerprint = panel.get("local_fingerprint", {})
    if fingerprint.get("local_snapshot_hash_complete") is not True:
        raise InputValidationError("Local snapshot hash manifest is incomplete")
    local_path = _resolve(repo_root, panel["local_path"])
    if not local_path.is_dir():
        raise InputValidationError(f"Frozen local model path is missing: {local_path}")
    file_hashes = {
        str(name): str(value)
        for name, value in fingerprint.get("local_files_sha256", {}).items()
    }
    if not file_hashes or any(not _is_sha256(value) for value in file_hashes.values()):
        raise InputValidationError("Frozen local file hash map is incomplete")
    for small_name, expected in (
        ("config.json", design["config_sha256"]),
        ("tokenizer.json", design["tokenizer_sha256"]),
    ):
        if file_hashes.get(small_name) != expected:
            raise InputValidationError(f"Design/panel hash mismatch for {small_name}")
    names_to_verify = sorted(file_hashes) if verify_all_files else [
        name for name in ("config.json", "tokenizer.json", "tokenizer_config.json") if name in file_hashes
    ]
    for name in names_to_verify:
        path = local_path / name
        if not path.is_file():
            raise InputValidationError(f"Frozen checkpoint file is missing: {path}")
        observed = sha256(path)
        if observed != file_hashes[name]:
            raise InputValidationError(f"Frozen checkpoint hash mismatch: {name}")
    return ModelIdentity(
        analysis_id=analysis_id,
        model_id=str(panel["model_id"]),
        revision=str(panel["revision"]),
        local_path=local_path,
        precision="bfloat16",
        tokenizer_sha256=str(design["tokenizer_sha256"]),
        config_sha256=str(design["config_sha256"]),
        local_file_hashes=file_hashes,
        checkpoint_file_fingerprint=canonical_sha256(file_hashes),
    )


def validate_authorization(
    bundle: InputBundle,
    identity: ModelIdentity,
    authorization_path: Path | None,
    requested_splits: Sequence[str],
) -> tuple[bool, list[str], dict[str, Any] | None]:
    if authorization_path is None:
        return False, ["authorization_file_missing"], None
    authorization = load_json(authorization_path)
    authorized, reasons = validate_authorization_payload(
        bundle, identity, authorization, requested_splits
    )
    return authorized, reasons, authorization


def validate_authorization_payload(
    bundle: InputBundle,
    identity: ModelIdentity,
    authorization: Mapping[str, Any],
    requested_splits: Sequence[str],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if authorization.get("schema_version") != AUTHORIZATION_SCHEMA:
        reasons.append("authorization_schema_mismatch")
    if authorization.get("status") != "externally_timestamped_execution_authorized":
        reasons.append("authorization_status_not_executable")
    if bundle.contract.get("status") != "externally_timestamped_execution_authorized":
        reasons.append("execution_contract_status_not_authorized")
    if bundle.contract.get("claim_eligible") is not True:
        reasons.append("execution_contract_claim_eligible_not_true")
    if authorization.get("fixture") is not False:
        reasons.append("authorization_fixture_not_explicitly_false")
    if authorization.get("claim_eligible") is not True:
        reasons.append("authorization_claim_eligible_not_true")
    if authorization.get("scoring_authorized") is not True:
        reasons.append("scoring_not_authorized")
    if authorization.get("activation_extraction_authorized") is not True:
        reasons.append("activation_extraction_not_authorized")
    if authorization.get("data_class") != AUTHORIZED_EVIDENCE_CLASS:
        reasons.append("authorization_data_class_mismatch")
    if authorization.get("execution_contract_sha256") != bundle.hashes["execution_contract"]:
        reasons.append("execution_contract_hash_mismatch")
    if authorization.get("design_contract_sha256") != bundle.hashes["design_contract"]:
        reasons.append("design_contract_hash_mismatch")
    if authorization.get("model_panel_sha256") != bundle.hashes["model_panel"]:
        reasons.append("model_panel_hash_mismatch")
    if authorization.get("corpus_sha256") != bundle.hashes["corpus"]:
        reasons.append("corpus_hash_mismatch")
    if authorization.get("split_manifest_sha256") != bundle.hashes["split_manifest"]:
        reasons.append("split_manifest_hash_mismatch")
    if authorization.get("model_analysis_id") != identity.analysis_id:
        reasons.append("authorized_model_mismatch")
    if authorization.get("model_revision") != identity.revision:
        reasons.append("authorized_model_revision_mismatch")
    if (
        authorization.get("checkpoint_file_fingerprint")
        != identity.checkpoint_file_fingerprint
    ):
        reasons.append("authorized_checkpoint_fingerprint_mismatch")
    expected_input_hashes = {
        name: value
        for name, value in bundle.hashes.items()
        if name != "execution_contract"
    }
    if authorization.get("input_hashes") != expected_input_hashes:
        reasons.append("authorization_complete_input_hash_map_mismatch")
    allowed_splits = set(map(str, authorization.get("authorized_splits", [])))
    if not set(requested_splits).issubset(allowed_splits):
        reasons.append("requested_split_not_authorized")
    timestamp = authorization.get("external_timestamp")
    if (
        not isinstance(timestamp, dict)
        or not str(timestamp.get("uri", "")).startswith("https://")
        or not timestamp.get("timestamp_utc")
        or not _is_sha256(timestamp.get("artifact_sha256"))
        or timestamp.get("verification_status") != "verified"
    ):
        reasons.append("external_timestamp_incomplete")
    if "locked_test" in requested_splits:
        if authorization.get("locked_test_unlock_authorized") is not True:
            reasons.append("locked_test_unlock_not_authorized")
        freeze = authorization.get("selection_freeze")
        if not isinstance(freeze, dict):
            reasons.append("locked_test_selection_freeze_missing")
        else:
            try:
                freeze_path = Path(str(freeze["path"]))
                if not freeze_path.is_absolute():
                    freeze_path = bundle.paths["execution_contract"].parents[1] / freeze_path
                if not freeze_path.is_file() or sha256(freeze_path) != freeze.get("sha256"):
                    reasons.append("locked_test_selection_freeze_hash_mismatch")
                else:
                    freeze_payload = load_json(freeze_path)
                    required_freeze = {
                        "schema_version": "acl2027_gate_ab_selection_freeze_v1",
                        "status": "frozen_before_locked_test",
                        "fixture": False,
                        "claim_eligible": True,
                        "gate_a_selection_frozen": True,
                        "gate_b_selection_frozen": True,
                        "locked_test_outcomes_accessed_before_freeze": False,
                        "execution_contract_sha256": bundle.hashes["execution_contract"],
                        "model_analysis_id": identity.analysis_id,
                    }
                    if any(
                        freeze_payload.get(field) != expected
                        for field, expected in required_freeze.items()
                    ):
                        reasons.append("locked_test_selection_freeze_incomplete")
            except (KeyError, TypeError, InputValidationError):
                reasons.append("locked_test_selection_freeze_incomplete")
    return not reasons, sorted(set(reasons))


def load_tokenizer(identity: ModelIdentity, trust_remote_code: bool = True) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        identity.local_path,
        use_fast=True,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise InputValidationError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def joint_terminated_candidate_ids(
    tokenizer: Any, prompt: str, candidate: str
) -> tuple[list[int], list[int]]:
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    joint_ids = list(
        tokenizer.encode(prompt + " " + candidate + "\n", add_special_tokens=False)
    )
    if joint_ids[: len(prompt_ids)] != prompt_ids:
        raise InputValidationError("candidate boundary retokenizes the frozen prompt")
    suffix = joint_ids[len(prompt_ids) :]
    if not suffix:
        raise InputValidationError("terminated candidate continuation is empty")
    return prompt_ids, suffix


def validate_token_boundaries(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any, analysis_id: str
) -> dict[str, Any]:
    prompt_lengths: list[int] = []
    suffix_lengths: Counter[int] = Counter()
    for row in rows:
        prompt_ids: list[int] | None = None
        lengths: set[int] = set()
        expected = row["tokenization_by_model"][analysis_id]
        for role in CANDIDATE_ROLES:
            current_prompt, suffix = joint_terminated_candidate_ids(
                tokenizer, str(row["prompt"]), str(row["candidate_answers"][role])
            )
            if prompt_ids is None:
                prompt_ids = current_prompt
            elif prompt_ids != current_prompt:
                raise InputValidationError("Prompt encoding changed across candidates")
            lengths.add(len(suffix))
            expected_role = int(expected["candidate_role_plus_newline_token_counts"][role])
            if len(suffix) != expected_role:
                raise InputValidationError(
                    f"Manifest joint count mismatch for {row['cell_id']}/{role}"
                )
        if len(lengths) != 1:
            raise InputValidationError(f"Candidate token lengths differ for {row['cell_id']}")
        if prompt_ids is None:
            raise InputValidationError("No candidates were tokenized")
        if len(prompt_ids) != int(expected["prompt_token_count"]):
            raise InputValidationError(f"Prompt token count mismatch for {row['cell_id']}")
        if expected.get("prompt_prefix_stable") is not True:
            raise InputValidationError(f"Manifest prefix gate failed for {row['cell_id']}")
        prompt_lengths.append(len(prompt_ids))
        suffix_lengths[next(iter(lengths))] += 1
    return {
        "rows": len(rows),
        "all_prompt_prefixes_exact": True,
        "all_candidate_lengths_matched_within_row": True,
        "prompt_token_count_min": min(prompt_lengths),
        "prompt_token_count_max": max(prompt_lengths),
        "terminated_candidate_token_count_histogram": {
            str(key): value for key, value in sorted(suffix_lengths.items())
        },
    }


def build_surface_frequency_tables(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any
) -> tuple[Counter[str], Counter[int]]:
    string_frequency: Counter[str] = Counter()
    token_frequency: Counter[int] = Counter()
    for row in rows:
        for role in CANDIDATE_ROLES:
            candidate = str(row["candidate_answers"][role])
            string_frequency[candidate] += 1
            _, suffix = joint_terminated_candidate_ids(tokenizer, str(row["prompt"]), candidate)
            token_frequency.update(suffix)
    return string_frequency, token_frequency


def _first_position(text: str, needle: str) -> int:
    return text.find(needle)


def surface_baseline(
    row: Mapping[str, Any],
    prompt_token_count: int,
    candidate_ids: Mapping[str, Sequence[int]],
    scores: Mapping[str, float],
    string_frequency: Mapping[str, int],
    token_frequency: Mapping[int, int],
) -> dict[str, Any]:
    prompt = str(row["prompt"])
    candidates = {role: str(row["candidate_answers"][role]) for role in CANDIDATE_ROLES}
    factors = row["factors"]
    others = [scores[role] for role in CANDIDATE_ROLES if role != "queried_belief"]
    mention_counts = {role: prompt.count(text) for role, text in candidates.items()}
    mention_positions = {role: _first_position(prompt, text) for role, text in candidates.items()}
    target = str(row["target_object"])
    belief_token_frequencies = [
        int(token_frequency[token]) for token in candidate_ids["queried_belief"]
    ]
    rewrite_family = "|".join(
        f"{name}={factors[name]}"
        for name in (
            "description_order",
            "evidence_realization",
            "provenance_realization",
            "query_relevance",
            "assertion_status",
            "task_description",
        )
    )
    baseline = {
        "pairwise_margin": scores["queried_belief"] - scores["reality"],
        "full_set_margin": scores["queried_belief"] - max(others),
        "prompt_token_count": prompt_token_count,
        "candidate_token_counts": {
            role: len(candidate_ids[role]) for role in CANDIDATE_ROLES
        },
        "candidate_string_corpus_frequencies": {
            role: int(string_frequency[candidates[role]]) for role in CANDIDATE_ROLES
        },
        "candidate_token_corpus_frequencies": {
            role: [int(token_frequency[token]) for token in candidate_ids[role]]
            for role in CANDIDATE_ROLES
        },
        "candidate_mention_counts": mention_counts,
        "candidate_first_mention_positions": mention_positions,
        "target_object_mention_count": prompt.count(target),
        "target_object_first_mention_position": _first_position(prompt, target),
        # Frozen scalar aliases make the JSONL directly usable by the Gate-A
        # surface baseline without choosing a different answer after seeing
        # outcomes.  Frequency is the mean complete-continuation token
        # frequency in this frozen corpus, including the scored terminator.
        "answer_token_length": len(candidate_ids["queried_belief"]),
        "answer_token_frequency": float(np.mean(belief_token_frequencies)),
        "mention_count": mention_counts["queried_belief"],
        "mention_position": mention_positions["queried_belief"],
        "template_family": str(row["template_family"]),
        "lexicon_bank_id": str(row["lexicon_bank_id"]),
        "lexicon_family": str(row["lexicon_bank_id"]),
        "rewrite_family": rewrite_family,
        "topology": str(row["topology"]),
        "description_order": str(factors["description_order"]),
        "evidence_order": str(factors["description_order"]),
        "evidence_realization": str(factors["evidence_realization"]),
        "provenance_realization": str(factors["provenance_realization"]),
        "query_relevance": str(factors["query_relevance"]),
        "assertion_status": str(factors["assertion_status"]),
        "task_description": str(factors["task_description"]),
    }
    return baseline


def compute_estimands(scores: Mapping[str, float], tie_tolerance: float = 0.0) -> dict[str, Any]:
    values = {role: float(scores[role]) for role in CANDIDATE_ROLES}
    if any(not math.isfinite(value) for value in values.values()):
        raise InputValidationError("Candidate scores must be finite")
    belief = values["queried_belief"]
    reality = values["reality"]
    competitors = {role: value for role, value in values.items() if role != "queried_belief"}
    maximum = max(values.values())
    winners = [role for role, value in values.items() if maximum - value <= tie_tolerance]
    winner = winners[0] if len(winners) == 1 else "TIE"
    p_value = int(belief > reality)
    f_value = int(belief > max(competitors.values()))
    return {
        "P": p_value,
        "F": f_value,
        "H": p_value * (1 - f_value),
        "W": winner,
        "V": max(competitors.values()) - belief,
    }


def model_layers(model: Any) -> Sequence[Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise InputValidationError(f"Unsupported transformer layout: {type(model).__name__}")


class ActivationCollector(AbstractContextManager["ActivationCollector"]):
    """Capture final-query residual and post-gating MLP states for all layers."""

    def __init__(self, model: Any):
        self.model = model
        self.handles: list[Any] = []
        self.enabled = False
        self.values: dict[str, np.ndarray] = {}

    def _residual_hook(self, layer_index: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            if not self.enabled:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            value = hidden[:, -1, :].detach().to(dtype=self._torch().float16).cpu().numpy()
            self.values[f"residual_stream__layer_{layer_index:03d}"] = value

        return hook

    def _mlp_hook(self, layer_index: int):
        def hook(_module: Any, inputs: Any) -> None:
            if not self.enabled:
                return
            if not inputs:
                raise InputValidationError("MLP down projection hook received no input")
            value = inputs[0][:, -1, :].detach().to(dtype=self._torch().float16).cpu().numpy()
            self.values[f"post_gating_mlp_intermediate__layer_{layer_index:03d}"] = value

        return hook

    @staticmethod
    def _torch() -> Any:
        import torch

        return torch

    def __enter__(self) -> "ActivationCollector":
        try:
            for index, block in enumerate(model_layers(self.model)):
                self.handles.append(
                    block.register_forward_hook(self._residual_hook(index))
                )
                mlp = getattr(block, "mlp", None)
                down = getattr(mlp, "down_proj", None)
                if down is None:
                    raise InputValidationError(
                        f"Layer {index} lacks a post-gating mlp.down_proj hook site"
                    )
                self.handles.append(
                    down.register_forward_pre_hook(self._mlp_hook(index))
                )
        except BaseException:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            raise
        return self

    def capture(self, input_ids: Any, attention_mask: Any) -> dict[str, np.ndarray]:
        import torch

        self.values = {}
        self.enabled = True
        try:
            with torch.inference_mode():
                if torch.is_grad_enabled():
                    raise RuntimeError("Gradient mode remained enabled inside inference_mode")
                forward_logits_tail(self.model, input_ids, attention_mask, keep=1)
        finally:
            self.enabled = False
        expected = 2 * len(model_layers(self.model))
        if len(self.values) != expected:
            raise InputValidationError(
                f"Activation hook count mismatch: {len(self.values)} != {expected}"
            )
        for name, value in self.values.items():
            if value.ndim != 2 or not np.isfinite(value).all():
                raise InputValidationError(f"Invalid captured activation {name}")
        return dict(sorted(self.values.items()))

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _input_device(model: Any) -> Any:
    embedding = model.get_input_embeddings()
    return embedding.weight.device


def _left_pad(sequences: Sequence[Sequence[int]], pad_id: int, device: Any) -> tuple[Any, Any]:
    import torch

    max_length = max(map(len, sequences))
    padded = [[pad_id] * (max_length - len(row)) + list(row) for row in sequences]
    masks = [[0] * (max_length - len(row)) + [1] * len(row) for row in sequences]
    return (
        torch.tensor(padded, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
    )


def _supports_explicit_forward_parameter(model: Any, parameter: str) -> bool:
    """Inspect the concrete model forward method without assuming HF features."""

    forward = getattr(model, "forward", None)
    if not callable(forward):
        forward = model
    if not callable(forward):
        raise InputValidationError("Loaded model has no callable forward interface")
    try:
        return parameter in inspect.signature(forward).parameters
    except (TypeError, ValueError):
        # Unknown signatures use the conservative path: request standard full
        # logits and slice locally instead of passing a possibly unsupported kwarg.
        return False


def forward_logits_tail(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    keep: int,
) -> Any:
    """Return final logits with a compatibility path for pinned custom models."""

    if keep < 1:
        raise InputValidationError("At least one final logit position is required")
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    native_slice = _supports_explicit_forward_parameter(model, "logits_to_keep")
    if native_slice:
        kwargs["logits_to_keep"] = keep
    output = model(**kwargs)
    logits = getattr(output, "logits", None)
    if logits is None or getattr(logits, "ndim", None) != 3:
        raise InputValidationError("Model forward did not return rank-3 logits")
    expected_time = keep if native_slice else input_ids.shape[1]
    if logits.shape[0] != input_ids.shape[0] or logits.shape[1] != expected_time:
        raise InputValidationError(
            "Model returned an unexpected time width for its declared logit-slicing path"
        )
    tail = logits[:, -keep:, :].contiguous()
    del output, logits
    return tail


def model_forward_compatibility(model: Any) -> dict[str, Any]:
    native_slice = _supports_explicit_forward_parameter(model, "logits_to_keep")
    return {
        "explicit_logits_to_keep_supported": native_slice,
        "logit_tail_policy": (
            "native_logits_to_keep"
            if native_slice
            else "full_sequence_width_verified_then_local_tail_copy"
        ),
    }


def score_candidate_batch(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, float]], list[dict[str, list[int]]], list[dict[str, list[float]]], list[int]]:
    import torch

    sequences: list[list[int]] = []
    per_row_ids: list[dict[str, list[int]]] = []
    prompt_counts: list[int] = []
    suffix_counts: list[int] = []
    for row in rows:
        prompt_ids: list[int] | None = None
        candidate_ids: dict[str, list[int]] = {}
        for role in CANDIDATE_ROLES:
            current_prompt, suffix = joint_terminated_candidate_ids(
                tokenizer, str(row["prompt"]), str(row["candidate_answers"][role])
            )
            if prompt_ids is None:
                prompt_ids = current_prompt
            elif prompt_ids != current_prompt:
                raise InputValidationError("Prompt tokenization changed across candidates")
            candidate_ids[role] = suffix
        counts = {len(value) for value in candidate_ids.values()}
        if len(counts) != 1:
            raise InputValidationError(f"Candidate lengths differ for {row['cell_id']}")
        if prompt_ids is None:
            raise InputValidationError("No prompt tokens were produced")
        suffix_count = next(iter(counts))
        prompt_counts.append(len(prompt_ids))
        suffix_counts.append(suffix_count)
        per_row_ids.append(candidate_ids)
        sequences.extend(prompt_ids + candidate_ids[role] for role in CANDIDATE_ROLES)
    pad_id = tokenizer.pad_token_id
    input_ids, attention_mask = _left_pad(sequences, int(pad_id), _input_device(model))
    keep = max(suffix_counts) + 1
    with torch.inference_mode():
        if torch.is_grad_enabled():
            raise RuntimeError("Gradient mode remained enabled during scoring")
        logits = forward_logits_tail(model, input_ids, attention_mask, keep=keep)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
    scores_out: list[dict[str, float]] = []
    token_scores_out: list[dict[str, list[float]]] = []
    for row_index, candidate_ids in enumerate(per_row_ids):
        scores: dict[str, float] = {}
        token_scores: dict[str, list[float]] = {}
        count = suffix_counts[row_index]
        start = keep - count - 1
        if start < 0:
            raise InputValidationError("Invalid retained-logit candidate offset")
        for role_index, role in enumerate(CANDIDATE_ROLES):
            sequence_index = row_index * len(CANDIDATE_ROLES) + role_index
            pieces = [
                float(log_probs[sequence_index, start + offset, token].item())
                for offset, token in enumerate(candidate_ids[role])
            ]
            if any(not math.isfinite(value) for value in pieces):
                raise InputValidationError("Candidate token log probability is nonfinite")
            scores[role] = float(sum(pieces))
            token_scores[role] = pieces
        scores_out.append(scores)
        token_scores_out.append(token_scores)
    return scores_out, per_row_ids, token_scores_out, prompt_counts


def capture_prompt_batch(
    model: Any,
    tokenizer: Any,
    collector: ActivationCollector,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, np.ndarray], list[int]]:
    prompts = [
        list(tokenizer.encode(str(row["prompt"]), add_special_tokens=False)) for row in rows
    ]
    if any(not prompt for prompt in prompts):
        raise InputValidationError("Prompt tokenization produced an empty sequence")
    input_ids, attention_mask = _left_pad(
        prompts, int(tokenizer.pad_token_id), _input_device(model)
    )
    activations = collector.capture(input_ids, attention_mask)
    return activations, [len(prompt) for prompt in prompts]


def parameter_runtime_fingerprint(model: Any) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for name, parameter in model.named_parameters():
        flat = parameter.detach().reshape(-1)
        sample: list[float] = []
        is_meta = bool(getattr(parameter, "is_meta", False))
        if flat.numel() and not is_meta:
            indices = sorted({0, flat.numel() // 2, flat.numel() - 1})
            sample = [float(flat[index].float().cpu().item()) for index in indices]
        version = parameter_version_value(parameter)
        records.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "numel": int(parameter.numel()),
                "dtype": str(parameter.dtype),
                "device_type": str(parameter.device.type),
                "is_meta": is_meta,
                "requires_grad": bool(parameter.requires_grad),
                "version": version,
                "version_tracking_supported": version is not None,
                "content_sampled": not is_meta,
                "sample": sample,
            }
        )
    raw_device_map = getattr(model, "hf_device_map", {})
    device_map = {
        str(name): str(device)
        for name, device in sorted(
            raw_device_map.items() if isinstance(raw_device_map, dict) else []
        )
    }
    # Accelerate can materialize offloaded weights inside torch.inference_mode().
    # Such tensors intentionally have no version counter.  Version availability
    # is therefore audited separately but excluded from the stable structural /
    # readable-content fingerprint.
    fingerprint_records = [
        {key: value for key, value in record.items() if key not in {"version", "version_tracking_supported"}}
        for record in records
    ]
    fingerprint_payload = {"parameters": fingerprint_records, "hf_device_map": device_map}
    sampled_count = sum(record["content_sampled"] for record in records)
    return {
        "parameter_count": len(records),
        "trainable_parameter_count": sum(record["requires_grad"] for record in records),
        "parameter_dtype_counts": dict(sorted(Counter(record["dtype"] for record in records).items())),
        "parameter_device_type_counts": dict(
            sorted(Counter(record["device_type"] for record in records).items())
        ),
        "meta_parameter_count": sum(record["is_meta"] for record in records),
        "content_sampled_parameter_count": sampled_count,
        "content_sample_coverage": (
            float(sampled_count / len(records)) if records else 0.0
        ),
        "hf_device_map": device_map,
        "checkpoint_files_supply_content_identity_for_meta_parameters": True,
        "version_tracked_parameter_count": sum(
            record["version_tracking_supported"] for record in records
        ),
        "version_untracked_parameter_count": sum(
            not record["version_tracking_supported"] for record in records
        ),
        "sha256": canonical_sha256(fingerprint_payload),
        "versions": {record["name"]: record["version"] for record in records},
    }


def parameter_update_count(before: Mapping[str, Any], after: Mapping[str, Any]) -> int:
    left = before.get("versions", {})
    right = after.get("versions", {})
    names = set(left) | set(right)
    return sum(
        left.get(name) is not None
        and right.get(name) is not None
        and left.get(name) != right.get(name)
        for name in names
    )


def parameter_version_value(parameter: Any) -> int | None:
    """Return a version counter, or None for inference tensors without one."""

    try:
        return int(parameter._version)
    except RuntimeError as exc:
        if "Inference tensors do not track version counter" not in str(exc):
            raise
        return None


def parameter_version_snapshot(model: Any) -> dict[str, Any]:
    versions = {
        name: parameter_version_value(parameter)
        for name, parameter in model.named_parameters()
    }
    return {
        "versions": versions,
        "version_tracked_parameter_count": sum(
            version is not None for version in versions.values()
        ),
        "version_untracked_parameter_count": sum(
            version is None for version in versions.values()
        ),
    }


def validate_loaded_model(model: Any) -> dict[str, Any]:
    """Verify that the actual loaded target remains an unquantized bf16 model."""

    import torch

    parameters = list(model.parameters())
    if not parameters:
        raise RuntimeError("Loaded target model exposes no parameters")
    if getattr(model, "is_quantized", False):
        raise RuntimeError("Quantized target models are prohibited")
    if any(parameter.requires_grad for parameter in parameters):
        raise RuntimeError("At least one target-model parameter remains trainable")
    floating = [parameter for parameter in parameters if parameter.is_floating_point()]
    observed_dtypes = Counter(str(parameter.dtype) for parameter in floating)
    if set(observed_dtypes) != {str(torch.bfloat16)}:
        raise RuntimeError(
            "Loaded target-model floating parameters are not uniformly bfloat16: "
            f"{dict(sorted(observed_dtypes.items()))}"
        )
    device_types = Counter(str(parameter.device.type) for parameter in parameters)
    meta_count = sum(bool(getattr(parameter, "is_meta", False)) for parameter in parameters)
    return {
        "is_quantized": False,
        "floating_parameter_dtype_counts": dict(sorted(observed_dtypes.items())),
        "parameter_device_type_counts": dict(sorted(device_types.items())),
        "meta_parameter_count": meta_count,
        "accelerate_dispatch_or_offload_active": meta_count > 0,
        "meta_parameter_content_identity_source": (
            "pre_and_post_complete_checkpoint_file_hashes"
            if meta_count
            else "runtime_samples_plus_pre_and_post_complete_checkpoint_file_hashes"
        ),
        "all_requires_grad_false": True,
    }


def load_model(identity: ModelIdentity, gpu_memory_fraction: float, cpu_memory_gib: int, offload: Path) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU fallback is prohibited")
    if not 0.1 <= gpu_memory_fraction <= 0.98:
        raise InputValidationError("gpu_memory_fraction must be within [0.1, 0.98]")
    free_bytes, _ = torch.cuda.mem_get_info()
    gpu_bytes = int(free_bytes * gpu_memory_fraction)
    if gpu_bytes < 2 * 1024**3:
        raise RuntimeError("Insufficient free CUDA memory for frozen model execution")
    offload.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        identity.local_path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: gpu_bytes, "cpu": int(cpu_memory_gib * 1024**3)},
        offload_folder=offload,
        local_files_only=True,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    validate_loaded_model(model)
    return model


def _is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        message = str(exc).lower()
        return isinstance(exc, torch.cuda.OutOfMemoryError) or (
            isinstance(exc, RuntimeError)
            and "cuda" in message
            and "out of memory" in message
        )
    except ImportError:
        message = str(exc).lower()
        return (
            isinstance(exc, RuntimeError)
            and "cuda" in message
            and "out of memory" in message
        )


def numerical_execution_policy(mode: str, microbatch_size: int) -> dict[str, Any]:
    """Return the frozen numerical policy and reject unlicensed batch shapes."""

    if microbatch_size < 1:
        raise InputValidationError("microbatch size must be positive")
    if mode == "authorized":
        if microbatch_size != CANONICAL_AUTHORIZED_MICROBATCH_SIZE:
            raise InputValidationError(
                "Authorized scientific execution requires canonical "
                "microbatch_size=1; noncanonical batch shapes are exploratory only"
            )
        return {
            "numerical_policy_id": AUTHORIZED_NUMERICAL_POLICY_ID,
            "microbatch_size": CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
            "adaptive_oom_allowed": False,
            "batch_shape_claim_eligible": True,
        }
    if mode == "engineering_smoke":
        return {
            "numerical_policy_id": SMOKE_NUMERICAL_POLICY_ID,
            "microbatch_size": int(microbatch_size),
            "adaptive_oom_allowed": True,
            "batch_shape_claim_eligible": False,
        }
    raise InputValidationError(f"Unknown execution mode: {mode}")


def numerical_run_signature_fields(
    mode: str, microbatch_size: int
) -> dict[str, Any]:
    policy = numerical_execution_policy(mode, microbatch_size)
    return {
        "microbatch_size": int(policy["microbatch_size"]),
        "numerical_policy_id": str(policy["numerical_policy_id"]),
        "adaptive_oom_allowed": bool(policy["adaptive_oom_allowed"]),
    }


def adaptive_microbatch(
    rows: Sequence[Mapping[str, Any]],
    initial_size: int,
    process: Any,
    clear_cache: Any,
    *,
    allow_adaptive: bool,
) -> tuple[Any, int, list[dict[str, Any]]]:
    if initial_size < 1:
        raise InputValidationError("microbatch size must be positive")
    size = initial_size
    attempts: list[dict[str, Any]] = []
    while True:
        try:
            result = process(rows, size)
            attempts.append({"microbatch_size": size, "status": "success"})
            return result, size, attempts
        except BaseException as exc:
            if not _is_cuda_oom(exc):
                raise
            attempts.append(
                {"microbatch_size": size, "status": "cuda_oom_uncommitted_chunk"}
            )
            clear_cache()
            if size == 1:
                raise FatalOOMError(
                    "CUDA OOM at microbatch size one; CPU fallback is prohibited"
                ) from exc
            if not allow_adaptive:
                raise FatalOOMError(
                    "Adaptive microbatch changes are prohibited by the active "
                    "numerical policy"
                ) from exc
            size = max(1, size // 2)


def _chunk_name(split: str, start: int, end: int) -> str:
    return f"{split}__{start:05d}_{end:05d}"


def validate_resume_chunks(
    output_dir: Path,
    selected_rows: Sequence[Mapping[str, Any]],
    chunk_size: int,
    run_signature: str,
    *,
    expected_microbatch_size: int | None = None,
    expected_numerical_policy_id: str | None = None,
    adaptive_oom_allowed: bool | None = None,
) -> set[str]:
    completed: set[str] = set()
    rows_by_split = {
        split: [row for row in selected_rows if row["split"] == split] for split in SPLITS
    }
    for split, rows in rows_by_split.items():
        for start in range(0, len(rows), chunk_size):
            end = min(start + chunk_size, len(rows))
            name = _chunk_name(split, start, end)
            manifest_path = output_dir / "chunks" / split / f"{name}.manifest.json"
            if not manifest_path.exists():
                continue
            manifest = load_json(manifest_path)
            if manifest.get("run_signature_sha256") != run_signature:
                raise InputValidationError(f"Resume run signature mismatch for {name}")
            if expected_microbatch_size is not None and manifest.get(
                "microbatch_size_requested"
            ) != expected_microbatch_size:
                raise InputValidationError(
                    f"Resume requested microbatch mismatch for {name}"
                )
            if expected_numerical_policy_id is not None and manifest.get(
                "numerical_policy_id"
            ) != expected_numerical_policy_id:
                raise InputValidationError(
                    f"Resume numerical policy mismatch for {name}"
                )
            if adaptive_oom_allowed is False:
                canonical_attempts = [
                    {
                        "microbatch_size": CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
                        "status": "success",
                    }
                ]
                if (
                    manifest.get("microbatch_size_used")
                    != CANONICAL_AUTHORIZED_MICROBATCH_SIZE
                    or manifest.get("oom_attempts") != canonical_attempts
                ):
                    raise InputValidationError(
                        f"Resume authorized batch-shape invariant failed for {name}"
                    )
            expected_ids = [str(row["cell_id"]) for row in rows[start:end]]
            if manifest.get("cell_ids") != expected_ids:
                raise InputValidationError(f"Resume row membership mismatch for {name}")
            if manifest.get("parameter_update_count") != 0:
                raise InputValidationError(
                    f"Resume chunk reports parameter updates for {name}"
                )
            for kind in ("behavioral", "activations"):
                artifact = manifest.get("artifacts", {}).get(kind, {})
                path = output_dir / str(artifact.get("path", ""))
                if not path.is_file() or sha256(path) != artifact.get("sha256"):
                    raise InputValidationError(f"Resume chunk corruption for {name}/{kind}")
            completed.add(name)
    return completed


def _process_chunk(
    model: Any,
    tokenizer: Any,
    collector: ActivationCollector,
    rows: Sequence[Mapping[str, Any]],
    microbatch_size: int,
    identity: ModelIdentity,
    execution_contract_hash: str,
    design_contract_hash: str,
    corpus_hash: str,
    string_frequency: Mapping[str, int],
    token_frequency: Mapping[int, int],
    policy: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    behavioral: list[dict[str, Any]] = []
    activation_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    activation_meta: dict[str, list[Any]] = defaultdict(list)
    for start in range(0, len(rows), microbatch_size):
        batch = rows[start : start + microbatch_size]
        activations, prompt_counts_activation = capture_prompt_batch(
            model, tokenizer, collector, batch
        )
        scores_list, ids_list, token_scores_list, prompt_counts_score = score_candidate_batch(
            model, tokenizer, batch
        )
        if prompt_counts_activation != prompt_counts_score:
            raise InputValidationError("Prompt count differs between extraction and scoring")
        for name, values in activations.items():
            activation_parts[name].append(values)
        for row, scores, candidate_ids, token_scores, prompt_count in zip(
            batch,
            scores_list,
            ids_list,
            token_scores_list,
            prompt_counts_score,
            strict=True,
        ):
            estimands = compute_estimands(
                scores, float(0.0)
            )
            baseline = surface_baseline(
                row,
                prompt_count,
                candidate_ids,
                scores,
                string_frequency,
                token_frequency,
            )
            behavioral.append(
                {
                    "cell_id": str(row["cell_id"]),
                    "stimulus_id": str(row["cell_id"]),
                    "world_id": str(row["world_id"]),
                    "split": str(row["split"]),
                    "fractional_run": int(row["fractional_run"]),
                    "model_analysis_id": identity.analysis_id,
                    "model_id": identity.model_id,
                    "model_revision": identity.revision,
                    "precision": identity.precision,
                    "prompt_sha256": str(row["prompt_sha256"]),
                    "candidate_identity_sha256": str(row["candidate_identity_sha256"]),
                    "candidate_answers": {
                        role: str(row["candidate_answers"][role])
                        for role in CANDIDATE_ROLES
                    },
                    "joint_terminated_sequence_sha256": {
                        role: hashlib.sha256(
                            (
                                str(row["prompt"])
                                + " "
                                + str(row["candidate_answers"][role])
                                + "\n"
                            ).encode("utf-8")
                        ).hexdigest()
                        for role in CANDIDATE_ROLES
                    },
                    "candidate_sequence_scores": scores,
                    "candidate_token_ids": candidate_ids,
                    "candidate_token_logprobs": token_scores,
                    **estimands,
                    "surface_baseline": baseline,
                    # Also expose frozen baseline columns flat so downstream
                    # Gate-A code cannot silently substitute a post-outcome
                    # feature definition when reading JSONL.
                    **baseline,
                    "joint_token_boundary_verified": True,
                    "query_position_verified": True,
                    "query_activation_context": "prompt_only",
                    "complete_sequence_includes_newline_terminator": True,
                    "scoring_tokenization_contract": TOKENIZATION_CONTRACT,
                    "terminated_tokenization_contract": TERMINATED_TOKENIZATION_CONTRACT,
                    "sequence_score_type": "summed_autoregressive_logprob",
                    "execution_contract_sha256": execution_contract_hash,
                    "design_contract_sha256": design_contract_hash,
                    "corpus_sha256": corpus_hash,
                    "parameter_update_count": 0,
                    "evidence_class": policy["evidence_class"],
                    "data_class": policy["evidence_class"],
                    "fixture": False,
                    "claim_eligible": bool(policy["claim_eligible"]),
                    "scientific_gate_status": policy["scientific_gate_status"],
                    "scientific_gate_verdict": None,
                    "scientific_gate_pass": False,
                }
            )
            activation_meta["stimulus_id"].append(str(row["cell_id"]))
            activation_meta["world_id"].append(str(row["world_id"]))
            activation_meta["split"].append(str(row["split"]))
            activation_meta["prompt_token_count"].append(prompt_count)
            activation_meta["prompt_sha256"].append(str(row["prompt_sha256"]))
    arrays: dict[str, np.ndarray] = {
        name: np.concatenate(parts, axis=0)
        for name, parts in sorted(activation_parts.items())
    }
    arrays.update(
        {
            "stimulus_id": np.asarray(activation_meta["stimulus_id"]),
            "metadata_json": np.asarray(
                json.dumps(
                    {
                        "schema_version": "acl2027_preoutput_activation_chunk_v1",
                        "data_class": policy["evidence_class"],
                        "evidence_class": policy["evidence_class"],
                        "fixture": False,
                        "claim_eligible": bool(policy["claim_eligible"]),
                        "scientific_gate_status": policy["scientific_gate_status"],
                        "scientific_gate_verdict": None,
                        "scientific_gate_pass": False,
                        "mock_fallback_used": False,
                        "model_analysis_id": identity.analysis_id,
                        "model_id": identity.model_id,
                        "model_revision": identity.revision,
                        "tokenizer_sha256": identity.tokenizer_sha256,
                        "precision": identity.precision,
                        "forward_dtype": identity.precision,
                        "storage_dtype": "float16",
                        "extraction_position": EXTRACTION_POSITION,
                        "activation_families": list(ACTIVATION_FAMILIES),
                        "layer_ids": [
                            f"layer_{index:03d}"
                            for index in range(len(model_layers(model)))
                        ],
                        "activation_row_count": len(rows),
                        "stimulus_ids": activation_meta["stimulus_id"],
                        "world_ids": activation_meta["world_id"],
                        "splits": activation_meta["split"],
                        "prompt_token_counts": activation_meta["prompt_token_count"],
                        "prompt_sha256": activation_meta["prompt_sha256"],
                        "prompt_manifest_sha256": corpus_hash,
                        "corpus_sha256": corpus_hash,
                        "contract_sha256": execution_contract_hash,
                        "execution_contract_sha256": execution_contract_hash,
                        "design_contract_sha256": design_contract_hash,
                        "parameter_update_count": 0,
                    },
                    sort_keys=True,
                )
            ),
        }
    )
    if len(behavioral) != len(rows):
        raise RuntimeError("Chunk output row count changed")
    return behavioral, arrays


def commit_chunk(
    output_dir: Path,
    split: str,
    start: int,
    rows: Sequence[Mapping[str, Any]],
    behavioral: Sequence[Mapping[str, Any]],
    activations: Mapping[str, np.ndarray],
    run_signature: str,
    microbatch_size: int,
    oom_attempts: Sequence[Mapping[str, Any]],
    parameter_updates: int = 0,
    *,
    requested_microbatch_size: int | None = None,
    numerical_policy_id: str = "unit_test_or_unclassified_numerical_policy",
) -> dict[str, Any]:
    end = start + len(rows)
    name = _chunk_name(split, start, end)
    chunk_dir = output_dir / "chunks" / split
    behavior_path = chunk_dir / f"{name}.behavior.jsonl"
    activation_path = chunk_dir / f"{name}.activations.npz"
    manifest_path = chunk_dir / f"{name}.manifest.json"
    atomic_write_jsonl(behavior_path, behavioral)
    atomic_write_npz(activation_path, activations)
    manifest = {
        "schema_version": "acl2027_joint_scoring_chunk_manifest_v1",
        "chunk_id": name,
        "split": split,
        "start": start,
        "end": end,
        "row_count": len(rows),
        "cell_ids": [str(row["cell_id"]) for row in rows],
        "run_signature_sha256": run_signature,
        "microbatch_size_requested": (
            microbatch_size
            if requested_microbatch_size is None
            else int(requested_microbatch_size)
        ),
        "microbatch_size_used": microbatch_size,
        "numerical_policy_id": numerical_policy_id,
        "oom_attempts": list(oom_attempts),
        "parameter_update_count": int(parameter_updates),
        "evidence_class": (
            str(behavioral[0].get("evidence_class"))
            if behavioral and behavioral[0].get("evidence_class")
            else "unit_test_or_unclassified_nonclaim_chunk"
        ),
        "fixture": bool(behavioral[0].get("fixture", True)) if behavioral else True,
        "artifacts": {
            "behavioral": {
                "path": str(behavior_path.relative_to(output_dir)),
                "sha256": sha256(behavior_path),
            },
            "activations": {
                "path": str(activation_path.relative_to(output_dir)),
                "sha256": sha256(activation_path),
            },
        },
        "claim_eligible": False,
        "scientific_gate_status": "not_evaluated_chunk_artifact",
        "scientific_gate_verdict": None,
        "scientific_gate_pass": False,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def validate_behavioral_outputs(
    rows: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> None:
    required = set(contract["outputs"]["required_behavioral_fields"])
    required_surface = set(contract["surface_baseline"]["required_fields"])
    seen: set[str] = set()
    for index, row in enumerate(rows):
        missing = sorted(required - set(row))
        if missing:
            raise InputValidationError(
                f"Behavioral output row {index} missing fields: {missing}"
            )
        stimulus = str(row["stimulus_id"])
        if not stimulus or stimulus in seen or stimulus != str(row["cell_id"]):
            raise InputValidationError("Behavioral stimulus_id integrity failed")
        seen.add(stimulus)
        if set(row["candidate_sequence_scores"]) != set(CANDIDATE_ROLES):
            raise InputValidationError("Behavioral candidate score roles changed")
        if set(row["candidate_token_ids"]) != set(CANDIDATE_ROLES):
            raise InputValidationError("Behavioral candidate token roles changed")
        if set(row["candidate_token_logprobs"]) != set(CANDIDATE_ROLES):
            raise InputValidationError("Behavioral token-logprob roles changed")
        if int(row["H"]) != int(row["P"]) * (1 - int(row["F"])):
            raise InputValidationError("Behavioral H is inconsistent with P/F")
        surface = row.get("surface_baseline")
        if not isinstance(surface, dict) or not required_surface.issubset(surface):
            raise InputValidationError("Behavioral surface baseline is incomplete")
        if row.get("fixture") is not False:
            raise InputValidationError("Real execution row must explicitly set fixture=false")
        if row.get("claim_eligible") is not bool(policy["claim_eligible"]):
            raise InputValidationError("Behavioral claim eligibility differs from policy")
        if row.get("scientific_gate_verdict") is not None:
            raise InputValidationError("Orchestrator may not write a scientific gate verdict")


def validate_activation_outputs(
    arrays: Mapping[str, np.ndarray],
    expected_rows: Sequence[Mapping[str, Any]],
    expected_layers: int,
    policy: Mapping[str, Any],
) -> None:
    expected_activation_keys = {
        f"{family}__layer_{layer:03d}"
        for family in ACTIVATION_FAMILIES
        for layer in range(expected_layers)
    }
    if set(arrays) != expected_activation_keys | {"stimulus_id", "metadata_json"}:
        raise InputValidationError("Activation archive key set changed")
    expected_ids = [str(row["cell_id"]) for row in expected_rows]
    observed_ids = [str(value) for value in arrays["stimulus_id"].tolist()]
    if observed_ids != expected_ids or len(observed_ids) != len(set(observed_ids)):
        raise InputValidationError("Activation stimulus order/membership changed")
    for name in expected_activation_keys:
        value = arrays[name]
        if value.ndim != 2 or value.shape[0] != len(expected_rows):
            raise InputValidationError(f"Activation matrix shape changed: {name}")
        if value.dtype != np.float16 or not np.isfinite(value).all():
            raise InputValidationError(f"Activation matrix dtype/value invalid: {name}")
    raw_metadata = arrays["metadata_json"]
    if raw_metadata.ndim != 0:
        raise InputValidationError("Activation metadata_json must be scalar")
    metadata = json.loads(str(raw_metadata.item()))
    if metadata.get("evidence_class") != policy["evidence_class"]:
        raise InputValidationError("Activation evidence class differs from policy")
    if metadata.get("fixture") is not False:
        raise InputValidationError("Activation fixture flag must be false")
    if metadata.get("claim_eligible") is not bool(policy["claim_eligible"]):
        raise InputValidationError("Activation claim eligibility differs from policy")
    if metadata.get("scientific_gate_verdict") is not None:
        raise InputValidationError("Activation archive may not contain a gate verdict")
    if metadata.get("stimulus_ids") != expected_ids:
        raise InputValidationError("Activation metadata stimulus IDs changed")


def assemble_outputs(
    output_dir: Path,
    selected_splits: Sequence[str],
    expected_rows: Mapping[str, int],
    run_signature: str,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    activation_index: list[dict[str, Any]] = []
    for split in selected_splits:
        manifests = sorted((output_dir / "chunks" / split).glob("*.manifest.json"))
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for path in manifests:
            manifest = load_json(path)
            if manifest.get("run_signature_sha256") != run_signature:
                raise InputValidationError("Chunk run signature changed during assembly")
            behavior = output_dir / manifest["artifacts"]["behavioral"]["path"]
            activation = output_dir / manifest["artifacts"]["activations"]["path"]
            if sha256(behavior) != manifest["artifacts"]["behavioral"]["sha256"]:
                raise InputValidationError("Behavioral chunk hash changed during assembly")
            if sha256(activation) != manifest["artifacts"]["activations"]["sha256"]:
                raise InputValidationError("Activation chunk hash changed during assembly")
            chunk_rows = load_jsonl(behavior)
            for row in chunk_rows:
                cell = str(row["cell_id"])
                if cell in seen:
                    raise InputValidationError(f"Duplicate assembled cell_id {cell}")
                seen.add(cell)
            rows.extend(chunk_rows)
            activation_index.append(
                {
                    "split": split,
                    "chunk_id": manifest["chunk_id"],
                    "row_count": manifest["row_count"],
                    "path": manifest["artifacts"]["activations"]["path"],
                    "sha256": manifest["artifacts"]["activations"]["sha256"],
                }
            )
        if len(rows) != expected_rows[split]:
            raise InputValidationError(
                f"Assembled {split} row count {len(rows)} != {expected_rows[split]}"
            )
        path = output_dir / "final" / f"behavioral_{split}.jsonl"
        atomic_write_jsonl(path, rows)
        outputs[f"behavioral_{split}"] = {
            "path": str(path.relative_to(output_dir)),
            "sha256": sha256(path),
            "rows": len(rows),
        }
    index_path = output_dir / "final" / "activation_index.json"
    atomic_write_json(
        index_path,
        {
            "schema_version": "acl2027_activation_index_v1",
            "run_signature_sha256": run_signature,
            "chunks": activation_index,
            "evidence_class": policy["evidence_class"],
            "fixture": False,
            "claim_eligible": bool(policy["claim_eligible"]),
            "scientific_gate_status": policy["scientific_gate_status"],
            "scientific_gate_verdict": None,
            "scientific_gate_pass": False,
            "locked_test_used_for_selection_or_tuning": False,
        },
    )
    outputs["activation_index"] = {
        "path": str(index_path.relative_to(output_dir)),
        "sha256": sha256(index_path),
        "chunks": len(activation_index),
    }
    return outputs


def _runtime_versions() -> dict[str, Any]:
    import torch
    import transformers

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": device,
    }


def _selected_splits(raw: str) -> list[str]:
    values = [value.strip() for value in raw.split(",") if value.strip()]
    if not values or len(values) != len(set(values)) or not set(values).issubset(SPLITS):
        raise InputValidationError(f"Invalid --splits value: {raw}")
    return [split for split in SPLITS if split in values]


def execution_policy(mode: str) -> dict[str, Any]:
    if mode == "authorized":
        return {
            "execution_mode": mode,
            "evidence_class": AUTHORIZED_EVIDENCE_CLASS,
            "fixture": False,
            "claim_eligible": True,
            "scientific_gate_status": "not_evaluated_by_orchestrator",
            "scientific_gate_verdict": None,
            "scientific_gate_pass": False,
        }
    if mode == "engineering_smoke":
        return {
            "execution_mode": mode,
            "evidence_class": SMOKE_EVIDENCE_CLASS,
            "fixture": False,
            "claim_eligible": False,
            "scientific_gate_status": "not_evaluated_exploratory_smoke",
            "scientific_gate_verdict": None,
            "scientific_gate_pass": False,
        }
    raise InputValidationError(f"Unknown execution mode: {mode}")


def validate_engineering_smoke_request(
    splits: Sequence[str], world_limit: int | None, acknowledged: bool
) -> None:
    if list(splits) != ["discovery"]:
        raise AuthorizationError(
            "Engineering smoke is restricted to split=discovery; validation and "
            "locked_test are prohibited"
        )
    if not acknowledged:
        raise AuthorizationError(
            "Engineering smoke requires --acknowledge-exploratory-smoke"
        )
    if world_limit is None or world_limit < 1:
        raise InputValidationError(
            "Engineering smoke requires a positive deterministic --world-limit"
        )


def validate_engineering_smoke_acknowledgement(
    acknowledgement: Mapping[str, Any], world_limit: int | None
) -> None:
    required = {
        "authorization_mode": "explicit_exploratory_engineering_smoke_only",
        "external_scientific_authorization_used": False,
        "acknowledgement_flag_present": True,
        "evidence_class": SMOKE_EVIDENCE_CLASS,
        "fixture": False,
        "claim_eligible": False,
        "selected_splits": ["discovery"],
        "world_limit": world_limit,
    }
    if any(acknowledgement.get(key) != value for key, value in required.items()):
        raise AuthorizationError(
            "Engineering-smoke acknowledgement payload is incomplete or claim-bearing"
        )


def select_execution_rows(
    rows: Sequence[Mapping[str, Any]],
    splits: Sequence[str],
    world_limit: int | None,
) -> tuple[list[Mapping[str, Any]], list[str]]:
    selected = [row for row in rows if str(row["split"]) in splits]
    if world_limit is None:
        worlds = sorted({str(row["world_id"]) for row in selected})
        return selected, worlds
    if list(splits) != ["discovery"]:
        raise InputValidationError("world_limit is licensed only for discovery smoke")
    worlds = sorted({str(row["world_id"]) for row in selected})
    if world_limit > len(worlds):
        raise InputValidationError(
            f"world_limit {world_limit} exceeds {len(worlds)} discovery worlds"
        )
    selected_worlds = worlds[:world_limit]
    selected_set = set(selected_worlds)
    limited = [row for row in selected if str(row["world_id"]) in selected_set]
    if len(limited) != world_limit * 8:
        raise InputValidationError(
            "Deterministic smoke selection did not preserve all eight rows per world"
        )
    return limited, selected_worlds


def dry_run_report(
    bundle: InputBundle,
    identity: ModelIdentity,
    splits: Sequence[str],
    output_dir: Path,
) -> dict[str, Any]:
    rows = [row for row in bundle.rows if row["split"] in splits]
    by_split = Counter(str(row["split"]) for row in rows)
    return {
        "schema_version": "acl2027_joint_scoring_dry_run_v1",
        "mode": "dry_run",
        "model_analysis_id": identity.analysis_id,
        "model_id": identity.model_id,
        "model_revision": identity.revision,
        "precision": identity.precision,
        "selected_splits": list(splits),
        "row_counts": dict(by_split),
        "world_counts": {
            split: len({row["world_id"] for row in rows if row["split"] == split})
            for split in splits
        },
        "input_hashes": bundle.hashes,
        "output_dir": str(output_dir),
        "model_loaded": False,
        "model_execution_performed": False,
        "claim_eligible": False,
        "scientific_gate_pass": False,
        "authorization_boundary": "Dry-run does not authorize scoring or activation extraction.",
    }


def preflight_report(
    bundle: InputBundle,
    identity: ModelIdentity,
    tokenizer: Any,
    splits: Sequence[str],
) -> dict[str, Any]:
    selected = [row for row in bundle.rows if row["split"] in splits]
    boundary = validate_token_boundaries(selected, tokenizer, identity.analysis_id)
    string_frequency, token_frequency = build_surface_frequency_tables(bundle.rows, tokenizer)
    return {
        "schema_version": "acl2027_joint_scoring_preflight_v1",
        "mode": "preflight",
        "model_analysis_id": identity.analysis_id,
        "model_id": identity.model_id,
        "model_revision": identity.revision,
        "precision": identity.precision,
        "selected_splits": list(splits),
        "input_hashes": bundle.hashes,
        "checkpoint_file_fingerprint": identity.checkpoint_file_fingerprint,
        "token_boundary_audit": boundary,
        "surface_frequency_audit": {
            "unique_candidate_strings": len(string_frequency),
            "unique_candidate_token_ids": len(token_frequency),
        },
        "model_loaded": False,
        "model_execution_performed": False,
        "claim_eligible": False,
        "scientific_gate_pass": False,
        "authorization_boundary": "Preflight validates identities and token boundaries only.",
    }


def execute(
    bundle: InputBundle,
    identity: ModelIdentity,
    authorization: Mapping[str, Any],
    splits: Sequence[str],
    output_dir: Path,
    chunk_size: int,
    microbatch_size: int,
    gpu_memory_fraction: float,
    cpu_memory_gib: int,
    resume: bool,
    execution_mode: str = "authorized",
    world_limit: int | None = None,
) -> dict[str, Any]:
    import torch

    if chunk_size < 1 or microbatch_size < 1:
        raise InputValidationError("chunk and microbatch sizes must be positive")
    policy = execution_policy(execution_mode)
    numerical_policy = numerical_execution_policy(
        execution_mode, microbatch_size
    )
    if execution_mode == "engineering_smoke" and list(splits) != ["discovery"]:
        raise AuthorizationError("Engineering smoke cannot execute non-discovery data")
    if execution_mode == "engineering_smoke":
        validate_engineering_smoke_acknowledgement(authorization, world_limit)
    if execution_mode == "authorized" and world_limit is not None:
        raise InputValidationError("world_limit is prohibited for authorized execution")
    if execution_mode == "authorized":
        authorized, reasons = validate_authorization_payload(
            bundle, identity, authorization, splits
        )
        if not authorized:
            raise AuthorizationError(
                "execute() received an unvalidated scientific authorization: "
                f"{reasons}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(identity)
    selected_rows, selected_world_ids = select_execution_rows(
        bundle.rows, splits, world_limit
    )
    validate_token_boundaries(selected_rows, tokenizer, identity.analysis_id)
    string_frequency, token_frequency = build_surface_frequency_tables(bundle.rows, tokenizer)
    run_signature_payload = {
        "execution_contract_sha256": bundle.hashes["execution_contract"],
        "design_contract_sha256": bundle.hashes["design_contract"],
        "corpus_sha256": bundle.hashes["corpus"],
        "split_manifest_sha256": bundle.hashes["split_manifest"],
        "model_analysis_id": identity.analysis_id,
        "model_revision": identity.revision,
        "precision": identity.precision,
        "splits": list(splits),
        "execution_mode": execution_mode,
        "evidence_class": policy["evidence_class"],
        "world_limit": world_limit,
        "selected_world_ids": selected_world_ids,
        "chunk_size": chunk_size,
        **numerical_run_signature_fields(execution_mode, microbatch_size),
        "activation_families": list(ACTIVATION_FAMILIES),
    }
    run_signature = canonical_sha256(run_signature_payload)
    state_path = output_dir / "run_state.json"
    if resume and state_path.is_file():
        prior_state = load_json(state_path)
        if str(prior_state.get("status", "")).startswith("invalid_"):
            raise InputValidationError(
                "Resume refused because the prior run was invalidated: "
                f"{prior_state.get('status')}"
            )
    completed = (
        validate_resume_chunks(
            output_dir,
            selected_rows,
            chunk_size,
            run_signature,
            expected_microbatch_size=int(numerical_policy["microbatch_size"]),
            expected_numerical_policy_id=str(
                numerical_policy["numerical_policy_id"]
            ),
            adaptive_oom_allowed=bool(
                numerical_policy["adaptive_oom_allowed"]
            ),
        )
        if resume
        else set()
    )
    if not resume and (output_dir / "chunks").exists():
        raise InputValidationError(
            "Output contains chunks; use --resume or a fresh output directory"
        )

    pre_file_fingerprint = canonical_sha256(
        {name: sha256(identity.local_path / name) for name in sorted(identity.local_file_hashes)}
    )
    if pre_file_fingerprint != identity.checkpoint_file_fingerprint:
        raise RuntimeError("Checkpoint file fingerprint changed before execution")
    model = load_model(
        identity,
        gpu_memory_fraction,
        cpu_memory_gib,
        output_dir / "offload",
    )
    forward_compatibility = model_forward_compatibility(model)
    loaded_model_audit = validate_loaded_model(model)
    pre_parameter = parameter_runtime_fingerprint(model)
    if pre_parameter["trainable_parameter_count"] != 0:
        raise RuntimeError("Target model exposes trainable parameters")
    chunk_manifests: list[dict[str, Any]] = []
    try:
        with ActivationCollector(model) as collector:
            for split in splits:
                split_rows = [row for row in selected_rows if row["split"] == split]
                for start in range(0, len(split_rows), chunk_size):
                    end = min(start + chunk_size, len(split_rows))
                    name = _chunk_name(split, start, end)
                    if name in completed:
                        chunk_manifests.append(
                            load_json(
                                output_dir / "chunks" / split / f"{name}.manifest.json"
                            )
                        )
                        continue
                    rows = split_rows[start:end]

                    def process(current_rows: Sequence[Mapping[str, Any]], size: int) -> Any:
                        return _process_chunk(
                            model,
                            tokenizer,
                            collector,
                            current_rows,
                            size,
                            identity,
                            bundle.hashes["execution_contract"],
                            bundle.hashes["design_contract"],
                            bundle.hashes["corpus"],
                            string_frequency,
                            token_frequency,
                            policy,
                        )

                    def clear_cache() -> None:
                        torch.cuda.empty_cache()

                    chunk_pre_versions = parameter_version_snapshot(model)
                    (behavioral, activations), used, attempts = adaptive_microbatch(
                        rows,
                        microbatch_size,
                        process,
                        clear_cache,
                        allow_adaptive=bool(
                            numerical_policy["adaptive_oom_allowed"]
                        ),
                    )
                    if execution_mode == "authorized" and (
                        used != CANONICAL_AUTHORIZED_MICROBATCH_SIZE
                        or attempts
                        != [
                            {
                                "microbatch_size": CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
                                "status": "success",
                            }
                        ]
                    ):
                        atomic_write_json(
                            state_path,
                            {
                                "status": "invalid_authorized_batch_shape_change",
                                "run_signature_sha256": run_signature,
                                "numerical_policy_id": numerical_policy[
                                    "numerical_policy_id"
                                ],
                                "claim_eligible": False,
                                "scientific_gate_verdict": None,
                                "scientific_gate_pass": False,
                            },
                        )
                        raise RuntimeError(
                            "Authorized execution changed the canonical microbatch shape"
                        )
                    chunk_post_versions = parameter_version_snapshot(model)
                    chunk_updates = parameter_update_count(
                        chunk_pre_versions, chunk_post_versions
                    )
                    if chunk_updates != 0:
                        atomic_write_json(
                            state_path,
                            {
                                "status": "invalid_parameter_version_change_inside_chunk",
                                "run_signature_sha256": run_signature,
                                "parameter_update_count": chunk_updates,
                                "claim_eligible": False,
                                "scientific_gate_verdict": None,
                                "scientific_gate_pass": False,
                            },
                        )
                        raise RuntimeError(
                            "Target-model parameter versions changed inside an uncommitted chunk"
                        )
                    validate_behavioral_outputs(
                        behavioral, bundle.contract, policy
                    )
                    validate_activation_outputs(
                        activations, rows, len(model_layers(model)), policy
                    )
                    manifest = commit_chunk(
                        output_dir,
                        split,
                        start,
                        rows,
                        behavioral,
                        activations,
                        run_signature,
                        used,
                        attempts,
                        chunk_updates,
                        requested_microbatch_size=microbatch_size,
                        numerical_policy_id=str(
                            numerical_policy["numerical_policy_id"]
                        ),
                    )
                    chunk_manifests.append(manifest)
    except FatalOOMError as exc:
        atomic_write_json(
            state_path,
            {
                "status": "failed_cuda_oom_at_microbatch_one",
                "error": str(exc),
                "run_signature_sha256": run_signature,
                "claim_eligible": False,
                "evidence_class": policy["evidence_class"],
                "scientific_gate_pass": False,
                "cpu_fallback_used": False,
            },
        )
        raise

    post_parameter = parameter_runtime_fingerprint(model)
    updates = parameter_update_count(pre_parameter, post_parameter)
    post_file_fingerprint = canonical_sha256(
        {name: sha256(identity.local_path / name) for name in sorted(identity.local_file_hashes)}
    )
    if updates != 0 or pre_parameter["sha256"] != post_parameter["sha256"]:
        atomic_write_json(
            state_path,
            {
                "status": "invalid_in_memory_weight_fingerprint_change",
                "run_signature_sha256": run_signature,
                "parameter_update_count": updates,
                "claim_eligible": False,
                "scientific_gate_verdict": None,
                "scientific_gate_pass": False,
            },
        )
        raise RuntimeError("In-memory target-model parameter fingerprint changed")
    if pre_file_fingerprint != post_file_fingerprint:
        atomic_write_json(
            state_path,
            {
                "status": "invalid_checkpoint_file_fingerprint_change",
                "run_signature_sha256": run_signature,
                "parameter_update_count": updates,
                "claim_eligible": False,
                "scientific_gate_verdict": None,
                "scientific_gate_pass": False,
            },
        )
        raise RuntimeError("Checkpoint file fingerprint changed during execution")
    expected_rows = Counter(str(row["split"]) for row in selected_rows)
    outputs = assemble_outputs(
        output_dir, splits, expected_rows, run_signature, policy
    )
    manifest = {
        "schema_version": "acl2027_joint_scoring_activation_run_manifest_v1",
        "status": "complete",
        "claim_eligible": bool(policy["claim_eligible"]),
        "fixture": False,
        "execution_mode": execution_mode,
        "evidence_class": policy["evidence_class"],
        "scientific_gate_pass": False,
        "scientific_gate_status": policy["scientific_gate_status"],
        "scientific_gate_verdict": None,
        "scientific_gate_status_written_by_orchestrator": False,
        "authorization": dict(authorization),
        "run_signature_sha256": run_signature,
        "run_signature": run_signature_payload,
        "model": {
            "analysis_id": identity.analysis_id,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "local_path": str(identity.local_path),
            "precision": identity.precision,
            "quantization_used": False,
            "substitution_used": False,
            "runtime_precision_audit": loaded_model_audit,
            "forward_compatibility": forward_compatibility,
        },
        "input_hashes": bundle.hashes,
        "runtime": _runtime_versions(),
        "numerical_policy": numerical_policy,
        "no_grad_or_inference_mode": True,
        "pre_run_weight_fingerprint": {
            "checkpoint_files": pre_file_fingerprint,
            "runtime_parameters": pre_parameter["sha256"],
        },
        "post_run_weight_fingerprint": {
            "checkpoint_files": post_file_fingerprint,
            "runtime_parameters": post_parameter["sha256"],
        },
        "parameter_update_count": updates,
        "target_model_training_performed": False,
        "optimizer_steps": 0,
        "selected_splits": list(splits),
        "world_limit": world_limit,
        "selected_world_ids": selected_world_ids,
        "locked_test_used_for_selection_or_tuning": False,
        "selection_freeze": authorization.get("selection_freeze"),
        "chunk_count": len(chunk_manifests),
        "outputs": outputs,
    }
    manifest_path = output_dir / "final" / "run_manifest.json"
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(
        state_path,
        {
            "status": "complete",
            "run_manifest_path": str(manifest_path.relative_to(output_dir)),
            "run_manifest_sha256": sha256(manifest_path),
            "run_signature_sha256": run_signature,
            "parameter_update_count": 0,
            "claim_eligible": bool(policy["claim_eligible"]),
            "fixture": False,
            "execution_mode": execution_mode,
            "evidence_class": policy["evidence_class"],
            "scientific_gate_status": policy["scientific_gate_status"],
            "scientific_gate_verdict": None,
            "scientific_gate_pass": False,
        },
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "acl2027_workspace/fresh_joint_scoring_activation_contract_20261120.json"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-analysis-id", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument(
        "--splits", default="discovery,validation,locked_test"
    )
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=CANONICAL_AUTHORIZED_MICROBATCH_SIZE,
        help=(
            "Authorized execution is fixed at 1. Engineering smoke may use other "
            "positive values for batch-shape diagnosis."
        ),
    )
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.86)
    parser.add_argument("--cpu-memory-gib", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--world-limit", type=int)
    parser.add_argument("--acknowledge-exploratory-smoke", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    contract_path = _resolve(repo_root, args.contract)
    bundle = validate_input_bundle(contract_path, repo_root)
    splits = _selected_splits(args.splits)
    # Dry-run and the initial execute authorization check hash only immutable
    # metadata/tokenizer files.  A real authorized run revalidates every
    # checkpoint shard before loading; an unauthorized request is rejected
    # without spending minutes hashing tens of gigabytes.
    if not args.engineering_smoke and (
        args.world_limit is not None or args.acknowledge_exploratory_smoke
    ):
        raise InputValidationError(
            "--world-limit and --acknowledge-exploratory-smoke are licensed only "
            "with --engineering-smoke"
        )
    if args.engineering_smoke:
        validate_engineering_smoke_request(
            splits, args.world_limit, args.acknowledge_exploratory_smoke
        )
        if args.authorization is not None:
            raise InputValidationError(
                "Engineering smoke does not consume or imply scientific authorization"
            )
    verify_all_model_files = bool(args.preflight or args.engineering_smoke)
    identity = validate_model_identity(
        bundle,
        args.model_analysis_id,
        repo_root,
        verify_all_files=verify_all_model_files,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        report = dry_run_report(bundle, identity, splits, args.output_dir)
        path = args.output_dir / "dry_run.json"
        atomic_write_json(path, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.preflight:
        tokenizer = load_tokenizer(identity)
        report = preflight_report(bundle, identity, tokenizer, splits)
        path = args.output_dir / "preflight.json"
        atomic_write_json(path, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.engineering_smoke:
        numerical_execution_policy(
            "engineering_smoke", args.microbatch_size
        )
        smoke_acknowledgement = {
            "authorization_mode": "explicit_exploratory_engineering_smoke_only",
            "external_scientific_authorization_used": False,
            "acknowledgement_flag_present": True,
            "evidence_class": SMOKE_EVIDENCE_CLASS,
            "fixture": False,
            "claim_eligible": False,
            "selected_splits": ["discovery"],
            "world_limit": args.world_limit,
        }
        report = execute(
            bundle,
            identity,
            smoke_acknowledgement,
            splits,
            args.output_dir,
            args.chunk_size,
            args.microbatch_size,
            args.gpu_memory_fraction,
            args.cpu_memory_gib,
            args.resume,
            execution_mode="engineering_smoke",
            world_limit=args.world_limit,
        )
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "execution_mode": "engineering_smoke",
                    "evidence_class": SMOKE_EVIDENCE_CLASS,
                    "claim_eligible": False,
                    "scientific_gate_status": report["scientific_gate_status"],
                    "model_analysis_id": identity.analysis_id,
                    "selected_splits": splits,
                    "world_limit": args.world_limit,
                    "parameter_update_count": report["parameter_update_count"],
                },
                indent=2,
            )
        )
        return 0

    # Reject noncanonical scientific batch shapes before checking or consuming
    # an external authorization.  Dry-run/preflight remain batch-free.
    numerical_execution_policy("authorized", args.microbatch_size)
    authorized, reasons, authorization = validate_authorization(
        bundle, identity, args.authorization, splits
    )
    if not authorized or authorization is None:
        raise AuthorizationError(
            "Real scoring/extraction refused. Use --dry-run/--preflight or supply "
            f"a complete external authorization. Reasons: {reasons}"
        )
    identity = validate_model_identity(
        bundle,
        args.model_analysis_id,
        repo_root,
        verify_all_files=True,
    )
    report = execute(
        bundle,
        identity,
        authorization,
        splits,
        args.output_dir,
        args.chunk_size,
        args.microbatch_size,
        args.gpu_memory_fraction,
        args.cpu_memory_gib,
        args.resume,
        execution_mode="authorized",
        world_limit=None,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "model_analysis_id": identity.analysis_id,
                "selected_splits": splits,
                "parameter_update_count": report["parameter_update_count"],
                "scientific_gate_pass": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
