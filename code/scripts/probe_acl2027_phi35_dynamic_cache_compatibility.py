#!/usr/bin/env python3
"""Probe frozen Phi-3.5 custom-code compatibility with Transformers DynamicCache.

This is a discovery-only, non-claim engineering probe.  It never patches
Transformers globally and it never changes the model snapshot or weights.  The
only compatibility object is an explicitly supplied, snapshot-scoped
``DynamicCache`` subclass that restores the three legacy API members used by
the frozen Phi custom modeling file.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from transformers import DynamicCache


SCHEMA_VERSION = "acl2027_phi35_dynamic_cache_compatibility_probe_contract_v1"
RUN_SCHEMA_VERSION = "acl2027_phi35_dynamic_cache_compatibility_probe_run_v1"
PREFLIGHT_SCHEMA_VERSION = "acl2027_phi35_dynamic_cache_compatibility_preflight_v1"
ANALYSIS_ID = "phi35_mini_instruct"
MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
REVISION = "2fe192450127e6a83f7441aef6e3ca586c338b77"
MODELING_SHA256 = "e737b46584be3ee907165eab54d8b18a18214acca4392a3ac9cbf37dbf9d3302"
LEGACY_API_NAMES = ("seen_tokens", "get_max_length", "get_usable_length")
CURRENT_API_NAMES = ("get_seq_length", "get_max_cache_shape", "update")
EXPECTED_NATIVE_ERROR = re.compile(
    r"^'DynamicCache' object has no attribute "
    r"'(?P<attribute>seen_tokens|get_max_length|get_usable_length)'$"
)


class CompatibilityProbeError(ValueError):
    """Raised when a compatibility-probe invariant fails closed."""


@dataclass(frozen=True)
class FrozenPhiIdentity:
    analysis_id: str
    model_id: str
    revision: str
    local_path: Path
    local_file_hashes: dict[str, str]
    checkpoint_file_fingerprint: str


@dataclass(frozen=True)
class ProbeInputs:
    contract: dict[str, Any]
    contract_path: Path
    input_paths: dict[str, Path]
    input_hashes: dict[str, str]
    identity: FrozenPhiIdentity
    row: dict[str, Any]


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
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompatibilityProbeError(f"Could not load JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CompatibilityProbeError(f"Expected a JSON object: {path}")
    return value


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _resolve(repo_root: Path, raw: Any) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else repo_root / path


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def validate_contract(contract: Mapping[str, Any]) -> None:
    required_top = {
        "schema_version": SCHEMA_VERSION,
        "status": "locally_frozen_discovery_only_engineering_contract",
        "artifact_status": "exploratory_nonclaim_engineering_compatibility_probe",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "scientific_gate_pass_possible": False,
        "scoring_authorized": False,
        "training_authorized": False,
        "primary_v1_diagnostic_contract_modified": False,
    }
    for field, expected in required_top.items():
        if contract.get(field) != expected:
            raise CompatibilityProbeError(f"contract.{field} changed")

    model = contract.get("model_scope", {})
    required_model = {
        "analysis_id": ANALYSIS_ID,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "modeling_phi3_sha256": MODELING_SHA256,
        "precision": "bfloat16",
        "quantization_allowed": False,
        "substitution_allowed": False,
        "snapshot_or_weight_mutation_allowed": False,
    }
    for field, expected in required_model.items():
        if model.get(field) != expected:
            raise CompatibilityProbeError(f"model_scope.{field} changed")

    prompt = contract.get("discovery_prompt", {})
    required_prompt = {
        "split": "discovery",
        "world_id": "ACL27-D-001",
        "cell_id": "ACL27-D-001__FF01",
        "interface": "official_chat_template",
        "add_generation_prompt": True,
        "custom_or_handwritten_template_allowed": False,
        "validation_or_locked_test_allowed": False,
    }
    for field, expected in required_prompt.items():
        if prompt.get(field) != expected:
            raise CompatibilityProbeError(f"discovery_prompt.{field} changed")

    adapter = contract.get("adapter", {})
    if tuple(adapter.get("allowed_legacy_surface_only", [])) != LEGACY_API_NAMES:
        raise CompatibilityProbeError("Adapter legacy surface changed")
    for field in (
        "snapshot_scope_required",
        "explicit_empty_adapter_cache_required",
    ):
        if adapter.get(field) is not True:
            raise CompatibilityProbeError(f"adapter.{field} must remain true")
    for field in (
        "global_monkeypatch_allowed",
        "model_method_monkeypatch_allowed",
        "broad_exception_fallback_allowed",
        "other_model_use_allowed",
    ):
        if adapter.get(field) is not False:
            raise CompatibilityProbeError(f"adapter.{field} must remain false")

    generation = contract.get("generation", {})
    if tuple(generation.get("strategies", [])) != (
        "uncached_greedy",
        "native_dynamic_cache_greedy",
        "snapshot_scoped_adapter_cached_greedy",
    ):
        raise CompatibilityProbeError("Generation strategies changed")
    frozen_generation = {
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "min_new_tokens": 0,
        "max_new_tokens": 12,
        "expected_eos_token_ids": [32007, 32001, 32000],
        "expected_pad_token_id": 32000,
    }
    for field, expected in frozen_generation.items():
        if generation.get(field) != expected:
            raise CompatibilityProbeError(f"generation.{field} changed")

    execution = contract.get("execution", {})
    if tuple(execution.get("allowed_modes", [])) != ("preflight", "real_probe"):
        raise CompatibilityProbeError("Execution modes changed")
    for field in (
        "real_probe_requires_explicit_acknowledgement",
        "one_model_per_process",
        "torch_inference_mode_required",
        "checkpoint_files_hashed_before_and_after",
        "runtime_parameter_fingerprint_before_and_after",
        "output_must_be_new_or_empty",
        "outputs_always_claim_eligible_false",
        "outputs_never_write_gate_verdict",
    ):
        if execution.get(field) is not True:
            raise CompatibilityProbeError(f"execution.{field} must remain true")
    for field in (
        "gradient_enabled",
        "optimizer_allowed",
        "parameter_updates_allowed",
        "training_or_finetuning_allowed",
    ):
        if execution.get(field) is not False:
            raise CompatibilityProbeError(f"execution.{field} must remain false")

    failure = contract.get("native_failure_policy", {})
    if failure.get("only_expected_exception_type") != "AttributeError":
        raise CompatibilityProbeError("Native failure exception type changed")
    if failure.get("only_expected_object_class") != "DynamicCache":
        raise CompatibilityProbeError("Native failure object class changed")
    if tuple(failure.get("only_expected_missing_attributes", [])) != LEGACY_API_NAMES:
        raise CompatibilityProbeError("Native failure attribute allowlist changed")
    if failure.get("all_other_exceptions_must_propagate") is not True:
        raise CompatibilityProbeError("Unexpected native failures must propagate")


def _load_selected_row(corpus_path: Path, prompt_contract: Mapping[str, Any]) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CompatibilityProbeError(
                    f"Invalid corpus JSON on line {line_number}: {exc}"
                ) from exc
            if row.get("cell_id") == prompt_contract["cell_id"]:
                matches.append(row)
    if len(matches) != 1:
        raise CompatibilityProbeError("Frozen discovery cell must occur exactly once")
    row = matches[0]
    for field in ("split", "world_id", "cell_id", "prompt_sha256"):
        if str(row.get(field)) != str(prompt_contract.get(field)):
            raise CompatibilityProbeError(f"Frozen discovery row changed on {field}")
    prompt = str(row.get("prompt", ""))
    if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != prompt_contract["prompt_sha256"]:
        raise CompatibilityProbeError("Frozen discovery prompt bytes changed")
    if row.get("claim_eligible") is not False or row.get("scoring_authorized") is not False:
        raise CompatibilityProbeError("Selected row is not explicitly nonclaim/non-scoring")
    return row


def _panel_model(panel: Mapping[str, Any]) -> dict[str, Any]:
    models = panel.get("models")
    if not isinstance(models, list):
        raise CompatibilityProbeError("Frozen model panel lacks a models list")
    matches = [model for model in models if model.get("analysis_id") == ANALYSIS_ID]
    if len(matches) != 1:
        raise CompatibilityProbeError("Frozen Phi identity is not unique in model panel")
    return matches[0]


def _validate_identity(
    panel: Mapping[str, Any], model_contract: Mapping[str, Any], repo_root: Path, verify_all_files: bool
) -> FrozenPhiIdentity:
    model = _panel_model(panel)
    for field in ("analysis_id", "model_id", "revision", "local_path", "precision"):
        if str(model.get(field)) != str(model_contract.get(field)):
            raise CompatibilityProbeError(f"Panel/contract identity mismatch on {field}")
    if model.get("runtime_ready") is not True or model.get("revision_resolved") is not True:
        raise CompatibilityProbeError("Frozen Phi panel entry is not runtime ready")
    if model.get("quantization_allowed") is not False or model.get("substitution_allowed") is not False:
        raise CompatibilityProbeError("Frozen Phi identity permits a prohibited substitution")
    fingerprint = model.get("local_fingerprint", {})
    file_hashes = {
        str(name): str(value)
        for name, value in fingerprint.get("local_files_sha256", {}).items()
    }
    if fingerprint.get("local_snapshot_hash_complete") is not True or not file_hashes:
        raise CompatibilityProbeError("Frozen Phi file-hash map is incomplete")
    if any(not _is_sha256(value) for value in file_hashes.values()):
        raise CompatibilityProbeError("Frozen Phi file-hash map contains an invalid digest")
    expected_critical = {
        "config.json": model_contract["config_sha256"],
        "modeling_phi3.py": model_contract["modeling_phi3_sha256"],
        "tokenizer.json": model_contract["tokenizer_json_sha256"],
        "generation_config.json": model_contract["generation_config_sha256"],
    }
    for name, expected in expected_critical.items():
        if file_hashes.get(name) != expected:
            raise CompatibilityProbeError(f"Panel/contract hash mismatch for {name}")
    local_path = _resolve(repo_root, model_contract["local_path"])
    if not local_path.is_dir():
        raise CompatibilityProbeError(f"Frozen Phi snapshot is missing: {local_path}")
    names = sorted(file_hashes) if verify_all_files else sorted(expected_critical)
    for name in names:
        path = local_path / name
        if not path.is_file() or sha256(path) != file_hashes[name]:
            raise CompatibilityProbeError(f"Frozen Phi snapshot mismatch: {name}")
    return FrozenPhiIdentity(
        analysis_id=ANALYSIS_ID,
        model_id=MODEL_ID,
        revision=REVISION,
        local_path=local_path,
        local_file_hashes=file_hashes,
        checkpoint_file_fingerprint=canonical_sha256(file_hashes),
    )


def load_probe_inputs(
    contract_path: Path, repo_root: Path, *, verify_all_model_files: bool
) -> ProbeInputs:
    contract_path = contract_path.resolve()
    contract = load_json(contract_path)
    validate_contract(contract)
    input_paths: dict[str, Path] = {}
    input_hashes: dict[str, str] = {"probe_contract": sha256(contract_path)}
    for name, record in contract["inputs"].items():
        path = _resolve(repo_root, record["path"])
        expected = str(record["sha256"])
        if not path.is_file() or not _is_sha256(expected):
            raise CompatibilityProbeError(f"Missing or invalid frozen input: {name}")
        observed = sha256(path)
        if observed != expected:
            raise CompatibilityProbeError(f"Frozen input hash mismatch: {name}")
        input_paths[name] = path
        input_hashes[name] = observed
    panel = load_json(input_paths["model_panel"])
    identity = _validate_identity(
        panel, contract["model_scope"], repo_root, verify_all_model_files
    )
    row = _load_selected_row(input_paths["corpus"], contract["discovery_prompt"])
    return ProbeInputs(
        contract=contract,
        contract_path=contract_path,
        input_paths=input_paths,
        input_hashes=input_hashes,
        identity=identity,
        row=row,
    )


class Phi35FrozenDynamicCacheAdapter(DynamicCache):
    """Three-method legacy cache facade for exactly one frozen Phi snapshot."""

    def __init__(
        self,
        *,
        config: Any,
        analysis_id: str,
        revision: str,
        modeling_sha256: str,
    ) -> None:
        if (analysis_id, revision, modeling_sha256) != (
            ANALYSIS_ID,
            REVISION,
            MODELING_SHA256,
        ):
            raise CompatibilityProbeError("Cache adapter scope does not match frozen Phi snapshot")
        if str(getattr(config, "model_type", "")) != "phi3":
            raise CompatibilityProbeError("Cache adapter requires model_type=phi3")
        architectures = tuple(getattr(config, "architectures", ()) or ())
        if architectures != ("Phi3ForCausalLM",):
            raise CompatibilityProbeError("Cache adapter requires the frozen Phi3ForCausalLM architecture")
        super().__init__(config=config)

    @property
    def seen_tokens(self) -> int:
        """Old Cache.seen_tokens semantics for the first cache layer."""

        return int(self.get_seq_length(layer_idx=0))

    def get_max_length(self) -> int | None:
        """Map the current cache-shape API back to the old optional maximum."""

        maximum = self.get_max_cache_shape(layer_idx=0)
        if maximum is None or int(maximum) < 0:
            return None
        return int(maximum)

    def get_usable_length(self, new_sequence_length: int, layer_idx: int = 0) -> int:
        """Implement the pre-4.57 Cache usable-length rule exactly."""

        new_length = int(new_sequence_length)
        layer = int(layer_idx)
        if new_length < 0 or layer < 0:
            raise CompatibilityProbeError("Cache lengths and layer indices must be nonnegative")
        previous_length = int(self.get_seq_length(layer_idx=layer))
        maximum = self.get_max_length()
        if maximum is not None and previous_length + new_length > maximum:
            return int(maximum - new_length)
        return previous_length


def classify_expected_native_cache_failure(exc: BaseException) -> dict[str, Any]:
    """Classify only the exact known DynamicCache legacy-API AttributeError."""

    if not isinstance(exc, AttributeError):
        raise exc
    match = EXPECTED_NATIVE_ERROR.fullmatch(str(exc))
    if match is None:
        raise exc
    return {
        "status": "expected_native_dynamic_cache_api_failure",
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "missing_attribute": match.group("attribute"),
    }


def adapter_equivalence(
    uncached: Mapping[str, Any], adapted: Mapping[str, Any]
) -> dict[str, Any]:
    fields = (
        "full_sequence_token_ids",
        "new_token_ids",
        "decoded_full_text",
        "decoded_new_text",
        "stop_reason",
    )
    comparisons = {field: uncached.get(field) == adapted.get(field) for field in fields}
    return {
        "equivalent": all(comparisons.values()),
        "exact_field_matches": comparisons,
        "mismatched_fields": [field for field, matched in comparisons.items() if not matched],
    }


def _legacy_api_call_sites(modeling_path: Path) -> dict[str, list[int]]:
    tree = ast.parse(modeling_path.read_text(encoding="utf-8"), filename=str(modeling_path))
    sites = {name: [] for name in LEGACY_API_NAMES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in sites:
            sites[node.attr].append(int(node.lineno))
    return {name: sorted(lines) for name, lines in sites.items()}


def static_api_audit(inputs: ProbeInputs) -> dict[str, Any]:
    import transformers

    required_version = inputs.contract["runtime_scope"]["required_transformers_version"]
    if transformers.__version__ != required_version:
        raise CompatibilityProbeError(
            f"Transformers runtime changed: {transformers.__version__} != {required_version}"
        )
    missing = {name: not hasattr(DynamicCache, name) for name in LEGACY_API_NAMES}
    if not all(missing.values()):
        raise CompatibilityProbeError("Current DynamicCache legacy-API absence changed")
    present = {name: hasattr(DynamicCache, name) for name in CURRENT_API_NAMES}
    if not all(present.values()):
        raise CompatibilityProbeError("Required current DynamicCache API is absent")
    call_sites = _legacy_api_call_sites(inputs.identity.local_path / "modeling_phi3.py")
    expected_sites = {
        name: [int(value) for value in values]
        for name, values in inputs.contract["legacy_api_diagnosis"][
            "frozen_custom_code_calls"
        ].items()
    }
    if call_sites != expected_sites:
        raise CompatibilityProbeError("Frozen custom-code legacy API call sites changed")
    return {
        "transformers_version": transformers.__version__,
        "dynamic_cache_module": DynamicCache.__module__,
        "dynamic_cache_legacy_api_absent": missing,
        "dynamic_cache_current_api_present": present,
        "frozen_custom_code_call_sites": call_sites,
        "modeling_phi3_sha256": sha256(inputs.identity.local_path / "modeling_phi3.py"),
    }


def _as_token_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(not isinstance(item, int) for item in value):
        raise CompatibilityProbeError("Chat template did not produce one token-id sequence")
    return [int(item) for item in value]


def load_tokenizer_and_prompt(inputs: ProbeInputs) -> tuple[Any, dict[str, Any]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        inputs.identity.local_path,
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )
    if not getattr(tokenizer, "chat_template", None):
        raise CompatibilityProbeError("Frozen Phi tokenizer has no official chat template")
    prompt = str(inputs.row["prompt"])
    messages = [{"role": "user", "content": prompt}]
    rendered = str(
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    )
    rendered_repeat = str(
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    )
    if rendered != rendered_repeat or rendered.count(prompt) != 1:
        raise CompatibilityProbeError("Official chat-template rendering is not deterministic/exact")
    token_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,
        )
    )
    reencoded = list(tokenizer.encode(rendered, add_special_tokens=False))
    if token_ids != reencoded or not token_ids:
        raise CompatibilityProbeError("Official chat template has an inexact token boundary")
    prompt_record = {
        "split": inputs.row["split"],
        "world_id": inputs.row["world_id"],
        "cell_id": inputs.row["cell_id"],
        "prompt_sha256": inputs.row["prompt_sha256"],
        "interface": "official_chat_template",
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode("utf-8")
        ).hexdigest(),
        "rendered_text_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        "rendered_text": rendered,
        "input_token_ids": token_ids,
        "input_token_count": len(token_ids),
    }
    return tokenizer, prompt_record


def _parameter_version(parameter: Any) -> int | None:
    try:
        return int(parameter._version)
    except RuntimeError as exc:
        if "Inference tensors do not track version counter" not in str(exc):
            raise
        return None


def parameter_fingerprint(model: Any) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    versions: dict[str, int | None] = {}
    for name, parameter in model.named_parameters():
        is_meta = bool(getattr(parameter, "is_meta", False))
        flat = parameter.detach().reshape(-1)
        sample: list[float] = []
        if flat.numel() and not is_meta:
            indices = sorted({0, flat.numel() // 2, flat.numel() - 1})
            sample = [float(flat[index].float().cpu().item()) for index in indices]
        version = _parameter_version(parameter)
        versions[name] = version
        records.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "numel": int(parameter.numel()),
                "dtype": str(parameter.dtype),
                "device_type": str(parameter.device.type),
                "is_meta": is_meta,
                "requires_grad": bool(parameter.requires_grad),
                "sample": sample,
            }
        )
    device_map = getattr(model, "hf_device_map", {})
    normalized_map = {
        str(name): str(device)
        for name, device in sorted(device_map.items() if isinstance(device_map, dict) else [])
    }
    return {
        "sha256": canonical_sha256({"parameters": records, "hf_device_map": normalized_map}),
        "parameter_count": len(records),
        "trainable_parameter_count": sum(record["requires_grad"] for record in records),
        "parameter_dtype_counts": dict(sorted(Counter(record["dtype"] for record in records).items())),
        "parameter_device_type_counts": dict(
            sorted(Counter(record["device_type"] for record in records).items())
        ),
        "meta_parameter_count": sum(record["is_meta"] for record in records),
        "hf_device_map": normalized_map,
        "version_tracked_parameter_count": sum(value is not None for value in versions.values()),
        "version_untracked_parameter_count": sum(value is None for value in versions.values()),
        "versions": versions,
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


def complete_checkpoint_fingerprint(identity: FrozenPhiIdentity) -> tuple[str, dict[str, str]]:
    observed = {
        name: sha256(identity.local_path / name)
        for name in sorted(identity.local_file_hashes)
    }
    if observed != identity.local_file_hashes:
        raise CompatibilityProbeError("Frozen checkpoint files changed")
    return canonical_sha256(observed), observed


def load_model(
    identity: FrozenPhiIdentity,
    output_dir: Path,
    gpu_memory_fraction: float,
    cpu_memory_gib: int,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU model fallback is prohibited")
    if not 0.1 <= gpu_memory_fraction <= 0.98:
        raise CompatibilityProbeError("gpu_memory_fraction must lie in [0.1, 0.98]")
    if cpu_memory_gib < 4:
        raise CompatibilityProbeError("cpu_memory_gib must be at least 4")
    free_bytes, _ = torch.cuda.mem_get_info(0)
    gpu_bytes = int(free_bytes * gpu_memory_fraction)
    if gpu_bytes < 2 * 1024**3:
        raise RuntimeError("Insufficient free CUDA memory for frozen Phi probe")
    offload_dir = output_dir / "offload"
    offload_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        identity.local_path,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: gpu_bytes, "cpu": int(cpu_memory_gib * 1024**3)},
        offload_folder=offload_dir,
        local_files_only=True,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if type(model).__name__ != "Phi3ForCausalLM":
        raise CompatibilityProbeError("Loaded class is not frozen Phi3ForCausalLM custom code")
    if str(getattr(model.config, "model_type", "")) != "phi3":
        raise CompatibilityProbeError("Loaded model_type is not phi3")
    if getattr(model, "is_quantized", False):
        raise CompatibilityProbeError("Quantized model entered compatibility probe")
    floating = [parameter for parameter in model.parameters() if parameter.is_floating_point()]
    if {parameter.dtype for parameter in floating} != {torch.bfloat16}:
        raise CompatibilityProbeError("Loaded Phi parameters are not uniformly bfloat16")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise CompatibilityProbeError("Loaded Phi retains trainable parameters")
    if not any(parameter.device.type == "cuda" for parameter in model.parameters()):
        raise CompatibilityProbeError("Probe loaded no target-model parameters on CUDA")
    return model


def _stop_reason(new_token_ids: Sequence[int], eos_token_ids: Sequence[int], max_new_tokens: int) -> str:
    if new_token_ids and int(new_token_ids[-1]) in set(map(int, eos_token_ids)):
        return f"eos_token_id:{int(new_token_ids[-1])}"
    if len(new_token_ids) == max_new_tokens:
        return "max_new_tokens"
    return "early_stop_other"


def run_generation(
    model: Any,
    tokenizer: Any,
    prompt_record: Mapping[str, Any],
    generation_contract: Mapping[str, Any],
    *,
    use_cache: bool,
    past_key_values: Any | None = None,
) -> dict[str, Any]:
    import torch

    input_ids = torch.tensor(
        [list(map(int, prompt_record["input_token_ids"]))],
        dtype=torch.long,
        device=model.get_input_embeddings().weight.device,
    )
    attention_mask = torch.ones_like(input_ids)
    eos = model.generation_config.eos_token_id
    eos_ids = [int(eos)] if isinstance(eos, int) else [int(value) for value in eos]
    expected_eos = [int(value) for value in generation_contract["expected_eos_token_ids"]]
    if eos_ids != expected_eos:
        raise CompatibilityProbeError(f"Frozen EOS token IDs changed: {eos_ids}")
    pad_id = int(model.generation_config.pad_token_id)
    if pad_id != int(generation_contract["expected_pad_token_id"]):
        raise CompatibilityProbeError("Frozen generation pad token changed")
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "min_new_tokens": 0,
        "max_new_tokens": int(generation_contract["max_new_tokens"]),
        "eos_token_id": eos_ids,
        "pad_token_id": pad_id,
        "use_cache": use_cache,
    }
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    with torch.inference_mode():
        if torch.is_grad_enabled():
            raise RuntimeError("Gradient mode remained enabled inside inference_mode")
        sequences = model.generate(**kwargs)
    if sequences.ndim != 2 or sequences.shape[0] != 1:
        raise CompatibilityProbeError("Greedy generation returned an unexpected shape")
    full_ids = [int(value) for value in sequences[0].detach().cpu().tolist()]
    prompt_count = int(input_ids.shape[1])
    if full_ids[:prompt_count] != list(map(int, prompt_record["input_token_ids"])):
        raise CompatibilityProbeError("Generation did not preserve the exact input prefix")
    new_ids = full_ids[prompt_count:]
    return {
        "status": "completed",
        "use_cache": use_cache,
        "explicit_past_key_values_class": (
            type(past_key_values).__name__ if past_key_values is not None else None
        ),
        "full_sequence_token_ids": full_ids,
        "new_token_ids": new_ids,
        "decoded_full_text": tokenizer.decode(
            full_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "decoded_new_text": tokenizer.decode(
            new_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "decoded_new_text_skip_special_tokens": tokenizer.decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ),
        "stop_reason": _stop_reason(
            new_ids, eos_ids, int(generation_contract["max_new_tokens"])
        ),
        "generated_token_count": len(new_ids),
        "eos_token_ids": eos_ids,
        "pad_token_id": pad_id,
    }


def runtime_record() -> dict[str, Any]:
    import torch
    import transformers

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def prepare_output_dir(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise CompatibilityProbeError("Output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)


def run_preflight(inputs: ProbeInputs, output_dir: Path) -> dict[str, Any]:
    prepare_output_dir(output_dir)
    api_audit = static_api_audit(inputs)
    _, prompt_record = load_tokenizer_and_prompt(inputs)
    report = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "status": "preflight_complete_no_model_load_or_inference",
        "artifact_status": "exploratory_nonclaim_engineering_compatibility_preflight",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "scoring_authorized": False,
        "model_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "input_hashes": inputs.input_hashes,
        "model": {
            "analysis_id": inputs.identity.analysis_id,
            "model_id": inputs.identity.model_id,
            "revision": inputs.identity.revision,
            "checkpoint_file_fingerprint": inputs.identity.checkpoint_file_fingerprint,
        },
        "static_api_audit": api_audit,
        "prompt": prompt_record,
        "adapter": {
            "class": Phi35FrozenDynamicCacheAdapter.__name__,
            "base_class": DynamicCache.__name__,
            "legacy_surface": list(LEGACY_API_NAMES),
            "global_dynamic_cache_class_modified": False,
        },
        "runtime": runtime_record(),
    }
    atomic_write_json(output_dir / "preflight.json", report)
    return report


def run_real_probe(
    inputs: ProbeInputs,
    output_dir: Path,
    gpu_memory_fraction: float,
    cpu_memory_gib: int,
) -> tuple[dict[str, Any], int]:
    import torch

    prepare_output_dir(output_dir)
    api_audit = static_api_audit(inputs)
    tokenizer, prompt_record = load_tokenizer_and_prompt(inputs)
    before_checkpoint, before_file_hashes = complete_checkpoint_fingerprint(inputs.identity)
    model = load_model(inputs.identity, output_dir, gpu_memory_fraction, cpu_memory_gib)
    before_parameters = parameter_fingerprint(model)
    generation_contract = inputs.contract["generation"]

    uncached = run_generation(
        model,
        tokenizer,
        prompt_record,
        generation_contract,
        use_cache=False,
    )
    try:
        native_cached = run_generation(
            model,
            tokenizer,
            prompt_record,
            generation_contract,
            use_cache=True,
        )
    except AttributeError as exc:
        native_cached = classify_expected_native_cache_failure(exc)

    cache = Phi35FrozenDynamicCacheAdapter(
        config=model.config,
        analysis_id=inputs.identity.analysis_id,
        revision=inputs.identity.revision,
        modeling_sha256=MODELING_SHA256,
    )
    initial_cache_state = {
        "seen_tokens": cache.seen_tokens,
        "max_length": cache.get_max_length(),
        "usable_length_for_prompt": cache.get_usable_length(
            int(prompt_record["input_token_count"])
        ),
    }
    adapted = run_generation(
        model,
        tokenizer,
        prompt_record,
        generation_contract,
        use_cache=True,
        past_key_values=cache,
    )
    adapted["adapter_cache_state"] = {
        "initial": initial_cache_state,
        "final_seen_tokens": cache.seen_tokens,
        "final_max_length": cache.get_max_length(),
    }
    comparison = adapter_equivalence(uncached, adapted)

    after_parameters = parameter_fingerprint(model)
    updates = parameter_update_count(before_parameters, after_parameters)
    after_checkpoint, after_file_hashes = complete_checkpoint_fingerprint(inputs.identity)
    if before_file_hashes != after_file_hashes or before_checkpoint != after_checkpoint:
        raise RuntimeError("Frozen checkpoint files changed during compatibility probe")
    if updates != 0 or before_parameters["sha256"] != after_parameters["sha256"]:
        raise RuntimeError("Target-model parameters changed during compatibility probe")

    equivalent = bool(comparison["equivalent"])
    status = (
        "complete_adapter_equivalent_engineering_repair"
        if equivalent
        else "complete_adapter_non_equivalent"
    )
    report = {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": status,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_status": "exploratory_nonclaim_engineering_compatibility_probe",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "scientific_gate_evaluation_performed": False,
        "scoring_authorized": False,
        "selected_split": "discovery",
        "validation_or_locked_test_used": False,
        "input_hashes": inputs.input_hashes,
        "model": {
            "analysis_id": inputs.identity.analysis_id,
            "model_id": inputs.identity.model_id,
            "revision": inputs.identity.revision,
            "local_path": str(inputs.identity.local_path),
            "loaded_class": type(model).__name__,
            "loaded_class_module": type(model).__module__,
            "precision": "bfloat16",
            "quantization_used": False,
            "substitution_used": False,
        },
        "prompt": prompt_record,
        "static_api_audit": api_audit,
        "generation_policy": {
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "min_new_tokens": 0,
            "max_new_tokens": int(generation_contract["max_new_tokens"]),
        },
        "strategies": {
            "uncached_greedy": uncached,
            "native_dynamic_cache_greedy": native_cached,
            "snapshot_scoped_adapter_cached_greedy": adapted,
        },
        "adapter": {
            "class": Phi35FrozenDynamicCacheAdapter.__name__,
            "base_class": DynamicCache.__name__,
            "snapshot_scoped": True,
            "explicit_empty_cache_supplied": True,
            "legacy_surface": list(LEGACY_API_NAMES),
            "global_monkeypatch_performed": False,
            "model_method_monkeypatch_performed": False,
        },
        "adapter_equivalence": comparison,
        "repair_eligible_for_engineering_use": equivalent,
        "repair_eligible_for_scientific_claims": False,
        "pre_run_fingerprints": {
            "checkpoint_files": before_checkpoint,
            "runtime_parameters": before_parameters["sha256"],
        },
        "post_run_fingerprints": {
            "checkpoint_files": after_checkpoint,
            "runtime_parameters": after_parameters["sha256"],
        },
        "parameter_update_count": updates,
        "target_model_training_performed": False,
        "optimizer_steps": 0,
        "runtime": runtime_record(),
        "cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
        "nonclaim": (
            "This one-prompt engineering probe cannot support a scientific claim, "
            "gate verdict, or universal cache-repair conclusion."
        ),
    }
    atomic_write_json(output_dir / "probe.json", report)
    return report, 0 if equivalent else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "acl2027_workspace/phi35_dynamic_cache_compatibility_probe_contract_20261120.json"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--real-probe", action="store_true")
    parser.add_argument(
        "--acknowledge-discovery-only-cache-compatibility-probe", action="store_true"
    )
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.90)
    parser.add_argument("--cpu-memory-gib", type=int, default=32)
    args = parser.parse_args()

    if args.preflight and args.acknowledge_discovery_only_cache_compatibility_probe:
        raise CompatibilityProbeError("Execution acknowledgement is invalid in preflight mode")
    if args.real_probe and not args.acknowledge_discovery_only_cache_compatibility_probe:
        raise PermissionError(
            "Real probe requires --acknowledge-discovery-only-cache-compatibility-probe"
        )
    inputs = load_probe_inputs(
        args.contract,
        args.repo_root.resolve(),
        verify_all_model_files=bool(args.real_probe),
    )
    if args.preflight:
        report = run_preflight(inputs, args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    report, exit_code = run_real_probe(
        inputs,
        args.output_dir,
        args.gpu_memory_fraction,
        args.cpu_memory_gib,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
