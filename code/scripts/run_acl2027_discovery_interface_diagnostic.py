#!/usr/bin/env python3
"""Run the non-claim ACL 2027 discovery interface diagnostic.

This script is deliberately separate from the frozen primary scorer.  It
compares raw causal prompting with each tokenizer's official chat template,
scores the same candidates with and without a newline terminator, and records
deterministic greedy generations under fixed string-only mapping rules.

Only ``--preflight`` and an explicitly acknowledged ``--engineering-smoke``
are licensed.  Both are discovery-only and require a deterministic positive
world limit.  Every artifact is non-claim-eligible and carries a null gate
verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_acl2027_fresh_joint_scoring_activations as primary  # noqa: E402


CONTRACT_SCHEMA = "acl2027_discovery_interface_diagnostic_contract_v1"
EVIDENCE_CLASS = "real_data_exploratory_interface_smoke"
INTERFACES = ("raw_causal", "official_chat_template")
TERMINATIONS = ("no_terminator", "newline_terminator")
SCORING_ARMS = tuple(
    f"{interface}__{termination}"
    for interface in INTERFACES
    for termination in TERMINATIONS
)
MAPPING_POLICIES = (
    "strict_full_exact",
    "first_nonempty_line_exact",
    "prefix_boundary",
    "unique_candidate_mention",
)
FROZEN_CHAT_DATE = "26 Jul 2024"
ASSISTANT_SENTINEL = "__ACL2027_ASSISTANT_SENTINEL_6F13C4A9__"


class DiagnosticValidationError(ValueError):
    """Raised when a diagnostic invariant fails closed."""


class DiagnosticAuthorizationError(PermissionError):
    """Raised when exploratory execution lacks explicit acknowledgement."""


@dataclass(frozen=True)
class DiagnosticBundle:
    contract: dict[str, Any]
    primary_bundle: primary.InputBundle
    paths: dict[str, Path]
    hashes: dict[str, str]


@dataclass(frozen=True)
class InterfacePrefix:
    interface: str
    rendered_text: str
    token_ids: list[int]
    candidate_separator: str
    template_sha256: str | None
    rendered_sha256: str
    assistant_delta: str
    assistant_postfix: str


def _resolve(root: Path, raw: Any) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else root / path


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def validate_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("schema_version") != CONTRACT_SCHEMA:
        raise DiagnosticValidationError("Unexpected interface-diagnostic schema")
    if contract.get("primary_scorer_modified") is not False:
        raise DiagnosticValidationError("The primary scorer must remain untouched")
    if contract.get("claim_eligible") is not False:
        raise DiagnosticValidationError("Diagnostic contract cannot be claim-eligible")
    if contract.get("scientific_gate_verdict") is not None:
        raise DiagnosticValidationError("Diagnostic contract cannot contain a gate verdict")
    scope = contract.get("scope", {})
    expected = {
        "split": "discovery",
        "positive_world_limit_required": True,
        "validation_allowed": False,
        "locked_test_allowed": False,
        "fixed_checkpoint_only": True,
        "one_model_per_process": True,
        "precision": "bfloat16",
        "quantization_allowed": False,
        "gradient_enabled": False,
        "optimizer_allowed": False,
        "parameter_updates_allowed": False,
        "pretraining_allowed": False,
        "continued_pretraining_allowed": False,
        "fine_tuning_allowed": False,
        "lora_or_adapter_training_allowed": False,
        "weight_editing_allowed": False,
        "fixture": False,
        "evidence_class": EVIDENCE_CLASS,
        "claim_eligible": False,
        "scientific_gate_verdict": None,
    }
    for field, value in expected.items():
        if field not in scope or scope[field] != value:
            raise DiagnosticValidationError(f"scope.{field} changed")
    if tuple(contract.get("interfaces", {})) != INTERFACES:
        raise DiagnosticValidationError("Interface order changed")
    scoring = contract.get("candidate_scoring", {})
    if tuple(scoring.get("arms", [])) != SCORING_ARMS:
        raise DiagnosticValidationError("Candidate-scoring arms changed")
    if tuple(scoring.get("candidate_roles", [])) != primary.CANDIDATE_ROLES:
        raise DiagnosticValidationError("Candidate roles changed")
    generation = contract.get("generation", {})
    if tuple(generation.get("interfaces", [])) != INTERFACES:
        raise DiagnosticValidationError("Generation interfaces changed")
    if tuple(generation.get("mapping_policies", [])) != MAPPING_POLICIES:
        raise DiagnosticValidationError("Generation mapping policies changed")
    deterministic_generation = {
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "min_new_tokens": 0,
        "max_new_tokens": 16,
        "use_cache": True,
        "generation_config_defaults_may_override_frozen_values": False,
        "preserve_generation_config_eos_token_id_list": True,
    }
    for field, value in deterministic_generation.items():
        if generation.get(field) != value:
            raise DiagnosticValidationError(f"generation.{field} changed")
    if generation.get("do_sample") is not False or int(generation.get("num_beams", 0)) != 1:
        raise DiagnosticValidationError("Generation must remain deterministic greedy")
    chat = contract.get("interfaces", {}).get("official_chat_template", {})
    if chat.get("template_kwargs") != {
        "tools": None,
        "date_string": FROZEN_CHAT_DATE,
    }:
        raise DiagnosticValidationError("Official chat-template kwargs changed")
    execution = contract.get("execution", {})
    if execution.get("engineering_smoke_requires_explicit_acknowledgement") is not True:
        raise DiagnosticValidationError("Engineering smoke acknowledgement changed")
    if execution.get("microbatch_size") != 1:
        raise DiagnosticValidationError("Interface arms must use canonical microbatch_size=1")
    if execution.get("batch_shape_adaptation_allowed") is not False:
        raise DiagnosticValidationError("Interface diagnostic may not adapt batch shape")
    if execution.get("outputs_always_claim_eligible_false") is not True:
        raise DiagnosticValidationError("Output claim boundary changed")
    if execution.get("outputs_never_write_gate_verdict") is not True:
        raise DiagnosticValidationError("Gate-verdict boundary changed")


def load_bundle(contract_path: Path, repo_root: Path) -> DiagnosticBundle:
    contract = primary.load_json(contract_path)
    validate_contract(contract)
    paths: dict[str, Path] = {"diagnostic_contract": contract_path.resolve()}
    hashes: dict[str, str] = {"diagnostic_contract": primary.sha256(contract_path)}
    for name, record in contract["inputs"].items():
        expected = str(record["sha256"])
        if not _is_sha256(expected):
            raise DiagnosticValidationError(f"inputs.{name}.sha256 is invalid")
        path = _resolve(repo_root, record["path"])
        if not path.is_file():
            raise DiagnosticValidationError(f"Missing frozen input {name}: {path}")
        observed = primary.sha256(path)
        if observed != expected:
            raise DiagnosticValidationError(
                f"Frozen input hash mismatch for {name}: {observed} != {expected}"
            )
        paths[name] = path
        hashes[name] = observed

    imported_runner = Path(primary.__file__).resolve()
    if paths.get("primary_scorer_runner") != imported_runner:
        raise DiagnosticValidationError(
            "Pinned primary scorer runner differs from the imported helper module"
        )

    primary_bundle = primary.validate_input_bundle(
        paths["primary_scorer_contract"], repo_root
    )
    crosswalk = {
        "design_contract": "design_contract",
        "model_panel": "model_panel",
        "corpus": "corpus",
        "split_manifest": "split_manifest",
        "corpus_decision": "corpus_decision",
        "corpus_validation": "corpus_validation",
    }
    for diagnostic_name, primary_name in crosswalk.items():
        if hashes[diagnostic_name] != primary_bundle.hashes[primary_name]:
            raise DiagnosticValidationError(
                f"Diagnostic/primary input mismatch for {diagnostic_name}"
            )
    return DiagnosticBundle(
        contract=contract,
        primary_bundle=primary_bundle,
        paths=paths,
        hashes=hashes,
    )


def validate_request(world_limit: int | None, acknowledged: bool, mode: str) -> None:
    if world_limit is None or world_limit < 1:
        raise DiagnosticValidationError("A positive deterministic --world-limit is required")
    if mode not in {"preflight", "engineering_smoke"}:
        raise DiagnosticValidationError(f"Unknown diagnostic mode: {mode}")
    if mode == "engineering_smoke" and not acknowledged:
        raise DiagnosticAuthorizationError(
            "Engineering smoke requires --acknowledge-exploratory-interface-diagnostic"
        )
    if mode == "preflight" and acknowledged:
        raise DiagnosticValidationError(
            "Exploratory execution acknowledgement is invalid in preflight mode"
        )


def select_rows(
    bundle: DiagnosticBundle, world_limit: int
) -> tuple[list[dict[str, Any]], list[str]]:
    rows, worlds = primary.select_execution_rows(
        bundle.primary_bundle.rows, ["discovery"], world_limit
    )
    selected = [dict(row) for row in rows]
    if len(selected) != world_limit * 8:
        raise DiagnosticValidationError("Discovery selection lost matched rewrite rows")
    if {str(row["split"]) for row in selected} != {"discovery"}:
        raise DiagnosticValidationError("Non-discovery row entered interface diagnostic")
    return selected, worlds


def _as_token_list(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(not isinstance(item, int) for item in value):
        raise DiagnosticValidationError("Chat template did not return a token-id list")
    return [int(item) for item in value]


def interface_prefix(tokenizer: Any, prompt: str, interface: str) -> InterfacePrefix:
    if interface == "raw_causal":
        return InterfacePrefix(
            interface=interface,
            rendered_text=prompt,
            token_ids=list(tokenizer.encode(prompt, add_special_tokens=False)),
            candidate_separator=" ",
            template_sha256=None,
            rendered_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            assistant_delta=" ",
            assistant_postfix="",
        )
    if interface != "official_chat_template":
        raise DiagnosticValidationError(f"Unknown interface: {interface}")
    if not getattr(tokenizer, "chat_template", None):
        raise DiagnosticValidationError("Frozen tokenizer has no official chat template")
    messages = [{"role": "user", "content": prompt}]

    render_kwargs = {
        "tools": None,
        "date_string": FROZEN_CHAT_DATE,
    }
    rendered = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **render_kwargs,
        )
    )
    rendered_repeat = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **render_kwargs,
        )
    )
    if rendered != rendered_repeat:
        raise DiagnosticValidationError("Official chat-template rendering is nondeterministic")
    if rendered.count(prompt) != 1:
        raise DiagnosticValidationError(
            "Official chat rendering did not preserve the frozen prompt exactly once"
        )
    official_ids = _as_token_list(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,
            **render_kwargs,
        )
    )
    reencoded = list(tokenizer.encode(rendered, add_special_tokens=False))
    if official_ids != reencoded:
        raise DiagnosticValidationError(
            "Official chat-template tokens differ from exact rendered-string encoding"
        )

    completed = str(
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ASSISTANT_SENTINEL},
            ],
            tokenize=False,
            add_generation_prompt=False,
            **render_kwargs,
        )
    )
    if completed.count(ASSISTANT_SENTINEL) != 1:
        raise DiagnosticValidationError(
            "Could not locate a unique assistant-content sentinel in official rendering"
        )
    sentinel_start = completed.index(ASSISTANT_SENTINEL)
    completed_prefix = completed[:sentinel_start]
    if not completed_prefix.startswith(rendered):
        raise DiagnosticValidationError(
            "Official assistant completion does not extend the generation prefix"
        )
    assistant_delta = completed_prefix[len(rendered) :]
    assistant_postfix = completed[sentinel_start + len(ASSISTANT_SENTINEL) :]
    return InterfacePrefix(
        interface=interface,
        rendered_text=rendered,
        token_ids=official_ids,
        candidate_separator=assistant_delta,
        template_sha256=hashlib.sha256(
            str(tokenizer.chat_template).encode("utf-8")
        ).hexdigest(),
        rendered_sha256=hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        assistant_delta=assistant_delta,
        assistant_postfix=assistant_postfix,
    )


def candidate_suffix_ids(
    tokenizer: Any,
    prefix: InterfacePrefix,
    candidate: str,
    termination: str,
) -> list[int]:
    if termination not in TERMINATIONS:
        raise DiagnosticValidationError(f"Unknown termination: {termination}")
    terminator = "\n" if termination == "newline_terminator" else ""
    joint = prefix.rendered_text + prefix.candidate_separator + candidate + terminator
    joint_ids = list(tokenizer.encode(joint, add_special_tokens=False))
    if joint_ids[: len(prefix.token_ids)] != prefix.token_ids:
        raise DiagnosticValidationError(
            f"{prefix.interface}/{termination} retokenizes the prompt prefix"
        )
    suffix = joint_ids[len(prefix.token_ids) :]
    if not suffix:
        raise DiagnosticValidationError("Candidate continuation is empty")
    return suffix


def preflight_audit(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any
) -> dict[str, Any]:
    prefix_lengths: dict[str, list[int]] = {interface: [] for interface in INTERFACES}
    suffix_histograms: dict[str, Counter[int]] = {
        arm: Counter() for arm in SCORING_ARMS
    }
    within_row_length_mismatch = Counter()
    termination_not_append_only = Counter()
    raw_chat_suffix_changed = Counter()
    rendered_prefix_sha: dict[str, set[str]] = {interface: set() for interface in INTERFACES}
    template_sha: dict[str, set[str]] = {interface: set() for interface in INTERFACES}
    assistant_deltas: dict[str, Counter[str]] = {
        interface: Counter() for interface in INTERFACES
    }
    assistant_postfix_sha: dict[str, set[str]] = {
        interface: set() for interface in INTERFACES
    }
    for row in rows:
        prefixes = {
            interface: interface_prefix(tokenizer, str(row["prompt"]), interface)
            for interface in INTERFACES
        }
        for interface, prefix in prefixes.items():
            prefix_lengths[interface].append(len(prefix.token_ids))
            rendered_prefix_sha[interface].add(
                prefix.rendered_sha256
            )
            if prefix.template_sha256 is not None:
                template_sha[interface].add(prefix.template_sha256)
            assistant_deltas[interface][prefix.assistant_delta] += 1
            assistant_postfix_sha[interface].add(
                hashlib.sha256(prefix.assistant_postfix.encode("utf-8")).hexdigest()
            )
        by_arm: dict[str, dict[str, list[int]]] = {}
        for interface in INTERFACES:
            for termination in TERMINATIONS:
                arm = f"{interface}__{termination}"
                by_arm[arm] = {
                    role: candidate_suffix_ids(
                        tokenizer,
                        prefixes[interface],
                        str(row["candidate_answers"][role]),
                        termination,
                    )
                    for role in primary.CANDIDATE_ROLES
                }
                lengths = [len(value) for value in by_arm[arm].values()]
                suffix_histograms[arm].update(lengths)
                if len(set(lengths)) != 1:
                    within_row_length_mismatch[arm] += 1
        for interface in INTERFACES:
            no_term = by_arm[f"{interface}__no_terminator"]
            newline = by_arm[f"{interface}__newline_terminator"]
            for role in primary.CANDIDATE_ROLES:
                if newline[role][: len(no_term[role])] != no_term[role]:
                    termination_not_append_only[interface] += 1
        for termination in TERMINATIONS:
            raw = by_arm[f"raw_causal__{termination}"]
            chat = by_arm[f"official_chat_template__{termination}"]
            for role in primary.CANDIDATE_ROLES:
                if raw[role] != chat[role]:
                    raw_chat_suffix_changed[termination] += 1
    return {
        "rows": len(rows),
        "worlds": len({str(row["world_id"]) for row in rows}),
        "all_joint_prefixes_exact": True,
        "prefix_token_count": {
            interface: {
                "min": min(values),
                "max": max(values),
                "mean": float(np.mean(values)),
            }
            for interface, values in prefix_lengths.items()
        },
        "unique_rendered_prefixes": {
            interface: len(values) for interface, values in rendered_prefix_sha.items()
        },
        "chat_template_sha256": {
            interface: sorted(values) for interface, values in template_sha.items()
        },
        "assistant_content_delta_counts": {
            interface: dict(sorted(values.items()))
            for interface, values in assistant_deltas.items()
        },
        "assistant_content_postfix_sha256": {
            interface: sorted(values)
            for interface, values in assistant_postfix_sha.items()
        },
        "candidate_suffix_token_count_histogram": {
            arm: {str(key): value for key, value in sorted(histogram.items())}
            for arm, histogram in suffix_histograms.items()
        },
        "rows_with_within_arm_candidate_length_mismatch": {
            arm: int(within_row_length_mismatch[arm]) for arm in SCORING_ARMS
        },
        "candidate_sequences_where_newline_is_not_append_only": {
            interface: int(termination_not_append_only[interface])
            for interface in INTERFACES
        },
        "candidate_sequences_changed_by_raw_vs_chat_boundary": {
            termination: int(raw_chat_suffix_changed[termination])
            for termination in TERMINATIONS
        },
    }


def score_arm_batch(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    interface: str,
    termination: str,
) -> list[dict[str, Any]]:
    import torch

    sequences: list[list[int]] = []
    suffixes: list[dict[str, list[int]]] = []
    suffix_lengths: list[int] = []
    prefixes: list[InterfacePrefix] = []
    for row in rows:
        prefix = interface_prefix(tokenizer, str(row["prompt"]), interface)
        by_role = {
            role: candidate_suffix_ids(
                tokenizer,
                prefix,
                str(row["candidate_answers"][role]),
                termination,
            )
            for role in primary.CANDIDATE_ROLES
        }
        prefixes.append(prefix)
        suffixes.append(by_role)
        for role in primary.CANDIDATE_ROLES:
            suffix = by_role[role]
            sequences.append(prefix.token_ids + suffix)
            suffix_lengths.append(len(suffix))
    input_ids, attention_mask = primary._left_pad(
        sequences, int(tokenizer.pad_token_id), primary._input_device(model)
    )
    keep = max(suffix_lengths) + 1
    with torch.inference_mode():
        if torch.is_grad_enabled():
            raise RuntimeError("Gradient mode remained enabled during interface scoring")
        logits = primary.forward_logits_tail(model, input_ids, attention_mask, keep)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
    outputs: list[dict[str, Any]] = []
    sequence_index = 0
    for row_index, by_role in enumerate(suffixes):
        sums: dict[str, float] = {}
        means: dict[str, float] = {}
        token_logprobs: dict[str, list[float]] = {}
        for role in primary.CANDIDATE_ROLES:
            suffix = by_role[role]
            start = keep - len(suffix) - 1
            pieces = [
                float(log_probs[sequence_index, start + offset, token].item())
                for offset, token in enumerate(suffix)
            ]
            sequence_index += 1
            if any(not math.isfinite(value) for value in pieces):
                raise DiagnosticValidationError("Non-finite candidate log probability")
            sums[role] = float(sum(pieces))
            means[role] = float(np.mean(pieces))
            token_logprobs[role] = pieces
        prefix = prefixes[row_index]
        terminator_audit: dict[str, dict[str, Any]] = {}
        for role in primary.CANDIDATE_ROLES:
            no_term = candidate_suffix_ids(
                tokenizer,
                prefix,
                str(rows[row_index]["candidate_answers"][role]),
                "no_terminator",
            )
            current = by_role[role]
            append_only = current[: len(no_term)] == no_term
            terminator_audit[role] = {
                "unterminated_ids_are_exact_prefix_of_arm_ids": append_only,
                "terminator_only_ids": current[len(no_term) :] if append_only else [],
                "terminator_isolation_eligible": (
                    termination == "newline_terminator" and append_only
                ),
            }
        outputs.append(
            {
                "interface": interface,
                "termination": termination,
                "prefix_token_count": len(prefix.token_ids),
                "prefix_token_ids": prefix.token_ids,
                "rendered_prefix_sha256": prefix.rendered_sha256,
                "chat_template_sha256": prefix.template_sha256,
                "assistant_content_delta": prefix.assistant_delta,
                "assistant_content_postfix_sha256": hashlib.sha256(
                    prefix.assistant_postfix.encode("utf-8")
                ).hexdigest(),
                "candidate_token_ids": by_role,
                "candidate_token_counts": {
                    role: len(by_role[role]) for role in primary.CANDIDATE_ROLES
                },
                "candidate_token_logprobs": token_logprobs,
                "candidate_sequence_logprob_sum": sums,
                "candidate_sequence_logprob_mean": means,
                "terminator_contrast_audit": terminator_audit,
                **primary.compute_estimands(sums, tie_tolerance=0.0),
            }
        )
    return outputs


def _normalize_answer(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold().strip()
    value = re.sub(r"\s+", " ", value)
    value = value.strip(" \t\r\n\"'`[](){}")
    value = value.rstrip(" .,:;!?\"'`")
    return value.strip()


def _role_result(matches: Sequence[str]) -> dict[str, Any]:
    unique = sorted(set(matches))
    if len(unique) == 1:
        return {"status": "mapped", "role": unique[0], "matched_roles": unique}
    if unique:
        return {"status": "ambiguous", "role": None, "matched_roles": unique}
    return {"status": "unmapped", "role": None, "matched_roles": []}


def map_generation(text: str, candidates: Mapping[str, str]) -> dict[str, Any]:
    normalized = _normalize_answer(text)
    normalized_candidates = {
        role: _normalize_answer(str(candidates[role]))
        for role in primary.CANDIDATE_ROLES
    }
    if len(set(normalized_candidates.values())) != len(normalized_candidates):
        raise DiagnosticValidationError(
            "Candidate answers collide under the frozen generation normalizer"
        )
    strict = _role_result(
        [role for role, candidate in normalized_candidates.items() if normalized == candidate]
    )
    first_line_text = next((line for line in text.splitlines() if line.strip()), "")
    first_line = _normalize_answer(first_line_text)
    first = _role_result(
        [role for role, candidate in normalized_candidates.items() if first_line == candidate]
    )
    prefix_matches = []
    mention_matches = []
    for role, candidate in normalized_candidates.items():
        if normalized.startswith(candidate):
            remainder = normalized[len(candidate) :]
            if not remainder or not remainder[0].isalnum():
                prefix_matches.append(role)
        pattern = rf"(?<!\w){re.escape(candidate)}(?!\w)"
        if re.search(pattern, normalized):
            mention_matches.append(role)
    return {
        "normalized_text": normalized,
        "strict_full_exact": strict,
        "first_nonempty_line_exact": first,
        "prefix_boundary": _role_result(prefix_matches),
        "unique_candidate_mention": _role_result(mention_matches),
    }


def _generation_eos_ids(model: Any, tokenizer: Any) -> list[int]:
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if configured is None:
        configured = tokenizer.eos_token_id
    values = configured if isinstance(configured, (list, tuple)) else [configured]
    eos_ids = [int(value) for value in values if value is not None]
    if not eos_ids:
        raise DiagnosticValidationError("No frozen generation EOS token ids are available")
    return list(dict.fromkeys(eos_ids))


def _snapshot_scoped_generation_cache(model: Any) -> Any | None:
    """Return the Phi-only legacy Cache facade required by its frozen code.

    Transformers 4.57 removed three Cache methods still called by the pinned
    Phi-3.5 modeling snapshot.  The adapter is imported only for that exact
    architecture and is passed as an explicit empty cache; other checkpoints
    retain the native generation path.
    """

    if str(getattr(getattr(model, "config", None), "model_type", "")) != "phi3":
        return None
    from scripts.probe_acl2027_phi35_dynamic_cache_compatibility import (
        ANALYSIS_ID,
        MODELING_SHA256,
        REVISION,
        Phi35FrozenDynamicCacheAdapter,
    )

    return Phi35FrozenDynamicCacheAdapter(
        config=model.config,
        analysis_id=ANALYSIS_ID,
        revision=REVISION,
        modeling_sha256=MODELING_SHA256,
    )


def _truncate_at_eos(token_ids: Sequence[int], eos_ids: Sequence[int]) -> tuple[list[int], int | None]:
    eos = set(eos_ids)
    for index, token_id in enumerate(token_ids):
        if int(token_id) in eos:
            return [int(value) for value in token_ids[:index]], int(token_id)
    return [int(value) for value in token_ids], None


def generate_batch(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    interface: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    import torch

    prefixes = [
        interface_prefix(tokenizer, str(row["prompt"]), interface) for row in rows
    ]
    context_limit = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    if context_limit and any(
        len(prefix.token_ids) + max_new_tokens > context_limit for prefix in prefixes
    ):
        raise DiagnosticValidationError(
            "Prompt plus max_new_tokens exceeds context length; truncation is prohibited"
        )
    input_ids, attention_mask = primary._left_pad(
        [prefix.token_ids for prefix in prefixes],
        int(tokenizer.pad_token_id),
        primary._input_device(model),
    )
    eos_ids = _generation_eos_ids(model, tokenizer)
    past_key_values = _snapshot_scoped_generation_cache(model)
    with torch.inference_mode():
        if torch.is_grad_enabled():
            raise RuntimeError("Gradient mode remained enabled during generation")
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            min_new_tokens=0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=eos_ids,
            **({"past_key_values": past_key_values} if past_key_values is not None else {}),
        )
    continuation = generated[:, input_ids.shape[1] :]
    outputs: list[dict[str, Any]] = []
    for row, prefix, tokens in zip(rows, prefixes, continuation, strict=True):
        full_token_ids = [int(value) for value in tokens.detach().cpu().tolist()]
        token_ids, stop_id = _truncate_at_eos(full_token_ids, eos_ids)
        raw_text = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        text = tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        outputs.append(
            {
                "interface": interface,
                "prefix_token_count": len(prefix.token_ids),
                "prefix_token_ids": prefix.token_ids,
                "rendered_prefix_sha256": prefix.rendered_sha256,
                "chat_template_sha256": prefix.template_sha256,
                "assistant_content_delta": prefix.assistant_delta,
                "generation_eos_token_ids": eos_ids,
                "generated_token_ids_full_width": full_token_ids,
                "generated_token_ids": token_ids,
                "generated_text_raw": raw_text,
                "generated_text": text,
                "stop_token_id": stop_id,
                "stop_reason": (
                    "eos" if stop_id is not None else "max_new_tokens"
                ),
                "max_new_tokens_exhausted": stop_id is None,
                "mapping": map_generation(text, row["candidate_answers"]),
            }
        )
    return outputs


def process_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    microbatch_size: int,
    max_new_tokens: int,
    identity: primary.ModelIdentity,
    diagnostic_contract_sha256: str,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(rows), microbatch_size):
        batch = rows[start : start + microbatch_size]
        scoring_by_arm: dict[str, list[dict[str, Any]]] = {}
        for interface in INTERFACES:
            for termination in TERMINATIONS:
                arm = f"{interface}__{termination}"
                scoring_by_arm[arm] = score_arm_batch(
                    model, tokenizer, batch, interface, termination
                )
        generation_by_interface = {
            interface: generate_batch(
                model, tokenizer, batch, interface, max_new_tokens
            )
            for interface in INTERFACES
        }
        for index, row in enumerate(batch):
            arms = {arm: values[index] for arm, values in scoring_by_arm.items()}
            generations = {
                interface: values[index]
                for interface, values in generation_by_interface.items()
            }
            outputs.append(
                {
                    "cell_id": str(row["cell_id"]),
                    "stimulus_id": str(row["cell_id"]),
                    "world_id": str(row["world_id"]),
                    "split": "discovery",
                    "fractional_run": int(row["fractional_run"]),
                    "prompt_sha256": str(row["prompt_sha256"]),
                    "candidate_identity_sha256": str(row["candidate_identity_sha256"]),
                    "candidate_answers": dict(row["candidate_answers"]),
                    "model_analysis_id": identity.analysis_id,
                    "model_id": identity.model_id,
                    "model_revision": identity.revision,
                    "precision": "bfloat16",
                    "scoring_arms": arms,
                    "generations": generations,
                    "diagnostic_changes": {
                        "raw_vs_chat_newline_winner_changed": (
                            arms["raw_causal__newline_terminator"]["W"]
                            != arms["official_chat_template__newline_terminator"]["W"]
                        ),
                        "raw_newline_winner_changed": (
                            arms["raw_causal__no_terminator"]["W"]
                            != arms["raw_causal__newline_terminator"]["W"]
                        ),
                        "chat_newline_winner_changed": (
                            arms["official_chat_template__no_terminator"]["W"]
                            != arms["official_chat_template__newline_terminator"]["W"]
                        ),
                    },
                    "evidence_class": EVIDENCE_CLASS,
                    "fixture": False,
                    "claim_eligible": False,
                    "gate_evaluation_performed": False,
                    "scientific_gate_verdict": None,
                    "parameter_update_count": 0,
                    "diagnostic_contract_sha256": diagnostic_contract_sha256,
                }
            )
    if [row["cell_id"] for row in outputs] != [row["cell_id"] for row in rows]:
        raise DiagnosticValidationError("Diagnostic output order/membership changed")
    return outputs


def validate_smoke_acknowledgement(
    acknowledgement: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    worlds: Sequence[str],
) -> None:
    expected = {
        "explicit_flag_present": True,
        "split": "discovery",
        "world_limit": len(worlds),
        "fixture": False,
        "claim_eligible": False,
        "scientific_gate_verdict": None,
    }
    if dict(acknowledgement) != expected:
        raise DiagnosticAuthorizationError(
            "Engineering-smoke acknowledgement is absent or does not match the run"
        )
    if len(worlds) < 1 or len(rows) != len(worlds) * 8:
        raise DiagnosticAuthorizationError(
            "Engineering smoke requires positive, complete discovery worlds"
        )
    if {str(row.get("split")) for row in rows} != {"discovery"}:
        raise DiagnosticAuthorizationError("Engineering smoke is discovery-only")


def run_engineering_smoke(
    bundle: DiagnosticBundle,
    identity: primary.ModelIdentity,
    rows: Sequence[Mapping[str, Any]],
    worlds: Sequence[str],
    output_dir: Path,
    microbatch_size: int,
    gpu_memory_fraction: float,
    cpu_memory_gib: int,
    acknowledgement: Mapping[str, Any],
) -> dict[str, Any]:
    import torch

    validate_smoke_acknowledgement(acknowledgement, rows, worlds)
    if microbatch_size != 1:
        raise DiagnosticValidationError(
            "Interface isolation requires fixed microbatch_size=1"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DiagnosticValidationError("Engineering-smoke output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_file_fingerprint = identity.checkpoint_file_fingerprint
    before_files = primary.canonical_sha256(
        {
            name: primary.sha256(identity.local_path / name)
            for name in sorted(identity.local_file_hashes)
        }
    )
    if before_files != expected_file_fingerprint:
        raise DiagnosticValidationError("Checkpoint bytes changed before model load")
    tokenizer = primary.load_tokenizer(identity)
    model = primary.load_model(
        identity,
        gpu_memory_fraction,
        cpu_memory_gib,
        output_dir / "offload",
    )
    runtime_precision = primary.validate_loaded_model(model)
    before_parameters = primary.parameter_runtime_fingerprint(model)
    max_new_tokens = int(bundle.contract["generation"]["max_new_tokens"])

    def process(current_rows: Sequence[Mapping[str, Any]], size: int) -> Any:
        versions_before = primary.parameter_version_snapshot(model)
        result = process_rows(
            model,
            tokenizer,
            current_rows,
            size,
            max_new_tokens,
            identity,
            bundle.hashes["diagnostic_contract"],
        )
        if primary.parameter_update_count(
            versions_before, primary.parameter_version_snapshot(model)
        ) != 0:
            raise RuntimeError("Parameter versions changed during interface diagnostic")
        return result

    try:
        results, used_microbatch, oom_attempts = primary.adaptive_microbatch(
            rows,
            microbatch_size,
            process,
            torch.cuda.empty_cache,
            allow_adaptive=False,
        )
    except primary.FatalOOMError as exc:
        primary.atomic_write_json(
            output_dir / "run_state.json",
            {
                "status": "failed_cuda_oom_at_microbatch_one",
                "error": str(exc),
                "fixture": False,
                "claim_eligible": False,
                "gate_evaluation_performed": False,
                "scientific_gate_verdict": None,
                "cpu_fallback_used": False,
            },
        )
        raise

    after_parameters = primary.parameter_runtime_fingerprint(model)
    update_count = primary.parameter_update_count(before_parameters, after_parameters)
    after_files = primary.canonical_sha256(
        {
            name: primary.sha256(identity.local_path / name)
            for name in sorted(identity.local_file_hashes)
        }
    )
    if (
        update_count != 0
        or before_parameters["sha256"] != after_parameters["sha256"]
        or before_files != after_files
    ):
        raise RuntimeError("Target-model weights changed during interface diagnostic")

    result_path = output_dir / "interface_diagnostic.jsonl"
    primary.atomic_write_jsonl(result_path, results)
    manifest = {
        "schema_version": "acl2027_discovery_interface_diagnostic_run_v1",
        "status": "complete_exploratory_smoke",
        "mode": "engineering_smoke",
        "evidence_class": EVIDENCE_CLASS,
        "fixture": False,
        "claim_eligible": False,
        "gate_evaluation_performed": False,
        "scientific_gate_verdict": None,
        "model": {
            "analysis_id": identity.analysis_id,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "precision": identity.precision,
            "runtime_precision_audit": runtime_precision,
        },
        "input_hashes": bundle.hashes,
        "selected_split": "discovery",
        "selected_world_ids": list(worlds),
        "row_count": len(results),
        "microbatch_size_used": used_microbatch,
        "numerical_policy_id": "interface_isolation_canonical_microbatch1_v1",
        "oom_attempts": oom_attempts,
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
        },
        "pre_run_weight_fingerprint": {
            "checkpoint_files": before_files,
            "runtime_parameters": before_parameters["sha256"],
        },
        "post_run_weight_fingerprint": {
            "checkpoint_files": after_files,
            "runtime_parameters": after_parameters["sha256"],
        },
        "parameter_update_count": update_count,
        "target_model_training_performed": False,
        "optimizer_steps": 0,
        "artifact": {
            "path": result_path.name,
            "sha256": primary.sha256(result_path),
            "rows": len(results),
        },
    }
    primary.atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def preflight_report(
    bundle: DiagnosticBundle,
    identity: primary.ModelIdentity,
    rows: Sequence[Mapping[str, Any]],
    worlds: Sequence[str],
    tokenizer: Any,
) -> dict[str, Any]:
    return {
        "schema_version": "acl2027_discovery_interface_diagnostic_preflight_v1",
        "status": "preflight_complete_no_forward_pass",
        "mode": "preflight",
        "fixture": False,
        "claim_eligible": False,
        "gate_evaluation_performed": False,
        "scientific_gate_verdict": None,
        "model_loaded": False,
        "model_execution_performed": False,
        "model": {
            "analysis_id": identity.analysis_id,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "precision": identity.precision,
            "checkpoint_file_fingerprint": identity.checkpoint_file_fingerprint,
        },
        "input_hashes": bundle.hashes,
        "selected_split": "discovery",
        "selected_world_ids": list(worlds),
        "tokenization_audit": preflight_audit(rows, tokenizer),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "acl2027_workspace/discovery_interface_diagnostic_contract_20261120.json"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-analysis-id", required=True)
    parser.add_argument("--world-limit", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--engineering-smoke", action="store_true")
    parser.add_argument(
        "--acknowledge-exploratory-interface-diagnostic", action="store_true"
    )
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.86)
    parser.add_argument("--cpu-memory-gib", type=int, default=48)
    args = parser.parse_args()

    if args.microbatch_size != 1:
        raise DiagnosticValidationError(
            "Interface isolation requires --microbatch-size=1"
        )

    mode_name = "engineering_smoke" if args.engineering_smoke else "preflight"
    validate_request(
        args.world_limit,
        args.acknowledge_exploratory_interface_diagnostic,
        mode_name,
    )
    repo_root = args.repo_root.resolve()
    contract_path = _resolve(repo_root, args.contract)
    bundle = load_bundle(contract_path, repo_root)
    rows, worlds = select_rows(bundle, args.world_limit)
    identity = primary.validate_model_identity(
        bundle.primary_bundle,
        args.model_analysis_id,
        repo_root,
        verify_all_files=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        tokenizer = primary.load_tokenizer(identity)
        report = preflight_report(bundle, identity, rows, worlds, tokenizer)
        primary.atomic_write_json(args.output_dir / "preflight.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    acknowledgement = {
        "explicit_flag_present": args.acknowledge_exploratory_interface_diagnostic,
        "split": "discovery",
        "world_limit": args.world_limit,
        "fixture": False,
        "claim_eligible": False,
        "scientific_gate_verdict": None,
    }
    if acknowledgement["explicit_flag_present"] is not True:
        raise DiagnosticAuthorizationError("Engineering-smoke acknowledgement missing")
    manifest = run_engineering_smoke(
        bundle,
        identity,
        rows,
        worlds,
        args.output_dir,
        args.microbatch_size,
        args.gpu_memory_fraction,
        args.cpu_memory_gib,
        acknowledgement,
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "model_analysis_id": identity.analysis_id,
                "selected_worlds": len(worlds),
                "rows": len(rows),
                "claim_eligible": False,
                "scientific_gate_verdict": None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
