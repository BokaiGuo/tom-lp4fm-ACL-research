#!/usr/bin/env python3
"""Build a fresh corpus whose candidates are balanced at both model interfaces.

This builder is deliberately tokenizer-only.  It reuses the existing curated
phrase pools and semantic world design, but deterministically regroups phrases
by the exact 16-dimensional signature defined by
``audit_acl2027_dual_interface_candidate_banks.py``:

    four frozen tokenizers x raw/chat x no-terminator/newline.

The feasibility audit supplies a deterministic capacity partition.  Every one
of the 2,880 newly rendered rows is then checked again at its *actual* raw and
official-chat boundary before any output is written.  No model weights,
scores, generations, or parameter updates are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from scripts import audit_acl2027_dual_interface_candidate_banks as dual
    from scripts import build_acl2027_fresh_controlled_corpus as primary
except ModuleNotFoundError:  # direct execution from scripts/
    import audit_acl2027_dual_interface_candidate_banks as dual
    import build_acl2027_fresh_controlled_corpus as primary


SCHEMA_VERSION = "acl2027_dual_interface_balanced_corpus_v1"
BUILD_ID = "acl2027_dual_interface_balanced_corpus_20261120"
ARTIFACT_STATUS = "local_tokenizer_only_design_draft_not_externally_preregistered"
SEED = 20261120
EXPECTED_TOKENIZER_IDS = (
    "llama32_3b_instruct",
    "mistral7b_instruct_v03",
    "phi35_mini_instruct",
    "qwen25_7b_instruct",
)
INTERFACE_SIGNATURE_DIMENSIONS = tuple(
    dual.signature_dimensions(EXPECTED_TOKENIZER_IDS)
)
LEXICON_VERSION = "dual_interface_candidate_phrase_bank_v1"


class DualInterfaceCorpusError(RuntimeError):
    """Raised when a frozen input or exact tokenizer invariant is violated."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def digest_json(value: Any) -> str:
    return digest_text(canonical_json(value))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise DualInterfaceCorpusError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            rows.append(value)
    return rows


def _bytes_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _bytes_jsonl(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _signature_key(signature: Sequence[int]) -> str:
    return ",".join(str(value) for value in signature)


def allocate_dual_interface_quadruples(
    split: str,
    feasibility: Mapping[str, Any],
    world_count: int,
) -> tuple[list[tuple[str, str, str, str]], dict[tuple[str, ...], tuple[int, ...]], dict[str, Any]]:
    """Deterministically regroup curated phrases within exact signature cells."""

    if split not in primary.SPLIT_SIZES:
        raise DualInterfaceCorpusError(f"unknown split: {split}")
    split_result = feasibility.get("split_results", {}).get(split, {})
    groups = split_result.get("signature_groups", [])
    if not isinstance(groups, list) or not groups:
        raise DualInterfaceCorpusError(f"{split}: feasibility signature groups missing")

    available: list[tuple[tuple[str, ...], tuple[int, ...]]] = []
    all_phrases: list[str] = []
    capacity_by_signature: dict[str, int] = {}
    for raw_group in groups:
        signature = tuple(int(value) for value in raw_group.get("signature", []))
        phrases = [str(value) for value in raw_group.get("phrases", [])]
        if len(signature) != len(INTERFACE_SIGNATURE_DIMENSIONS):
            raise DualInterfaceCorpusError(f"{split}: malformed 16-dimensional signature")
        if phrases != sorted(phrases) or len(phrases) != len(set(phrases)):
            raise DualInterfaceCorpusError(
                f"{split}: feasibility phrase members are not sorted and unique"
            )
        expected_hash = raw_group.get("phrase_members_sha256")
        if expected_hash != digest_json(phrases):
            raise DualInterfaceCorpusError(
                f"{split}: feasibility phrase-member hash mismatch"
            )
        all_phrases.extend(phrases)
        ordered = sorted(
            phrases,
            key=lambda phrase: digest_text(
                f"{SEED}:dual-interface:{split}:{_signature_key(signature)}:{phrase}"
            ),
        )
        usable = len(ordered) - len(ordered) % len(primary.CANDIDATE_ROLES)
        capacity_by_signature[_signature_key(signature)] = usable // 4
        for start in range(0, usable, 4):
            available.append((tuple(ordered[start : start + 4]), signature))

    curated = dual.curated_phrases(split)
    if sorted(all_phrases) != curated:
        raise DualInterfaceCorpusError(
            f"{split}: feasibility groups do not exactly partition the curated phrase pool"
        )
    available.sort(
        key=lambda record: digest_text(
            f"{SEED}:dual-interface:{split}:{'|'.join(record[0])}"
        )
    )
    if len(available) < world_count:
        raise DualInterfaceCorpusError(
            f"{split}: only {len(available)} compatible quadruples for {world_count} "
            "worlds; no output is licensed"
        )
    selected = available[:world_count]
    quadruples = [record[0] for record in selected]
    signature_by_quadruple = {record[0]: record[1] for record in selected}
    flattened = [phrase for group in quadruples for phrase in group]
    if len(flattened) != len(set(flattened)):
        raise DualInterfaceCorpusError(f"{split}: selected phrases are not globally unique")
    audit = {
        "split": split,
        "selection_seed": SEED,
        "selection_rule": (
            "within each exact 16-dimensional signature, sort by SHA-256 of "
            "seed/split/signature/phrase, chunk into four, sort chunks by SHA-256, "
            "and take the required prefix"
        ),
        "curated_pool_size": len(curated),
        "available_quadruples": len(available),
        "selected_quadruples": len(quadruples),
        "selected_unique_phrases": len(flattened),
        "unused_compatible_quadruples": len(available) - len(quadruples),
        "signature_capacity": capacity_by_signature,
        "selected_phrase_sha256": digest_json(sorted(flattened)),
        "selected_quadruple_sha256": digest_json(
            [
                {"phrases": list(group), "signature": list(signature_by_quadruple[group])}
                for group in quadruples
            ]
        ),
    }
    return quadruples, signature_by_quadruple, audit


def allocate_max_correct_string_preserving_quadruples(
    split: str,
    feasibility: Mapping[str, Any],
    source_targets: Sequence[Mapping[str, str]],
) -> tuple[
    list[tuple[str, str, str, str]],
    dict[tuple[str, ...], tuple[int, ...]],
    dict[str, Any],
]:
    """Achieve the exact-string preservation upper bound under hard constraints.

    Every phrase may occur in at most one selected quadruple.  Therefore a
    signature cell with ``n`` phrases can supply at most ``floor(n/4)`` worlds,
    and if ``t`` source correct strings fall in that cell, at most
    ``min(t, floor(n/4))`` can be preserved.  The construction below realizes
    that upper bound independently in every cell, then assigns the remaining
    compatible groups to the necessarily changed worlds.
    """

    if split not in primary.SPLIT_SIZES:
        raise DualInterfaceCorpusError(f"unknown split: {split}")
    expected_worlds = primary.SPLIT_SIZES[split]
    if len(source_targets) != expected_worlds:
        raise DualInterfaceCorpusError(
            f"{split}: expected {expected_worlds} source answer targets, "
            f"found {len(source_targets)}"
        )
    world_ids = [str(record["world_id"]) for record in source_targets]
    target_phrases = [str(record["correct_candidate_string"]) for record in source_targets]
    if len(world_ids) != len(set(world_ids)):
        raise DualInterfaceCorpusError(f"{split}: source target world IDs are not unique")
    if len(target_phrases) != len(set(target_phrases)):
        raise DualInterfaceCorpusError(
            f"{split}: source correct strings are not globally unique"
        )

    split_result = feasibility.get("split_results", {}).get(split, {})
    raw_groups = split_result.get("signature_groups", [])
    if not isinstance(raw_groups, list) or not raw_groups:
        raise DualInterfaceCorpusError(f"{split}: feasibility signature groups missing")
    members_by_signature: dict[tuple[int, ...], list[str]] = {}
    phrase_to_signature: dict[str, tuple[int, ...]] = {}
    for raw_group in raw_groups:
        signature = tuple(int(value) for value in raw_group.get("signature", []))
        members = [str(value) for value in raw_group.get("phrases", [])]
        if len(signature) != 16 or members != sorted(members):
            raise DualInterfaceCorpusError(f"{split}: malformed feasibility signature group")
        if raw_group.get("phrase_members_sha256") != digest_json(members):
            raise DualInterfaceCorpusError(f"{split}: phrase-member hash mismatch")
        members_by_signature[signature] = members
        for phrase in members:
            if phrase in phrase_to_signature:
                raise DualInterfaceCorpusError(f"{split}: phrase appears in two signatures")
            phrase_to_signature[phrase] = signature
    if sorted(phrase_to_signature) != dual.curated_phrases(split):
        raise DualInterfaceCorpusError(
            f"{split}: feasibility groups do not partition the curated pool"
        )

    targets_by_signature: dict[tuple[int, ...], list[dict[str, str]]] = defaultdict(list)
    for raw in source_targets:
        target = {
            "world_id": str(raw["world_id"]),
            "correct_candidate_string": str(raw["correct_candidate_string"]),
        }
        signature = phrase_to_signature.get(target["correct_candidate_string"])
        if signature is None:
            raise DualInterfaceCorpusError(
                f"{split}: source correct string is outside the curated pool: {target}"
            )
        targets_by_signature[signature].append(target)

    preserved_group_by_world: dict[str, tuple[str, str, str, str]] = {}
    signature_by_quadruple: dict[tuple[str, ...], tuple[int, ...]] = {}
    filler_groups: list[tuple[str, str, str, str]] = []
    cell_certificates: list[dict[str, Any]] = []
    unavoidable: list[dict[str, Any]] = []
    all_available_group_count = 0
    upper_bound = 0

    for signature in sorted(members_by_signature):
        members = members_by_signature[signature]
        capacity = len(members) // 4
        all_available_group_count += capacity
        targets = sorted(
            targets_by_signature.get(signature, []),
            key=lambda record: digest_text(
                f"{SEED}:preserve-correct:{split}:{record['world_id']}:"
                f"{record['correct_candidate_string']}"
            ),
        )
        preservable = min(len(targets), capacity)
        upper_bound += preservable
        chosen = targets[:preservable]
        rejected = targets[preservable:]
        chosen_phrases = {record["correct_candidate_string"] for record in chosen}
        remaining = sorted(
            (phrase for phrase in members if phrase not in chosen_phrases),
            key=lambda phrase: digest_text(
                f"{SEED}:preserve-filler:{split}:{_signature_key(signature)}:{phrase}"
            ),
        )
        used_in_cell: set[str] = set()
        for target in chosen:
            fillers = remaining[:3]
            remaining = remaining[3:]
            if len(fillers) != 3:
                raise DualInterfaceCorpusError(
                    f"{split}: cannot realize certified preservation capacity"
                )
            rotation = int(
                digest_text(
                    f"{primary.SEED}:{target['world_id']}:candidate-role-rotation"
                )[:8],
                16,
            ) % 4
            ordered: list[str | None] = [None, None, None, None]
            ordered[rotation] = target["correct_candidate_string"]
            filler_iterator = iter(fillers)
            for index in range(4):
                if ordered[index] is None:
                    ordered[index] = next(filler_iterator)
            group = tuple(str(value) for value in ordered)
            if len(set(group)) != 4:
                raise DualInterfaceCorpusError(f"{split}: constructed duplicate candidate")
            preserved_group_by_world[target["world_id"]] = group  # type: ignore[assignment]
            signature_by_quadruple[group] = signature
            used_in_cell.update(group)

        # After reserving one disjoint quadruple per preserved target, all
        # remaining complete chunks are valid filler groups.  The remainder
        # below four is the unavoidable per-signature capacity loss.
        for start in range(0, len(remaining) - len(remaining) % 4, 4):
            group = tuple(remaining[start : start + 4])
            filler_groups.append(group)  # type: ignore[arg-type]
            signature_by_quadruple[group] = signature
            used_in_cell.update(group)
        if len(used_in_cell) != 4 * capacity:
            raise DualInterfaceCorpusError(
                f"{split}: signature-cell construction did not realize full capacity"
            )
        for target in rejected:
            unavoidable.append(
                {
                    "world_id": target["world_id"],
                    "source_correct_candidate_string": target[
                        "correct_candidate_string"
                    ],
                    "signature": list(signature),
                    "signature_phrase_count": len(members),
                    "signature_quadruple_capacity": capacity,
                    "source_correct_string_world_count_in_signature": len(targets),
                    "max_exact_correct_strings_preservable_in_signature": preservable,
                    "reason": (
                        "distinct globally unique four-candidate groups require four "
                        "phrases per world, so this signature cell can preserve at most "
                        "floor(signature_phrase_count/4) source correct strings"
                    ),
                }
            )
        if targets:
            cell_certificates.append(
                {
                    "signature": list(signature),
                    "signature_phrase_count": len(members),
                    "signature_quadruple_capacity": capacity,
                    "source_correct_string_world_count": len(targets),
                    "max_exact_correct_strings_preservable": preservable,
                    "achieved_exact_correct_strings_preserved": len(chosen),
                    "upper_bound_achieved": len(chosen) == preservable,
                    "source_target_world_ids": sorted(
                        record["world_id"] for record in targets
                    ),
                    "preserved_world_ids": sorted(
                        record["world_id"] for record in chosen
                    ),
                    "unavoidable_changed_world_ids": sorted(
                        record["world_id"] for record in rejected
                    ),
                }
            )

    filler_groups.sort(
        key=lambda group: digest_text(
            f"{SEED}:unavoidable-filler:{split}:{'|'.join(group)}"
        )
    )
    unpreserved_world_ids = [
        str(record["world_id"])
        for record in source_targets
        if str(record["world_id"]) not in preserved_group_by_world
    ]
    if len(filler_groups) < len(unpreserved_world_ids):
        raise DualInterfaceCorpusError(
            f"{split}: insufficient filler groups for unavoidable answer changes"
        )
    filler_by_world = dict(
        zip(unpreserved_world_ids, filler_groups[: len(unpreserved_world_ids)], strict=True)
    )
    selected: list[tuple[str, str, str, str]] = []
    for target in source_targets:
        world_id = str(target["world_id"])
        group = preserved_group_by_world.get(world_id, filler_by_world.get(world_id))
        if group is None:
            raise DualInterfaceCorpusError(f"{split}: no group assigned to {world_id}")
        selected.append(group)
    flattened = [phrase for group in selected for phrase in group]
    if len(flattened) != 4 * expected_worlds or len(flattened) != len(set(flattened)):
        raise DualInterfaceCorpusError(
            f"{split}: final selection violates global phrase uniqueness"
        )
    observed_preserved = sum(
        int(
            rotate_candidates(str(target["world_id"]), group)["queried_belief"]
            == str(target["correct_candidate_string"])
        )
        for target, group in zip(source_targets, selected, strict=True)
    )
    if observed_preserved != upper_bound:
        raise DualInterfaceCorpusError(
            f"{split}: construction achieved {observed_preserved}, upper bound {upper_bound}"
        )
    selected_map = {group: signature_by_quadruple[group] for group in selected}
    certificate = {
        "split": split,
        "selection_seed": SEED,
        "selection_rule": (
            "maximize exact source correct-string preservation independently within each "
            "16-D signature cell; reserve one disjoint quadruple per preserved source "
            "target, then fill the provably unavoidable changed worlds from remaining "
            "compatible groups using deterministic SHA-256 order"
        ),
        "selection_inputs": [
            "source correct_candidate_string labels",
            "curated split-local phrase pools",
            "static four-tokenizer 16-D signatures",
        ],
        "selection_uses_model_outputs": False,
        "curated_pool_size": len(phrase_to_signature),
        "available_quadruples": all_available_group_count,
        "selected_quadruples": len(selected),
        "selected_unique_phrases": len(flattened),
        "unused_compatible_quadruples": all_available_group_count - len(selected),
        "source_worlds": expected_worlds,
        "semantic_correct_role_preserved": expected_worlds,
        "exact_correct_string_upper_bound": upper_bound,
        "exact_correct_string_preserved": observed_preserved,
        "unavoidable_exact_correct_string_changes": expected_worlds - upper_bound,
        "global_upper_bound_formula": (
            "sum over signature cells min(source_correct_string_world_count, "
            "floor(signature_phrase_count/4))"
        ),
        "upper_bound_achieved": observed_preserved == upper_bound,
        "hard_constraints": {
            "four_candidates_distinct_within_world": True,
            "candidate_phrases_globally_unique_within_split": True,
            "candidate_pool_split_local_and_curated": True,
            "all_four_candidates_equal_in_all_16_dimensions": True,
        },
        "unavoidable_worlds": sorted(unavoidable, key=lambda row: row["world_id"]),
        "signature_cell_certificates": cell_certificates,
        "selected_phrase_sha256": digest_json(sorted(flattened)),
        "selected_quadruple_sha256": digest_json(
            [
                {"phrases": list(group), "signature": list(selected_map[group])}
                for group in selected
            ]
        ),
    }
    return selected, selected_map, certificate


def rotate_candidates(
    world_id: str, phrases: tuple[str, str, str, str]
) -> dict[str, str]:
    rotation = int(
        digest_text(f"{primary.SEED}:{world_id}:candidate-role-rotation")[:8], 16
    ) % 4
    rotated = phrases[rotation:] + phrases[:rotation]
    return dict(zip(primary.CANDIDATE_ROLES, rotated, strict=True))


def rebuild_world(
    source_world: Mapping[str, Any], phrases: tuple[str, str, str, str], signature: tuple[int, ...]
) -> dict[str, Any]:
    world = dict(source_world)
    candidates = rotate_candidates(str(world["world_id"]), phrases)
    world["lexicon_bank_id"] = f"{world['split']}_{LEXICON_VERSION}"
    world["candidate_answers"] = candidates
    world["candidate_identity_sha256"] = digest_json(candidates)
    world["correct_candidate_role"] = "queried_belief"
    world["correct_candidate_string"] = candidates["queried_belief"]
    world["candidate_interface_signature"] = list(signature)
    world["candidate_interface_signature_sha256"] = digest_json(list(signature))
    return world


def final_query(prompt: str) -> str:
    parts = prompt.rsplit("\n\n", 2)
    if len(parts) != 3 or parts[-1] != "Answer:" or not parts[-2].startswith("Question:"):
        raise DualInterfaceCorpusError("prompt does not have the frozen final-query boundary")
    return parts[-2]


def row_interface_metadata(
    tokenizers: Mapping[str, Any],
    prompt: str,
    candidates: Mapping[str, str],
    *,
    expected_signature: Sequence[int],
) -> tuple[dict[str, Any], list[int]]:
    """Recompute all sixteen exact interface dimensions for one actual row."""

    metadata: dict[str, Any] = {}
    signature: list[int] = []
    for analysis_id in sorted(tokenizers):
        tokenizer = tokenizers[analysis_id]
        model_record: dict[str, Any] = {"interfaces": {}}
        for interface in dual.INTERFACES:
            boundary = dual.render_boundary(tokenizer, prompt, interface)
            interface_record: dict[str, Any] = {
                "prefix_token_count": len(boundary.token_ids),
                "prefix_sha256": digest_json(list(boundary.token_ids)),
                "candidate_separator_repr": repr(boundary.candidate_separator),
                "candidate_separator_sha256": digest_text(boundary.candidate_separator),
                "chat_template_sha256": boundary.template_sha256,
                "assistant_postfix_sha256": boundary.assistant_postfix_sha256,
                "terminations": {},
            }
            phrases = [str(candidates[role]) for role in primary.CANDIDATE_ROLES]
            for termination in dual.TERMINATIONS:
                suffixes = dual.candidate_suffixes(
                    tokenizer,
                    boundary,
                    phrases,
                    termination,
                    batch_size=4,
                )
                counts = {
                    role: len(value)
                    for role, value in zip(primary.CANDIDATE_ROLES, suffixes, strict=True)
                }
                if len(set(counts.values())) != 1:
                    raise DualInterfaceCorpusError(
                        f"{analysis_id}/{interface}/{termination}: unequal candidates: {counts}"
                    )
                common = next(iter(counts.values()))
                signature.append(common)
                interface_record["terminations"][termination] = {
                    "candidate_role_token_counts": counts,
                    "candidate_role_suffix_sha256": {
                        role: digest_json(list(value))
                        for role, value in zip(
                            primary.CANDIDATE_ROLES, suffixes, strict=True
                        )
                    },
                    "common_candidate_token_count": common,
                    "all_four_candidates_equal_length": True,
                    "all_four_candidate_boundaries_valid": True,
                }
            model_record["interfaces"][interface] = interface_record
        metadata[analysis_id] = model_record
    if len(signature) != 16:
        raise DualInterfaceCorpusError(f"internal interface signature width {len(signature)} != 16")
    expected = [int(value) for value in expected_signature]
    if signature != expected:
        raise DualInterfaceCorpusError(
            "actual row signature changed from its tokenizer-only feasibility cell: "
            f"observed={signature}, expected={expected}"
        )
    return metadata, signature


def _assert_power_plan(power: Mapping[str, Any]) -> None:
    selected = power.get("selected_split_sizes", {})
    expected = {
        "discovery_worlds": 120,
        "validation_worlds": 60,
        "locked_test_worlds": 180,
        "total_worlds": 360,
    }
    for key, value in expected.items():
        if selected.get(key) != value:
            raise DualInterfaceCorpusError(
                f"power plan {key}={selected.get(key)!r}, expected {value}"
            )
    if power.get("scoring_authorized") is not False:
        raise DualInterfaceCorpusError("power plan must remain scoring_authorized=false")


def _source_record(repo: Path, path: Path, **extra: Any) -> dict[str, Any]:
    return {"path": str(path.relative_to(repo)), "sha256": sha256(path), **extra}


def build_bundle(
    repo: Path,
    output_dir: Path,
    panel_path: Path,
    power_path: Path,
    source_bundle_dir: Path,
    feasibility_path: Path,
) -> dict[str, Any]:
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    power = json.loads(power_path.read_text(encoding="utf-8"))
    feasibility = json.loads(feasibility_path.read_text(encoding="utf-8"))
    _assert_power_plan(power)
    if feasibility.get("schema_version") != dual.SCHEMA_VERSION:
        raise DualInterfaceCorpusError("feasibility audit schema changed")
    if feasibility.get("summary", {}).get("overall_capacity_requirement_passed") is not True:
        raise DualInterfaceCorpusError("feasibility audit did not pass capacity")
    if feasibility.get("model_inference_performed") is not False:
        raise DualInterfaceCorpusError("feasibility source must remain tokenizer-only")
    if feasibility.get("method", {}).get("signature_dimensions") != list(
        INTERFACE_SIGNATURE_DIMENSIONS
    ):
        raise DualInterfaceCorpusError("feasibility signature dimension order changed")

    source_decision_path = source_bundle_dir / "manifest_decision.json"
    source_corpus_path = source_bundle_dir / "fresh_controlled_corpus.jsonl"
    source_split_path = source_bundle_dir / "world_split_manifest.jsonl"
    source_banks_path = source_bundle_dir / "candidate_phrase_banks.json"
    source_notes_path = source_bundle_dir / "notes.txt"
    for path in (
        source_decision_path,
        source_corpus_path,
        source_split_path,
        source_banks_path,
        source_notes_path,
    ):
        if not path.is_file():
            raise DualInterfaceCorpusError(f"source bundle file missing: {path}")
    feasibility_sources = feasibility.get("source_inputs", {})
    expected_source_hashes = {
        "frozen_model_panel": panel_path,
        "fresh_controlled_corpus": source_corpus_path,
        "candidate_phrase_banks": source_banks_path,
    }
    for label, path in expected_source_hashes.items():
        if feasibility_sources.get(label, {}).get("sha256") != sha256(path):
            raise DualInterfaceCorpusError(
                f"feasibility audit no longer binds current {label} bytes"
            )

    source_decision = json.loads(source_decision_path.read_text(encoding="utf-8"))
    source_rows = read_jsonl(source_corpus_path)
    source_worlds = read_jsonl(source_split_path)
    if len(source_rows) != 2880 or len(source_worlds) != 360:
        raise DualInterfaceCorpusError("source corpus must contain exactly 2,880 rows/360 worlds")
    source_world_by_id = {str(world["world_id"]): world for world in source_worlds}
    if len(source_world_by_id) != 360:
        raise DualInterfaceCorpusError("source world IDs are not unique")
    source_rows_by_cell = {str(row["cell_id"]): row for row in source_rows}
    if len(source_rows_by_cell) != 2880:
        raise DualInterfaceCorpusError("source cell IDs are not unique")

    tokenizers = primary.load_panel_tokenizers(repo, panel)
    if tuple(sorted(tokenizers)) != EXPECTED_TOKENIZER_IDS:
        raise DualInterfaceCorpusError(
            f"frozen tokenizer identity set changed: {sorted(tokenizers)}"
        )

    selections: dict[str, list[tuple[str, str, str, str]]] = {}
    signatures: dict[str, dict[tuple[str, ...], tuple[int, ...]]] = {}
    selection_audits: dict[str, Any] = {}
    for split, count in primary.SPLIT_SIZES.items():
        source_targets = [
            {
                "world_id": str(world["world_id"]),
                "correct_candidate_string": str(world["correct_candidate_string"]),
            }
            for world in sorted(
                (world for world in source_worlds if world.get("split") == split),
                key=lambda world: int(world["split_index"]),
            )
        ]
        selections[split], signatures[split], selection_audits[split] = (
            allocate_max_correct_string_preserving_quadruples(
                split, feasibility, source_targets
            )
        )
        if len(selections[split]) != count:
            raise DualInterfaceCorpusError(f"{split}: selected world count changed")

    runs = primary.fractional_factorial_runs()
    if primary.validate_fractional_factorial(runs):
        raise DualInterfaceCorpusError("source L8 fractional design no longer validates")
    new_worlds: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    phrase_banks: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_weights_loaded": False,
        "model_execution_performed": False,
        "training_performed": False,
        "parameter_updates_performed": False,
        "selection_uses_model_outputs": False,
        "external_preregistration": False,
        "signature_dimensions": list(INTERFACE_SIGNATURE_DIMENSIONS),
        "banks": {},
    }
    correct_string_changed = Counter()
    for split, count in primary.SPLIT_SIZES.items():
        records = []
        for group in selections[split]:
            records.append(
                {"phrases": list(group), "signature": list(signatures[split][group])}
            )
        phrase_banks["banks"][split] = {
            "lexicon_bank_id": f"{split}_{LEXICON_VERSION}",
            "component_vocabulary": primary.CANDIDATE_COMPONENTS[split],
            "selected_quadruples": [record["phrases"] for record in records],
            "selected_quadruple_records": records,
            "audit": selection_audits[split],
        }
        for split_index in range(count):
            world_id = f"ACL27-{primary.SPLIT_CODES[split]}-{split_index + 1:03d}"
            source_world = source_world_by_id.get(world_id)
            if source_world is None:
                raise DualInterfaceCorpusError(f"source world missing: {world_id}")
            group = selections[split][split_index]
            world = rebuild_world(source_world, group, signatures[split][group])
            new_worlds.append(world)
            correct_string_changed[split] += int(
                world["correct_candidate_string"]
                != source_world["correct_candidate_string"]
            )
            for run in runs:
                cell_id = f"{world_id}__FF{run['run']:02d}"
                source_row = source_rows_by_cell.get(cell_id)
                if source_row is None:
                    raise DualInterfaceCorpusError(f"source cell missing: {cell_id}")
                prompt = primary.render_prompt(world, run["factors"])
                query = final_query(prompt)
                if query != final_query(str(source_row["prompt"])):
                    raise DualInterfaceCorpusError(f"{cell_id}: final query changed")
                metadata, observed_signature = row_interface_metadata(
                    tokenizers,
                    prompt,
                    world["candidate_answers"],
                    expected_signature=world["candidate_interface_signature"],
                )
                new_rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "build_id": BUILD_ID,
                        "artifact_status": ARTIFACT_STATUS,
                        "claim_eligible": False,
                        "scoring_authorized": False,
                        "model_weights_loaded": False,
                        "model_execution_performed": False,
                        "training_performed": False,
                        "parameter_updates_performed": False,
                        "external_preregistration": False,
                        "selection_uses_model_outputs": False,
                        "cell_id": cell_id,
                        "world_id": world_id,
                        "split": split,
                        "template_family": world["template_family"],
                        "lexicon_bank_id": world["lexicon_bank_id"],
                        "topology": world["topology"],
                        "fractional_run": run["run"],
                        "fractional_base_bits": run["base_bits"],
                        "factors": run["factors"],
                        "queried_agent": world["queried_agent"],
                        "other_agent": world["other_agent"],
                        "moving_agent": world["moving_agent"],
                        "target_object": world["target_object"],
                        "irrelevant_object": world["irrelevant_object"],
                        "candidate_answers": world["candidate_answers"],
                        "candidate_identity_sha256": world["candidate_identity_sha256"],
                        "candidate_role_order": list(primary.CANDIDATE_ROLES),
                        "correct_candidate_role": "queried_belief",
                        "correct_candidate_string": world["correct_candidate_string"],
                        "final_query": query,
                        "final_query_sha256": digest_text(query),
                        "prompt": prompt,
                        "prompt_sha256": digest_text(prompt),
                        "tokenization_contract": (
                            primary.TOKENIZATION_CONTRACT
                        ),
                        "terminated_tokenization_contract": (
                            primary.TERMINATED_TOKENIZATION_CONTRACT
                        ),
                        "interface_signature_dimensions": list(
                            INTERFACE_SIGNATURE_DIMENSIONS
                        ),
                        "candidate_interface_signature": observed_signature,
                        "candidate_interface_signature_sha256": digest_json(
                            observed_signature
                        ),
                        # Keep the primary scorer's frozen panel schema as a
                        # compatibility view, while retaining the richer
                        # 16-D interface audit above.  The raw/newline arm is
                        # the canonical terminated suffix used by the scorer.
                        "tokenization_by_model": {
                            model_id: {
                                **metadata[model_id],
                                "prompt_prefix_stable": True,
                                "candidate_role_plus_newline_token_counts": dict(
                                    metadata[model_id]["interfaces"]["raw_causal"]
                                    ["terminations"]["newline_terminator"]
                                    ["candidate_role_token_counts"]
                                ),
                            }
                            for model_id in EXPECTED_TOKENIZER_IDS
                        },
                    }
                )

    if len(new_worlds) != 360 or len(new_rows) != 2880:
        raise DualInterfaceCorpusError("internal output cardinality mismatch")

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "dual_interface_balanced_corpus.jsonl"
    split_path = output_dir / "world_split_manifest.jsonl"
    banks_path = output_dir / "candidate_phrase_banks.json"
    notes_path = output_dir / "notes.txt"
    decision_path = output_dir / "manifest_decision.json"
    atomic_write_bytes(corpus_path, _bytes_jsonl(new_rows))
    atomic_write_bytes(split_path, _bytes_jsonl(new_worlds))
    atomic_write_bytes(banks_path, _bytes_json(phrase_banks))
    notes = (
        "ACL 2027 dual-interface-balanced fresh controlled corpus\n"
        "Purpose: preserve the existing 360-world semantic/L8 design while deterministically "
        "regrouping only curated candidate phrases by exact tokenizer signature.\n"
        "Exact contract: four frozen local tokenizers x raw causal/official chat template x "
        "no terminator/newline = 16 dimensions; all four candidates are equal length and have "
        "an exact, nonempty joint boundary in every dimension for every one of 2,880 rows.\n"
        "Selection inputs: curated phrase pools and tokenizer signatures only; no model weights, "
        "logits, generations, labels from model behavior, training, or parameter updates.\n"
        "Correctness: queried-belief remains the correct semantic role. Candidate strings must be "
        "regrouped to achieve the interface contract and are therefore not promised to retain the "
        "source world's old lexical answer string.\n"
        "Status: local design draft, claim_eligible=false, scoring_authorized=false.\n"
    )
    atomic_write_bytes(notes_path, notes.encode("utf-8"))

    source_contracts = {
        "builder_script": _source_record(repo, Path(__file__).resolve()),
        "base_corpus_builder_script": _source_record(
            repo, Path(primary.__file__).resolve()
        ),
        "feasibility_auditor_script": _source_record(
            repo, Path(dual.__file__).resolve()
        ),
        "frozen_model_panel": _source_record(repo, panel_path),
        "gate_c_power_plan": _source_record(repo, power_path),
        "source_manifest_decision": _source_record(repo, source_decision_path),
        "source_fresh_controlled_corpus": _source_record(
            repo, source_corpus_path, rows=len(source_rows)
        ),
        "source_world_split_manifest": _source_record(
            repo, source_split_path, rows=len(source_worlds)
        ),
        "source_candidate_phrase_banks": _source_record(repo, source_banks_path),
        "source_notes": _source_record(repo, source_notes_path),
        "dual_interface_feasibility_audit": _source_record(repo, feasibility_path),
    }
    split_sets = {
        split: {
            "world_ids": sorted(
                str(world["world_id"]) for world in new_worlds if world["split"] == split
            ),
            "template_families": sorted(
                {
                    str(world["template_family"])
                    for world in new_worlds
                    if world["split"] == split
                }
            ),
            "lexicon_bank_ids": sorted(
                {
                    str(world["lexicon_bank_id"])
                    for world in new_worlds
                    if world["split"] == split
                }
            ),
        }
        for split in primary.SPLIT_SIZES
    }
    decision: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_type": "acl2027_dual_interface_balanced_controlled_corpus_bundle",
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_weights_loaded": False,
        "model_execution_performed": False,
        "training_performed": False,
        "parameter_updates_performed": False,
        "selection_uses_model_outputs": False,
        "external_preregistration": False,
        "inference_only_future_use": True,
        "seed": SEED,
        "source_contracts": source_contracts,
        "source_design_preservation": {
            "world_ids_preserved": True,
            "split_membership_preserved": True,
            "split_sizes_preserved": dict(primary.SPLIT_SIZES),
            "template_families_preserved": True,
            "topologies_preserved": True,
            "actor_and_object_identities_preserved": True,
            "fractional_factorial_and_factors_preserved": True,
            "final_queries_preserved": True,
            "correct_candidate_role_preserved": True,
            "correct_candidate_role": "queried_belief",
            "semantic_answer_preserved_worlds": 360,
            "semantic_answer_preserved_rate": 1.0,
            "candidate_lexical_strings_regrouped": True,
            "exact_correct_string_preserved_worlds": 360
            - sum(correct_string_changed.values()),
            "exact_correct_string_preserved_rate": (
                360 - sum(correct_string_changed.values())
            )
            / 360,
            "worlds_with_changed_correct_candidate_string": dict(
                sorted(correct_string_changed.items())
            ),
            "unavoidable_exact_correct_string_changes": {
                split: selection_audits[split][
                    "unavoidable_exact_correct_string_changes"
                ]
                for split in primary.SPLIT_SIZES
            },
            "exact_correct_string_preservation_upper_bound": sum(
                selection_audits[split]["exact_correct_string_upper_bound"]
                for split in primary.SPLIT_SIZES
            ),
            "exact_correct_string_preservation_upper_bound_achieved": True,
        },
        "split_contract": {
            "independent_unit": "world",
            "sizes": dict(primary.SPLIT_SIZES),
            "total_worlds": 360,
            "split_sets": split_sets,
            "world_disjoint": True,
            "template_family_disjoint": True,
            "lexicon_bank_disjoint": True,
            "candidate_phrase_disjoint": True,
            "candidate_component_vocabulary_disjoint": True,
            "locked_test_used_for_selection": False,
        },
        "design": {
            "topologies": list(primary.TOPOLOGIES),
            "fractional_factorial": source_decision.get("design", {}).get(
                "fractional_factorial"
            ),
            "candidate_roles": list(primary.CANDIDATE_ROLES),
            "candidate_identity_fixed_within_world": True,
            "correct_candidate_role": "queried_belief",
        },
        "tokenization_contract": {
            "interfaces": list(dual.INTERFACES),
            "terminations": list(dual.TERMINATIONS),
            "tokenizer_analysis_ids": list(EXPECTED_TOKENIZER_IDS),
            "signature_dimensions": list(INTERFACE_SIGNATURE_DIMENSIONS),
            "signature_dimension_count": 16,
            "every_actual_row_recomputed": True,
            "prompt_must_be_exact_joint_prefix": True,
            "candidate_suffix_must_be_nonempty": True,
            "all_four_candidates_equal_in_every_signature_dimension": True,
            "official_chat_template_required": True,
            "model_weights_loaded": False,
        },
        "capacity": {
            split: selection_audits[split] for split in primary.SPLIT_SIZES
        },
        "outputs": {
            corpus_path.name: {"rows": len(new_rows), "sha256": sha256(corpus_path)},
            split_path.name: {"rows": len(new_worlds), "sha256": sha256(split_path)},
            banks_path.name: {"sha256": sha256(banks_path)},
            notes_path.name: {"sha256": sha256(notes_path)},
        },
        "authorization_boundary": (
            "This bundle is a tokenizer-only static design artifact. It loads no model "
            "weights, performs no inference or training, uses no model outputs for phrase "
            "selection, authorizes no scoring, and supplies no scientific gate verdict."
        ),
    }
    atomic_write_bytes(decision_path, _bytes_json(decision))
    return decision


def _resolve(repo: Path, value: Path) -> Path:
    return value if value.is_absolute() else repo / value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path(
            "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
        ),
    )
    parser.add_argument(
        "--power-plan",
        type=Path,
        default=Path("results/acl2027/gate_c_power_draft_20261120/power_plan.json"),
    )
    parser.add_argument(
        "--source-bundle",
        type=Path,
        default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"),
    )
    parser.add_argument(
        "--feasibility-audit",
        type=Path,
        default=Path(
            "results/acl2027/dual_interface_candidate_bank_feasibility_20261120/"
            "feasibility_audit.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/acl2027_dual_interface_balanced_corpus_draft_20261120"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    print(
        "Building a tokenizer-only 360-world corpus balanced over all sixteen "
        "raw/chat and termination signature dimensions; no model is executed.",
        flush=True,
    )
    decision = build_bundle(
        repo,
        _resolve(repo, args.output_dir),
        _resolve(repo, args.panel),
        _resolve(repo, args.power_plan),
        _resolve(repo, args.source_bundle),
        _resolve(repo, args.feasibility_audit),
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
