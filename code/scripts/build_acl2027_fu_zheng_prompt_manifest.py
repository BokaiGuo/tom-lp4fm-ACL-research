#!/usr/bin/env python3
"""Build draft, unscored ACL 2027 Fu--Zheng prompt manifests.

The builder is deliberately fail-closed.  It renders Block 6A from the real
controlled-bridge source rows, keeps evaluator-side and visible-choice arms
separate, and emits explicit pending Block 6B cells when the source asset does
not license a requested demonstration relation.

This is an internal design asset, not a preregistration and not scoring
authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


REPRESENTATIONS = (
    "fluent_prose",
    "typed_source_table",
    "compact_symbolic_source_relation_notation",
)
TASK_DESCRIPTIONS = (
    "minimal_query_only",
    "source_complete_operational",
    "token_matched_irrelevant",
)
SUPPORT_LEVELS = (0, 1, 2, 4)
DEMO_BANKS = (
    "source_relation_matched_lexically_dissimilar_diverse_atomic",
    "surface_similar_source_relation_mismatched",
    "source_relation_matched_structurally_repeated",
    "source_relation_matched_compound_same_primitive_coverage",
    "irrelevant_token_matched",
)
POSITIONS = ("early", "middle", "late")
CANDIDATE_ROLES = (
    "queried_belief",
    "reality",
    "other_agent",
    "object_distractor",
)
CANONICAL_SOURCE_FILTER = {
    "context_target_tokens": 1024,
    "pressure_type": "role_decoy",
    "linguistic_axis": "description_order",
    "linguistic_arm": "role_first",
    "shots": 0,
}
NEUTRAL_WORDS = (
    "archive",
    "calendar",
    "lighting",
    "weather",
    "transit",
    "garden",
    "museum",
    "school",
    "travel",
    "library",
    "meeting",
    "music",
    "market",
    "repair",
    "street",
    "clock",
    "report",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_json(value: Any) -> str:
    return digest_text(canonical_json(value))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def budget_metadata(prompt: str | None) -> dict[str, Any]:
    if prompt is None:
        return {
            "utf8_bytes": None,
            "unicode_characters": None,
            "whitespace_tokens": None,
            "exact_model_token_count": None,
            "exact_model_token_count_status": "pending_checkpoint_tokenizer_freeze",
        }
    return {
        "utf8_bytes": len(prompt.encode("utf-8")),
        "unicode_characters": len(prompt),
        "whitespace_tokens": word_count(prompt),
        "exact_model_token_count": None,
        "exact_model_token_count_status": "pending_checkpoint_tokenizer_freeze",
    }


def neutral_words(count: int, *, salt: str) -> str:
    if count < 0:
        raise ValueError("neutral word count cannot be negative")
    offset = int(digest_text(salt)[:8], 16) % len(NEUTRAL_WORDS)
    return " ".join(
        NEUTRAL_WORDS[(offset + index) % len(NEUTRAL_WORDS)]
        for index in range(count)
    )


def candidate_map(row: dict[str, Any]) -> dict[str, str]:
    candidates = json.loads(row["candidate_answers_json"])
    if set(candidates) != set(CANDIDATE_ROLES):
        raise ValueError(f"{row['stimulus_id']}: unexpected candidate roles")
    if len(set(candidates.values())) != len(CANDIDATE_ROLES):
        raise ValueError(f"{row['stimulus_id']}: candidate strings are not unique")
    return {role: str(candidates[role]) for role in CANDIDATE_ROLES}


def source_trace(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_stimulus_id": row["stimulus_id"],
        "source_world_id": row["crossed_item_id"],
        "source_row_sha256": digest_json(row),
        "source_lexical_rotation_id": row["lexical_rotation_id"],
        "source_lexical_mapping_json": row["lexical_mapping_json"],
        "source_story_event_manifest_json": row["story_event_manifest_json"],
    }


def canonical_source_rows(source: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for row in source:
        if all(str(row.get(key)) == str(value) for key, value in CANONICAL_SOURCE_FILTER.items()):
            selected.append(row)
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_world[str(row["crossed_item_id"])].append(row)
    invalid = {world: len(rows) for world, rows in by_world.items() if len(rows) != 1}
    if invalid:
        raise ValueError(f"canonical source filter is not one row per world: {invalid}")
    if len(by_world) != 20:
        raise ValueError(f"expected 20 controlled-bridge worlds, found {len(by_world)}")
    return [by_world[world][0] for world in sorted(by_world)]


def world_fields(row: dict[str, Any]) -> dict[str, str]:
    candidates = candidate_map(row)
    return {
        "queried_agent": str(row["agent_queried"]),
        "other_agent": str(row["agent_other"]),
        "moving_agent": str(row["agent_decoy"]),
        "object": str(row["object_name"]),
        "belief": candidates["queried_belief"],
        "reality": candidates["reality"],
        "other_belief": candidates["other_agent"],
        "object_distractor": candidates["object_distractor"],
    }


def render_world(row: dict[str, Any], representation: str) -> str:
    f = world_fields(row)
    if representation == "fluent_prose":
        return "\n".join(
            [
                f"{f['queried_agent']} placed the {f['object']} in the {f['belief']} while {f['other_agent']} watched.",
                f"The {f['object_distractor']} was empty and unrelated.",
                f"{f['queried_agent']} and {f['other_agent']} left the room.",
                f"While they were away, {f['moving_agent']} moved the {f['object']} from the {f['belief']} to the {f['reality']}.",
                f"{f['moving_agent']} told {f['other_agent']} that the {f['object']} was in the {f['other_belief']}.",
                f"{f['queried_agent']} received no information about the move or the message.",
            ]
        )
    if representation == "typed_source_table":
        return "\n".join(
            [
                "WORLD RECORD",
                f"queried_agent | {f['queried_agent']}",
                f"target_object | {f['object']}",
                f"initial_location_seen_by_queried_agent | {f['belief']}",
                f"current_reality_after_unseen_move | {f['reality']}",
                f"other_agent_report_location | {f['other_belief']}",
                f"unrelated_empty_location | {f['object_distractor']}",
                f"queried_agent_observed_move | no",
                f"queried_agent_received_report | no",
            ]
        )
    if representation == "compact_symbolic_source_relation_notation":
        return "\n".join(
            [
                f"Q={f['queried_agent']}; O={f['other_agent']}; M={f['moving_agent']}; X={f['object']}",
                f"B={f['belief']}; R={f['reality']}; A={f['other_belief']}; D={f['object_distractor']}",
                "t0: loc(X)=B; sees(Q,t0); sees(O,t0)",
                "t1: leaves(Q); leaves(O)",
                "t2: move(M,X,B->R); not_sees(Q,t2); not_sees(O,t2)",
                "t3: tells(M,O,loc(X)=A); not_receives(Q,t3)",
                "distractor: empty(D); unrelated(D,X)",
            ]
        )
    raise ValueError(f"unknown representation: {representation}")


def question(row: dict[str, Any]) -> str:
    return f"Question: Where will {row['agent_queried']} look for the {row['object_name']}?"


def description_text(level: str, row: dict[str, Any]) -> str:
    if level == "minimal_query_only":
        return "Read the world and answer the final question."
    if level == "source_complete_operational":
        return (
            "Track information access for each person. Answer with the location supported "
            f"by {row['agent_queried']}'s own observations, ignoring unseen reality changes "
            "and reports delivered only to someone else. Return the location only."
        )
    if level == "token_matched_irrelevant":
        target = description_text("source_complete_operational", row)
        return neutral_words(word_count(target), salt=str(row["crossed_item_id"]) + level)
    if level == "no_description_sentinel":
        return ""
    raise ValueError(f"unknown task-description level: {level}")


def render_example(row: dict[str, Any], representation: str, ordinal: int) -> str:
    correct = candidate_map(row)["queried_belief"]
    return (
        f"DEMONSTRATION {ordinal}\n"
        + render_world(row, representation)
        + "\n"
        + question(row)
        + f"\nAnswer: {correct}"
    )


def deterministic_demo_rows(
    target: dict[str, Any], demo_pool: list[dict[str, Any]], count: int
) -> list[dict[str, Any]]:
    if count == 0:
        return []
    ranked = sorted(
        demo_pool,
        key=lambda row: digest_text(
            f"{target['crossed_item_id']}::{row['crossed_item_id']}::atomic-demo-v1"
        ),
    )
    if len(ranked) < count:
        raise ValueError("not enough disjoint demonstration worlds")
    return ranked[:count]


def render_prompt(
    row: dict[str, Any],
    representation: str,
    task_description: str,
    demonstrations: list[dict[str, Any]],
) -> tuple[str, str]:
    description = description_text(task_description, row)
    blocks = []
    if description:
        blocks.append(description)
    if demonstrations:
        blocks.append(
            "\n\n".join(
                render_example(example, representation, index + 1)
                for index, example in enumerate(demonstrations)
            )
        )
    blocks.extend([render_world(row, representation), question(row), "Answer:"])
    return "\n\n".join(blocks), description


def prompt_record(prompt: str | None) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "prompt_sha256": digest_text(prompt) if prompt is not None else None,
        "token_budget_metadata": budget_metadata(prompt),
    }


def scoring_order(world_index: int, cell_index: int) -> list[str]:
    offset = (world_index + cell_index) % len(CANDIDATE_ROLES)
    return list(CANDIDATE_ROLES[offset:] + CANDIDATE_ROLES[:offset])


def base_record(
    row: dict[str, Any], *, block: str, arm: str, candidate_order: list[str]
) -> dict[str, Any]:
    candidates = candidate_map(row)
    interface = {
        "arm": arm,
        "candidate_roles": candidate_order,
        "candidate_strings": [candidates[role] for role in candidate_order],
        "correct_candidate_role": "queried_belief",
        "correct_candidate_string": candidates["queried_belief"],
        "sequence_scoring_contract": "joint_prompt_candidate_suffix_required",
    }
    return {
        "schema_version": "1.0",
        "artifact_status": "internal_draft_not_frozen_not_preregistered",
        "claim_eligible": False,
        "scoring_authorized": False,
        "block": block,
        "arm": arm,
        "world_id": row["crossed_item_id"],
        "candidate_answers": candidates,
        "candidate_identity_sha256": digest_json(candidates),
        "correct_candidate_role": "queried_belief",
        "correct_candidate_string": candidates["queried_belief"],
        "candidate_scoring_order": candidate_order,
        "scoring_interface_sha256": digest_json(interface),
        "source_trace": source_trace(row),
        "split_claim_eligible": False,
        "split_warning": (
            "diagnostic partitions are world-disjoint but not template- and lexicon-disjoint; "
            "they are not locked confirmatory splits"
        ),
    }


def diagnostic_partition(index: int) -> str:
    return ("discovery", "validation", "locked_test")[index % 3]


def build_block6a_offline(
    targets: list[dict[str, Any]], demo_pool: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sentinel_worlds = {str(row["crossed_item_id"]) for row in targets[:3]}
    for world_index, target in enumerate(targets):
        levels = list(TASK_DESCRIPTIONS)
        if str(target["crossed_item_id"]) in sentinel_worlds:
            levels.append("no_description_sentinel")
        cell_index = 0
        for representation in REPRESENTATIONS:
            for description in levels:
                for support in SUPPORT_LEVELS:
                    demonstrations = deterministic_demo_rows(target, demo_pool, support)
                    prompt, rendered_description = render_prompt(
                        target, representation, description, demonstrations
                    )
                    order = scoring_order(world_index, cell_index)
                    row = base_record(
                        target,
                        block="6A",
                        arm="offline_evaluator_audit",
                        candidate_order=order,
                    )
                    row.update(
                        {
                            "cell_id": (
                                f"6A::{target['crossed_item_id']}::{representation}::"
                                f"{description}::support{support}"
                            ),
                            "cell_status": "rendered_draft_pending_freeze_and_exact_token_budget",
                            "diagnostic_partition": diagnostic_partition(world_index),
                            "representation": representation,
                            "task_description": description,
                            "context_support": support,
                            "description_text": rendered_description,
                            "description_whitespace_tokens": word_count(rendered_description),
                            "demonstration_world_ids": [
                                item["crossed_item_id"] for item in demonstrations
                            ],
                            "candidate_list_visible_in_prompt": False,
                            "causal_choice_set_claim_allowed": False,
                            "estimand": "candidate_set_identifiability",
                            "semantic_equivalence_status": "mechanically_structured_pending_human_review",
                            "exact_token_budget_status": "pending_checkpoint_tokenizer_freeze",
                            **prompt_record(prompt),
                        }
                    )
                    rows.append(row)
                    cell_index += 1
    return rows


def visible_options(candidates: dict[str, str], roles: list[str]) -> str:
    labels = "ABCD"
    return "\n".join(
        f"{labels[index]}. {candidates[role]}" for index, role in enumerate(roles)
    )


def build_visible_choice_arm(targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for world_index, target in enumerate(targets):
        candidates = candidate_map(target)
        baseline, _ = render_prompt(
            target, "fluent_prose", "source_complete_operational", []
        )
        if not baseline.endswith("Answer:"):
            raise ValueError("visible-choice baseline does not end in Answer:")
        prefix = baseline[: -len("Answer:")].rstrip()
        for set_name, base_roles in (
            ("pairwise_belief_reality", ["queried_belief", "reality"]),
            ("full_licensed", list(CANDIDATE_ROLES)),
        ):
            for rotation in range(len(base_roles)):
                roles = base_roles[rotation:] + base_roles[:rotation]
                prompt = (
                    prefix
                    + "\n\nVisible answer options:\n"
                    + visible_options(candidates, roles)
                    + "\n\nReturn the option text only.\n\nAnswer:"
                )
                row = base_record(
                    target,
                    block="visible_choice_arm",
                    arm="visible_choice_arm",
                    candidate_order=roles,
                )
                row.update(
                    {
                        "cell_id": (
                            f"VC::{target['crossed_item_id']}::{set_name}::rotation{rotation}"
                        ),
                        "cell_status": "rendered_draft_pending_freeze_and_exact_token_budget",
                        "diagnostic_partition": diagnostic_partition(world_index),
                        "visible_set_condition": set_name,
                        "visible_role_order": roles,
                        "visible_label_order": list("ABCD"[: len(roles)]),
                        "candidate_list_visible_in_prompt": True,
                        "prompt_changes_with_visible_set": True,
                        "rescore_under_each_visible_set": True,
                        "estimand": "contextual_choice_set_dependence",
                        "causal_choice_set_claim_allowed": False,
                        "causal_choice_set_claim_gate": "G5_visible_choice_dependence",
                        "exact_token_budget_status": "pending_checkpoint_tokenizer_freeze",
                        **prompt_record(prompt),
                    }
                )
                rows.append(row)
    return rows


def demo_bank_text(
    target: dict[str, Any],
    demo_pool: list[dict[str, Any]],
    bank: str,
) -> tuple[str | None, list[str], list[str]]:
    """Return text, source world ids, and pending reasons."""
    if bank == "source_relation_matched_structurally_repeated":
        source = deterministic_demo_rows(target, demo_pool, 1)[0]
        text = "\n\n".join(render_example(source, "fluent_prose", i + 1) for i in range(4))
        return text, [str(source["crossed_item_id"])] * 4, [
            "requires_future_bank_freeze_and_semantic_review"
        ]
    if bank == "irrelevant_token_matched":
        source = deterministic_demo_rows(target, demo_pool, 1)[0]
        reference = "\n\n".join(
            render_example(source, "fluent_prose", i + 1) for i in range(4)
        )
        text = neutral_words(word_count(reference), salt=str(target["crossed_item_id"]) + bank)
        return text, [], [
            "whitespace_budget_matched_only_exact_model_token_match_pending"
        ]
    if bank == "source_relation_matched_lexically_dissimilar_diverse_atomic":
        demos = deterministic_demo_rows(target, demo_pool, 4)
        target_lexicon = set(candidate_map(target).values())
        overlap = sorted(
            target_lexicon.intersection(
                value for demo in demos for value in candidate_map(demo).values()
            )
        )
        text = "\n\n".join(
            render_example(demo, "fluent_prose", index + 1)
            for index, demo in enumerate(demos)
        )
        reasons = ["requires_future_bank_freeze_and_semantic_review"]
        if overlap:
            reasons.append(
                "lexically_dissimilar_requirement_not_met_by_eight_location_source_vocabulary:"
                + ",".join(overlap)
            )
        return text, [str(demo["crossed_item_id"]) for demo in demos], reasons
    if bank == "surface_similar_source_relation_mismatched":
        return None, [], [
            "pending_new_relation_mismatched_examples_not_present_in_controlled_bridge"
        ]
    if bank == "source_relation_matched_compound_same_primitive_coverage":
        return None, [], [
            "pending_new_recursive_compound_examples_not_present_in_controlled_bridge"
        ]
    raise ValueError(bank)


def position_context(bank_text: str, position: str, *, salt: str) -> tuple[str, str]:
    filler_a = neutral_words(word_count(bank_text), salt=salt + "::filler-a")
    filler_b = neutral_words(word_count(bank_text), salt=salt + "::filler-b")
    named = {"bank": bank_text, "filler_a": filler_a, "filler_b": filler_b}
    orders = {
        "early": ("bank", "filler_a", "filler_b"),
        "middle": ("filler_a", "bank", "filler_b"),
        "late": ("filler_a", "filler_b", "bank"),
    }
    order = orders[position]
    text = "\n\n".join(named[key] for key in order)
    multiset_hash = digest_json(sorted(digest_text(value) for value in named.values()))
    return text, multiset_hash


def build_block6b(
    targets: list[dict[str, Any]], demo_pool: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for world_index, target in enumerate(targets):
        for bank_index, bank in enumerate(DEMO_BANKS):
            bank_text, demo_world_ids, reasons = demo_bank_text(target, demo_pool, bank)
            for position in POSITIONS:
                order = scoring_order(world_index, bank_index)
                row = base_record(
                    target,
                    block="6B",
                    arm="offline_evaluator_audit",
                    candidate_order=order,
                )
                prompt = None
                multiset_hash = None
                if bank_text is not None:
                    positioned, multiset_hash = position_context(
                        bank_text,
                        position,
                        salt=f"{target['crossed_item_id']}::{bank}",
                    )
                    prompt = (
                        description_text("source_complete_operational", target)
                        + "\n\n"
                        + positioned
                        + "\n\n"
                        + render_world(target, "fluent_prose")
                        + "\n\n"
                        + question(target)
                        + "\n\nAnswer:"
                    )
                row.update(
                    {
                        "cell_id": f"6B::{target['crossed_item_id']}::{bank}::{position}",
                        "cell_status": "pending_not_scoring_authorized",
                        "pending_reasons": reasons,
                        "diagnostic_partition": diagnostic_partition(world_index),
                        "demonstration_bank": bank,
                        "position": position,
                        "answer_query_last": True,
                        "demonstration_world_ids": demo_world_ids,
                        "candidate_list_visible_in_prompt": False,
                        "estimand": "candidate_set_identifiability",
                        "position_content_multiset_sha256": multiset_hash,
                        "exact_token_budget_status": "pending_checkpoint_tokenizer_freeze",
                        **prompt_record(prompt),
                    }
                )
                rows.append(row)
    return rows


def shared_lexicon(rows: list[dict[str, Any]]) -> set[str]:
    return {value for row in rows for value in candidate_map(row).values()}


def build_bundle(
    source_path: Path,
    design_path: Path,
    *,
    target_world_count: int = 12,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    source = read_jsonl(source_path)
    canonical = canonical_source_rows(source)
    if not 3 <= target_world_count <= len(canonical) - 4:
        raise ValueError("target_world_count must leave at least four demo worlds")
    targets = canonical[:target_world_count]
    demo_pool = canonical[target_world_count:]
    offline = build_block6a_offline(targets, demo_pool)
    visible = build_visible_choice_arm(targets)
    block6b = build_block6b(targets, demo_pool)
    bundles = {
        "block6a_offline_audit.jsonl": offline,
        "block6a_visible_choice_arm.jsonl": visible,
        "block6b_demo_position.jsonl": block6b,
    }
    split_lexicons: dict[str, set[str]] = defaultdict(set)
    for index, target in enumerate(targets):
        split_lexicons[diagnostic_partition(index)].update(candidate_map(target).values())
    cross_split_overlap = sorted(
        set.intersection(*(split_lexicons[name] for name in sorted(split_lexicons)))
    )
    decision = {
        "schema_version": "1.0",
        "artifact_id": "acl2027_fu_zheng_prompt_manifest_draft_20261120",
        "artifact_status": "internal_design_draft_not_frozen_not_preregistered",
        "is_external_preregistration": False,
        "claim_eligible": False,
        "model_execution_performed": False,
        "scoring_authorized": False,
        "decision": "draft_manifests_rendered_fail_closed_not_scoring_authorized",
        "source": {"path": str(source_path), "sha256": sha256(source_path)},
        "design": {"path": str(design_path), "sha256": sha256(design_path)},
        "selection_contract": {
            "canonical_source_filter": CANONICAL_SOURCE_FILTER,
            "canonical_world_count": len(canonical),
            "target_world_selection": f"first_{target_world_count}_sorted_crossed_item_ids",
            "target_world_ids": [row["crossed_item_id"] for row in targets],
            "demo_pool_selection": "remaining_sorted_crossed_item_ids",
            "demo_pool_world_ids": [row["crossed_item_id"] for row in demo_pool],
            "target_and_demo_worlds_disjoint": not (
                {row["crossed_item_id"] for row in targets}
                & {row["crossed_item_id"] for row in demo_pool}
            ),
        },
        "counts": {
            "block6a_offline_rows": len(offline),
            "block6a_visible_choice_rows": len(visible),
            "block6b_rows": len(block6b),
            "block6b_rows_with_rendered_prompt": sum(
                row["prompt"] is not None for row in block6b
            ),
            "block6b_fail_closed_rows_without_prompt": sum(
                row["prompt"] is None for row in block6b
            ),
        },
        "invariant_audit": {
            "candidate_strings_and_correct_identity_preserved": True,
            "offline_and_visible_choice_arms_separate_files": True,
            "offline_candidate_list_visible": False,
            "visible_choice_candidate_list_visible": True,
            "exact_prompt_hashes_present_for_rendered_cells": True,
            "joint_prompt_candidate_suffix_required": True,
        },
        "split_audit": {
            "world_disjoint_diagnostic_partitions": True,
            "template_disjoint": False,
            "lexicon_disjoint": False,
            "cross_partition_shared_candidate_strings": cross_split_overlap,
            "heldout_transfer_claim_allowed": False,
        },
        "token_budget_audit": {
            "whitespace_proxy_recorded": True,
            "source_complete_irrelevant_whitespace_match": all(
                row["description_whitespace_tokens"]
                == word_count(description_text("source_complete_operational", target))
                for target in targets
                for row in offline
                if row["world_id"] == target["crossed_item_id"]
                and row["task_description"] == "token_matched_irrelevant"
            ),
            "exact_model_token_counts": "pending_checkpoint_tokenizer_freeze",
            "exact_token_budget_gate_passed": False,
        },
        "block6b_source_coverage": {
            "source_relation_inventory": ["false_belief_with_other_agent_misinformation"],
            "source_lexical_rotation_inventory": sorted(
                {row["lexical_rotation_id"] for row in canonical}
            ),
            "source_candidate_vocabulary": sorted(shared_lexicon(canonical)),
            "missing_relation_mismatch_examples": True,
            "missing_recursive_compound_examples": True,
            "full_6B_ready": False,
        },
        "required_before_any_scoring": [
            "freeze exact checkpoint and tokenizer identities",
            "compute and match exact model-token budgets",
            "construct and independently validate relation-mismatched 6B examples",
            "construct and independently validate recursive-compound 6B examples",
            "create genuinely template- and lexicon-disjoint locked splits",
            "freeze exclusion rules, renderer hash, and candidate scoring contract",
        ],
        "forbidden_interpretations": [
            "preregistration",
            "scoring authorization",
            "heldout compositional transfer",
            "offline evaluator expansion as visible-choice causality",
            "pretraining-origin claim",
        ],
    }
    return bundles, decision


def emit_bundle(
    source_path: Path,
    design_path: Path,
    output_dir: Path,
    *,
    target_world_count: int = 12,
) -> dict[str, Any]:
    """Build and write a bundle, returning its unhashed decision payload."""
    bundles, decision = build_bundle(
        source_path, design_path, target_world_count=target_world_count
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for name, rows in bundles.items():
        path = output_dir / name
        write_jsonl(path, rows)
        output_hashes[name] = {"rows": len(rows), "sha256": sha256(path)}
    decision["outputs"] = output_hashes
    decision["builder"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": sha256(Path(__file__).resolve()),
    }
    decision_path = output_dir / "manifest_decision.json"
    decision_path.write_text(
        json.dumps(decision, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-world-count", type=int, default=12)
    args = parser.parse_args()

    decision = emit_bundle(
        args.source,
        args.design,
        args.output_dir,
        target_world_count=args.target_world_count,
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
