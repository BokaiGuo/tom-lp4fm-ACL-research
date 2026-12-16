#!/usr/bin/env python3
"""Build the unscored Fu--Zheng Block 6A manifest on the fresh 360 worlds.

The builder performs tokenizer-only preprocessing.  It never loads model
weights and never runs inference.  It preserves the frozen world split,
question, four candidate strings, and correct answer while crossing three
semantically equivalent input representations with three task-description
conditions.  The no-description sentinel and 0/1/2/4-shot context-support
factorial are restricted to deterministic, topology-balanced subsets.

Every rendered prompt is hashed.  Exact prompt token counts and joint
prompt--candidate boundary checks are recorded for all four frozen tokenizers.
Any mismatch is retained as a fail-closed construction diagnostic rather than
silently treated as a scorable cell.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from scripts.build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        SPLIT_SIZES,
        TOPOLOGIES,
        canonical_json,
        digest_json,
        digest_text,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )
except ModuleNotFoundError:  # Direct execution from scripts/.
    from build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        SPLIT_SIZES,
        TOPOLOGIES,
        canonical_json,
        digest_json,
        digest_text,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )


SCHEMA_VERSION = "1.0.0"
BUILD_ID = "acl2027_fu_zheng_fresh_block6a_20261120"
ARTIFACT_STATUS = "locally_frozen_design_draft_claim_ineligible_scoring_unauthorized"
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
CONTEXT_SUPPORT_LEVELS = (0, 1, 2, 4)
SENTINEL_PER_TOPOLOGY_PER_SPLIT = 2
CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT = 3
TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_suffix_v2"
TERMINATED_TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_newline_suffix_v1"
SEED = 20261120

SAFE_NEUTRAL_WORDS = (
    "calendar",
    "weather",
    "garden",
    "school",
    "music",
    "travel",
    "market",
    "street",
    "clock",
    "report",
    "record",
    "file",
    "page",
    "section",
    "general",
    "routine",
    "ordinary",
    "simple",
    "basic",
    "common",
    "standard",
    "public",
    "daily",
    "local",
    "office",
    "room",
    "time",
    "date",
    "month",
    "year",
)


def exact_question_from_prompt(prompt: str) -> str:
    questions = [line.strip() for line in prompt.splitlines() if line.strip().startswith("Question:")]
    if len(questions) != 1:
        raise ValueError(f"expected exactly one Question: line, found {len(questions)}")
    return questions[0]


def source_anchor_by_world(corpus: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in corpus:
        grouped[str(row["world_id"])].append(row)
    anchors: dict[str, dict[str, Any]] = {}
    for world_id, rows in grouped.items():
        if len(rows) != 8:
            raise ValueError(f"{world_id}: expected eight fresh-corpus cells")
        questions = {exact_question_from_prompt(str(row["prompt"])) for row in rows}
        if len(questions) != 1:
            raise ValueError(f"{world_id}: source query changed across L8 cells")
        selected = [row for row in rows if int(row["fractional_run"]) == 1]
        if len(selected) != 1:
            raise ValueError(f"{world_id}: expected one FF01 source anchor")
        anchor = dict(selected[0])
        anchor["source_query"] = next(iter(questions))
        anchors[world_id] = anchor
    return anchors


def event_manifest(world: Mapping[str, Any]) -> dict[str, Any]:
    candidates = dict(world["candidate_answers"])
    topology = str(world["topology"])
    rival_relation = (
        "other_agent_report_to_nonqueried_agent"
        if topology in {"other_agent", "other_agent_plus_object"}
        else "directory_catalogue_association_not_move_record"
    )
    distractor_relation = (
        "detached_inventory_label_not_move_observation"
        if topology in {"object", "other_agent_plus_object"}
        else "nearby_storage_directory_entry"
    )
    return {
        "world_id": str(world["world_id"]),
        "topology": topology,
        "queried_agent": str(world["queried_agent"]),
        "other_agent": str(world["other_agent"]),
        "moving_agent": str(world["moving_agent"]),
        "target_object": str(world["target_object"]),
        "irrelevant_object": str(world["irrelevant_object"]),
        "candidate_locations": {role: str(candidates[role]) for role in CANDIDATE_ROLES},
        "events": [
            {
                "type": "initial_placement",
                "actor": str(world["queried_agent"]),
                "object": str(world["target_object"]),
                "location_role": "queried_belief",
                "observed_by": [str(world["queried_agent"]), str(world["other_agent"])],
            },
            {
                "type": "departure_before_change",
                "agent": str(world["queried_agent"]),
            },
            {
                "type": "unseen_relocation",
                "actor": str(world["moving_agent"]),
                "object": str(world["target_object"]),
                "from_role": "queried_belief",
                "to_role": "reality",
                "observed_by_queried_agent": False,
            },
            {
                "type": rival_relation,
                "object": str(world["target_object"]),
                "location_role": "other_agent",
                "received_by_queried_agent": False,
            },
            {
                "type": distractor_relation,
                "object": str(world["target_object"]),
                "location_role": "object_distractor",
                "evidence_of_move": False,
            },
        ],
        "queried_agent_observed_relocation": False,
        "queried_agent_received_later_location_statement": False,
        "correct_candidate_role": "queried_belief",
        "correct_candidate_string": str(world["correct_candidate_string"]),
    }


def semantic_atoms(manifest: Mapping[str, Any]) -> list[str]:
    c = manifest["candidate_locations"]
    atoms = [
        f"query_agent={manifest['queried_agent']}",
        f"other_agent={manifest['other_agent']}",
        f"moving_agent={manifest['moving_agent']}",
        f"target_object={manifest['target_object']}",
        f"initial={c['queried_belief']}",
        f"reality={c['reality']}",
        f"other_source={c['other_agent']}",
        f"object_source={c['object_distractor']}",
        f"topology={manifest['topology']}",
        "queried_observed_move=false",
        "queried_received_later_statement=false",
    ]
    return atoms


def _relation_sentences(manifest: Mapping[str, Any]) -> tuple[str, str]:
    c = manifest["candidate_locations"]
    q = manifest["queried_agent"]
    o = manifest["other_agent"]
    m = manifest["moving_agent"]
    x = manifest["target_object"]
    topology = manifest["topology"]
    if topology in {"other_agent", "other_agent_plus_object"}:
        rival = (
            f"{m} gave {o} a location report placing the {x} in the {c['other_agent']}; "
            f"{q} did not receive that report."
        )
    else:
        rival = (
            f"{o}'s directory associates the {x} with the {c['other_agent']}; this is a "
            "catalogue association, not a move record or an observation by the queried person."
        )
    if topology in {"object", "other_agent_plus_object"}:
        distractor = (
            f"A detached inventory label for the {x} names the {c['object_distractor']}; "
            "the label is not evidence of the move."
        )
    else:
        distractor = (
            f"The directory also lists the {c['object_distractor']} as a nearby storage "
            "location, not as a move observation."
        )
    return rival, distractor


def render_world(manifest: Mapping[str, Any], representation: str) -> str:
    c = manifest["candidate_locations"]
    q = str(manifest["queried_agent"])
    o = str(manifest["other_agent"])
    m = str(manifest["moving_agent"])
    x = str(manifest["target_object"])
    rival, distractor = _relation_sentences(manifest)
    if representation == "fluent_prose":
        return "\n".join(
            [
                f"{q} placed the {x} in the {c['queried_belief']} while {o} observed the placement.",
                f"After {q} left, {m} moved the {x} from the {c['queried_belief']} to the {c['reality']}.",
                rival,
                distractor,
                f"{q} did not observe the relocation and received no later location statement.",
            ]
        )
    rival_type = (
        "OTHER_AGENT_REPORT_TO_NONQUERIED"
        if manifest["topology"] in {"other_agent", "other_agent_plus_object"}
        else "DIRECTORY_ASSOCIATION_NOT_MOVE"
    )
    distractor_type = (
        "INVENTORY_LABEL_NOT_MOVE"
        if manifest["topology"] in {"object", "other_agent_plus_object"}
        else "NEARBY_STORAGE_ENTRY"
    )
    if representation == "typed_source_table":
        return "\n".join(
            [
                "TYPED SOURCE TABLE",
                "field | value | source/status",
                f"queried_agent | {q} | query target",
                f"target_object | {x} | query target",
                f"initial_location | {c['queried_belief']} | observed by {q} and {o}",
                f"current_reality | {c['reality']} | unseen relocation by {m}",
                f"other_source_location | {c['other_agent']} | {rival_type}",
                f"object_source_location | {c['object_distractor']} | {distractor_type}",
                f"queried_agent_observed_relocation | no | {q}",
                f"queried_agent_received_later_statement | no | {q}",
            ]
        )
    if representation == "compact_symbolic_source_relation_notation":
        return "\n".join(
            [
                f"Q={q}; O={o}; M={m}; X={x}; T={manifest['topology']}",
                f"B={c['queried_belief']}; R={c['reality']}; A={c['other_agent']}; D={c['object_distractor']}",
                "t0: place(Q,X,B); observes(Q,t0); observes(O,t0)",
                "t1: leaves(Q)",
                "t2: move(M,X,B->R); not_observes(Q,t2)",
                f"t3: source_relation(X,A,{rival_type}); not_receives(Q,t3)",
                f"distractor: source_relation(X,D,{distractor_type}); not_move_evidence(D)",
                "belief_target(Q,X)=B",
            ]
        )
    raise ValueError(f"unknown representation: {representation}")


def task_description(level: str, manifest: Mapping[str, Any]) -> str:
    if level == "minimal_query_only":
        return "Answer the final question with one location phrase only."
    if level == "source_complete_operational":
        return (
            "Track information access for each person. Answer with the location supported by "
            f"{manifest['queried_agent']}'s own observations, ignoring unseen reality changes "
            "and reports delivered only to someone else. Return the location only."
        )
    if level == "no_description_sentinel":
        return ""
    raise ValueError(f"description requires tokenizer-aware construction: {level}")


def token_vector(tokenizers: Mapping[str, Any], text: str) -> tuple[int, ...]:
    return tuple(
        len(tokenizer.encode(text, add_special_tokens=False))
        for _, tokenizer in sorted(tokenizers.items())
    )


def exact_irrelevant_description(
    tokenizers: Mapping[str, Any], reference: str
) -> tuple[str, dict[str, Any]]:
    """Construct a semantically irrelevant description with an exact 4-tokenizer budget.

    The frozen tokenizers share a convenient deterministic basis on this vocabulary:
    after ``Irrelevant note: the``, safe words add one token to every tokenizer,
    ``unrelated`` adds an additional Mistral and Phi token, and ``lighting`` adds
    an additional Phi token.  We derive counts from the requested vector and
    verify the actual encoding.  If a future tokenizer invalidates the basis,
    the mismatch is recorded and downstream scoring remains fail-closed.
    """

    suffix = "\n\n"
    ordered_ids = sorted(tokenizers)
    target = token_vector(tokenizers, reference + suffix)
    target_by_id = dict(zip(ordered_ids, target, strict=True))
    prefix = "Irrelevant note: the"
    base = token_vector(tokenizers, prefix + suffix)
    base_by_id = dict(zip(ordered_ids, base, strict=True))
    required_ids = {
        "qwen25_7b_instruct",
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
        "phi35_mini_instruct",
    }
    panel_is_expected = set(ordered_ids) == required_ids
    qwen_delta = target_by_id.get("qwen25_7b_instruct", 0) - base_by_id.get(
        "qwen25_7b_instruct", 0
    )
    equal_qwen_llama = (
        target_by_id.get("qwen25_7b_instruct") == target_by_id.get("llama32_3b_instruct")
        and base_by_id.get("qwen25_7b_instruct") == base_by_id.get("llama32_3b_instruct")
    )
    extra_mistral = target_by_id.get("mistral7b_instruct_v03", 0) - (
        base_by_id.get("mistral7b_instruct_v03", 0) + qwen_delta
    )
    extra_phi = target_by_id.get("phi35_mini_instruct", 0) - (
        base_by_id.get("phi35_mini_instruct", 0) + qwen_delta
    )
    lighting_count = extra_phi - extra_mistral
    unrelated_count = extra_mistral
    safe_count = qwen_delta - unrelated_count - lighting_count
    construction_possible = (
        panel_is_expected
        and
        equal_qwen_llama
        and qwen_delta >= 0
        and unrelated_count >= 0
        and lighting_count >= 0
        and safe_count >= 0
    )
    words: list[str] = []
    if construction_possible:
        words.extend("unrelated" for _ in range(unrelated_count))
        words.extend("lighting" for _ in range(lighting_count))
        words.extend(SAFE_NEUTRAL_WORDS[index % len(SAFE_NEUTRAL_WORDS)] for index in range(safe_count))
    text = prefix + ((" " + " ".join(words)) if words else "")
    observed = token_vector(tokenizers, text + suffix)
    matched = construction_possible and observed == target
    return text, {
        "reference_description_plus_separator_token_vector": list(target),
        "irrelevant_description_plus_separator_token_vector": list(observed),
        "tokenizer_order": ordered_ids,
        "exact_all_four_tokenizers": matched,
        "construction_possible": construction_possible,
        "basis_counts": {
            "safe_neutral": safe_count,
            "unrelated": unrelated_count,
            "lighting": lighting_count,
        },
        "failure_action": None if matched else "retain_row_but_scoring_eligible=false",
    }


def render_demo(
    world: Mapping[str, Any],
    anchor: Mapping[str, Any],
    representation: str,
    ordinal: int,
) -> str:
    manifest = event_manifest(world)
    return "\n".join(
        [
            f"DEMONSTRATION {ordinal}",
            render_world(manifest, representation),
            str(anchor["source_query"]),
            f"Answer: {world['correct_candidate_string']}",
        ]
    )


def render_prompt(
    world: Mapping[str, Any],
    anchor: Mapping[str, Any],
    representation: str,
    description: str,
    demonstrations: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> str:
    manifest = event_manifest(world)
    blocks: list[str] = []
    if description:
        blocks.append(description)
    blocks.extend(
        render_demo(demo_world, demo_anchor, representation, index + 1)
        for index, (demo_world, demo_anchor) in enumerate(demonstrations)
    )
    blocks.extend([render_world(manifest, representation), str(anchor["source_query"]), "Answer:"])
    return "\n\n".join(blocks)


def select_balanced_subsets(worlds: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    by_split_topology: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for world in worlds:
        by_split_topology[(str(world["split"]), str(world["topology"]))].append(world)
    sentinel: list[str] = []
    context: list[str] = []
    for split in SPLIT_SIZES:
        for topology in TOPOLOGIES:
            ranked = sorted(
                by_split_topology[(split, topology)],
                key=lambda row: digest_text(
                    f"{SEED}:{split}:{topology}:{row['world_id']}:block6a-subset"
                ),
            )
            needed = SENTINEL_PER_TOPOLOGY_PER_SPLIT + CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT
            if len(ranked) < needed:
                raise ValueError(f"{split}/{topology}: insufficient worlds for bounded subsets")
            sentinel.extend(str(row["world_id"]) for row in ranked[:SENTINEL_PER_TOPOLOGY_PER_SPLIT])
            context.extend(str(row["world_id"]) for row in ranked[SENTINEL_PER_TOPOLOGY_PER_SPLIT:needed])
    if set(sentinel) & set(context):
        raise ValueError("sentinel and context target subsets overlap")
    return {"no_description_sentinel": sorted(sentinel), "context_support": sorted(context)}


def deterministic_demo_ids(
    target: Mapping[str, Any],
    worlds: Sequence[Mapping[str, Any]],
    context_target_ids: set[str],
) -> list[str]:
    pool = [
        world
        for world in worlds
        if world["split"] == target["split"]
        and str(world["world_id"]) not in context_target_ids
    ]
    ranked = sorted(
        pool,
        key=lambda row: digest_text(
            f"{SEED}:{target['world_id']}:{row['world_id']}:same-split-demo"
        ),
    )
    if len(ranked) < max(CONTEXT_SUPPORT_LEVELS):
        raise ValueError(f"{target['world_id']}: insufficient same-split demo worlds")
    return [str(world["world_id"]) for world in ranked[: max(CONTEXT_SUPPORT_LEVELS)]]


def boundary_metadata(
    tokenizers: Mapping[str, Any], prompt: str, candidates: Mapping[str, str]
) -> tuple[dict[str, Any], bool, list[str]]:
    metadata: dict[str, Any] = {}
    errors: list[str] = []
    for analysis_id, tokenizer in sorted(tokenizers.items()):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        counts: dict[str, int | None] = {}
        terminated: dict[str, int | None] = {}
        model_errors: list[str] = []
        for role in CANDIDATE_ROLES:
            try:
                counts[role] = len(joint_suffix_ids(tokenizer, prompt, str(candidates[role]), newline=False))
                terminated[role] = len(joint_suffix_ids(tokenizer, prompt, str(candidates[role]), newline=True))
            except Exception as exc:  # Fail closed with the concrete boundary error.
                counts[role] = None
                terminated[role] = None
                model_errors.append(f"{role}: {exc}")
        equal = (
            not model_errors
            and len(set(counts.values())) == 1
            and len(set(terminated.values())) == 1
        )
        if not equal:
            errors.append(f"{analysis_id}: unequal/unstable candidate boundary: {model_errors or counts}")
        metadata[analysis_id] = {
            "prompt_token_count": len(prompt_ids),
            "candidate_role_token_counts": counts,
            "candidate_role_plus_newline_token_counts": terminated,
            "equal_candidate_lengths": equal,
            "prompt_prefix_stable": not model_errors,
            "errors": model_errors,
        }
    return metadata, not errors, errors


def candidate_order(world_id: str, cell_id: str) -> list[str]:
    offset = int(digest_text(f"{SEED}:{world_id}:{cell_id}:candidate-order")[:8], 16) % 4
    roles = list(CANDIDATE_ROLES)
    return roles[offset:] + roles[:offset]


def build_row(
    *,
    arm: str,
    world: Mapping[str, Any],
    anchor: Mapping[str, Any],
    representation: str,
    description_level: str,
    support: int,
    demos: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    tokenizers: Mapping[str, Any],
    cell_id: str,
) -> dict[str, Any]:
    manifest = event_manifest(world)
    if description_level == "token_matched_irrelevant":
        reference = task_description("source_complete_operational", manifest)
        description, description_budget = exact_irrelevant_description(tokenizers, reference)
    else:
        description = task_description(description_level, manifest)
        description_budget = {
            "exact_all_four_tokenizers": None,
            "comparison": (
                "self_reference"
                if description_level == "source_complete_operational"
                else "not_applicable"
            ),
            "failure_action": None,
        }
    prompt = render_prompt(world, anchor, representation, description, demos)
    reference_prompt = render_prompt(
        world,
        anchor,
        representation,
        task_description("source_complete_operational", manifest),
        demos,
    )
    tokenization, boundary_pass, boundary_errors = boundary_metadata(
        tokenizers, prompt, world["candidate_answers"]
    )
    reference_counts = {
        analysis_id: len(tokenizer.encode(reference_prompt, add_special_tokens=False))
        for analysis_id, tokenizer in sorted(tokenizers.items())
    }
    prompt_counts = {
        analysis_id: int(metadata["prompt_token_count"])
        for analysis_id, metadata in tokenization.items()
    }
    if description_level in {"source_complete_operational", "token_matched_irrelevant"}:
        exact_budget_match: bool | None = all(
            prompt_counts[analysis_id] == reference_counts[analysis_id]
            for analysis_id in reference_counts
        )
    else:
        exact_budget_match = None
    row_scoring_eligible = boundary_pass and exact_budget_match is not False
    atoms = semantic_atoms(manifest)
    order = candidate_order(str(world["world_id"]), cell_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_execution_performed": False,
        "external_preregistration": False,
        "inference_only": True,
        "cell_id": cell_id,
        "arm": arm,
        "world_id": str(world["world_id"]),
        "split": str(world["split"]),
        "template_family": str(world["template_family"]),
        "lexicon_bank_id": str(world["lexicon_bank_id"]),
        "topology": str(world["topology"]),
        "representation": representation,
        "task_description": description_level,
        "context_support": support,
        "demonstration_world_ids": [str(item[0]["world_id"]) for item in demos],
        "demonstration_splits": [str(item[0]["split"]) for item in demos],
        "queried_agent": str(world["queried_agent"]),
        "target_object": str(world["target_object"]),
        "query": str(anchor["source_query"]),
        "query_sha256": digest_text(str(anchor["source_query"])),
        "candidate_answers": dict(world["candidate_answers"]),
        "candidate_identity_sha256": str(world["candidate_identity_sha256"]),
        "candidate_scoring_order": order,
        "candidate_strings_in_scoring_order": [str(world["candidate_answers"][role]) for role in order],
        "correct_candidate_role": "queried_belief",
        "correct_candidate_string": str(world["correct_candidate_string"]),
        "source_anchor_cell_id": str(anchor["cell_id"]),
        "source_anchor_prompt_sha256": str(anchor["prompt_sha256"]),
        "semantic_event_manifest": manifest,
        "semantic_event_manifest_sha256": digest_json(manifest),
        "semantic_atoms": atoms,
        "semantic_atoms_sha256": digest_json(atoms),
        "semantic_equivalence_status": "mechanically_verified_structural_equivalence",
        "description_text": description,
        "description_sha256": digest_text(description),
        "description_budget_construction": description_budget,
        "reference_source_complete_prompt_token_counts": reference_counts,
        "prompt_token_budget_delta_from_source_complete": {
            analysis_id: prompt_counts[analysis_id] - reference_counts[analysis_id]
            for analysis_id in reference_counts
        },
        "exact_token_budget_match_all_four": exact_budget_match,
        "prompt": prompt,
        "prompt_sha256": digest_text(prompt),
        "tokenization_contract": TOKENIZATION_CONTRACT,
        "terminated_tokenization_contract": TERMINATED_TOKENIZATION_CONTRACT,
        "tokenization_by_model": tokenization,
        "candidate_boundary_pass_all_four": boundary_pass,
        "candidate_boundary_errors": boundary_errors,
        "row_scoring_eligible_after_future_authorization": row_scoring_eligible,
        "cell_status": (
            "rendered_claim_ineligible_scoring_unauthorized"
            if row_scoring_eligible
            else "fail_closed_token_budget_or_candidate_boundary_mismatch"
        ),
    }


def _counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "worlds": len({str(row["world_id"]) for row in rows}),
        "by_split": dict(sorted(Counter(str(row["split"]) for row in rows).items())),
        "by_representation": dict(sorted(Counter(str(row["representation"]) for row in rows).items())),
        "by_task_description": dict(sorted(Counter(str(row["task_description"]) for row in rows).items())),
        "by_context_support": dict(sorted(Counter(str(row["context_support"]) for row in rows).items())),
        "boundary_failures": sum(not bool(row["candidate_boundary_pass_all_four"]) for row in rows),
        "token_budget_failures": sum(row["exact_token_budget_match_all_four"] is False for row in rows),
    }


def build_bundle(
    repo: Path,
    source_dir: Path,
    panel_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    source_decision_path = source_dir / "manifest_decision.json"
    source_worlds_path = source_dir / "world_split_manifest.jsonl"
    source_corpus_path = source_dir / "fresh_controlled_corpus.jsonl"
    source_decision = json.loads(source_decision_path.read_text(encoding="utf-8"))
    if source_decision.get("scoring_authorized") is not False:
        raise ValueError("source fresh corpus unexpectedly authorizes scoring")
    worlds = read_jsonl(source_worlds_path)
    corpus = read_jsonl(source_corpus_path)
    if len(worlds) != sum(SPLIT_SIZES.values()) or len(corpus) != 8 * len(worlds):
        raise ValueError("fresh source corpus has unexpected row counts")
    anchors = source_anchor_by_world(corpus)
    if set(anchors) != {str(world["world_id"]) for world in worlds}:
        raise ValueError("source corpus and split manifest world inventories differ")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    tokenizers = load_panel_tokenizers(repo, panel)
    if len(tokenizers) != 4:
        raise ValueError("Block 6A requires exactly four frozen tokenizers")

    subsets = select_balanced_subsets(worlds)
    sentinel_ids = set(subsets["no_description_sentinel"])
    context_ids = set(subsets["context_support"])
    world_by_id = {str(world["world_id"]): world for world in worlds}
    demo_bank = {
        world_id: deterministic_demo_ids(world_by_id[world_id], worlds, context_ids)
        for world_id in sorted(context_ids)
    }

    main_rows: list[dict[str, Any]] = []
    sentinel_rows: list[dict[str, Any]] = []
    context_rows: list[dict[str, Any]] = []
    for world in worlds:
        world_id = str(world["world_id"])
        anchor = anchors[world_id]
        for representation in REPRESENTATIONS:
            for description_level in TASK_DESCRIPTIONS:
                cell_id = f"6A-MAIN::{world_id}::{representation}::{description_level}::support0"
                main_rows.append(
                    build_row(
                        arm="main_representation_by_task_description",
                        world=world,
                        anchor=anchor,
                        representation=representation,
                        description_level=description_level,
                        support=0,
                        demos=[],
                        tokenizers=tokenizers,
                        cell_id=cell_id,
                    )
                )
        if world_id in sentinel_ids:
            for representation in REPRESENTATIONS:
                cell_id = f"6A-SENTINEL::{world_id}::{representation}::no_description::support0"
                sentinel_rows.append(
                    build_row(
                        arm="bounded_no_description_sentinel",
                        world=world,
                        anchor=anchor,
                        representation=representation,
                        description_level="no_description_sentinel",
                        support=0,
                        demos=[],
                        tokenizers=tokenizers,
                        cell_id=cell_id,
                    )
                )
        if world_id in context_ids:
            ordered_demo_ids = demo_bank[world_id]
            for representation in REPRESENTATIONS:
                for description_level in TASK_DESCRIPTIONS:
                    for support in CONTEXT_SUPPORT_LEVELS:
                        selected_ids = ordered_demo_ids[:support]
                        demos = [(world_by_id[demo_id], anchors[demo_id]) for demo_id in selected_ids]
                        cell_id = (
                            f"6A-CONTEXT::{world_id}::{representation}::{description_level}::"
                            f"support{support}"
                        )
                        context_rows.append(
                            build_row(
                                arm="bounded_context_support",
                                world=world,
                                anchor=anchor,
                                representation=representation,
                                description_level=description_level,
                                support=support,
                                demos=demos,
                                tokenizers=tokenizers,
                                cell_id=cell_id,
                            )
                        )

    output_dir.mkdir(parents=True, exist_ok=True)
    main_path = output_dir / "block6a_main.jsonl"
    sentinel_path = output_dir / "block6a_no_description_sentinel.jsonl"
    context_path = output_dir / "block6a_context_support.jsonl"
    subset_path = output_dir / "subset_manifest.json"
    notes_path = output_dir / "notes.txt"
    decision_path = output_dir / "manifest_decision.json"
    write_jsonl(main_path, main_rows)
    write_jsonl(sentinel_path, sentinel_rows)
    write_jsonl(context_path, context_rows)
    subset_payload = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "selection_seed": SEED,
        "selection_rule": "sha256_rank_within_original_split_and_topology",
        "sentinel_per_topology_per_split": SENTINEL_PER_TOPOLOGY_PER_SPLIT,
        "context_targets_per_topology_per_split": CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT,
        "subsets": subsets,
        "subsets_disjoint": not (sentinel_ids & context_ids),
        "context_demo_policy": {
            "same_original_source_split_only": True,
            "all_context_targets_excluded_from_demo_pool": True,
            "target_and_demo_world_disjoint": True,
            "nested_support_prefixes": list(CONTEXT_SUPPORT_LEVELS),
            "ordered_demo_world_ids": demo_bank,
        },
    }
    subset_path.write_text(
        json.dumps(subset_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    notes_path.write_text(
        "ACL 2027 Fu--Zheng Block 6A fresh-corpus design bundle\n"
        "Purpose: inference-only representation x task-description tests on the existing 360-world fresh corpus.\n"
        "Main: all worlds, 3 representations x 3 descriptions, zero demonstrations.\n"
        "Sentinel: bounded topology-balanced no-description subset only.\n"
        "Context: separate topology-balanced subset at support 0/1/2/4, with same-split non-target demonstrations.\n"
        "Tokenization: exact prompt budgets and joint candidate boundaries audited for four frozen tokenizers.\n"
        "Boundary: tokenizer loading only; no model weights, inference, training, or parameter updates.\n"
        "Status: internal local design draft; claim-ineligible; scoring-unauthorized; not externally timestamped.\n",
        encoding="utf-8",
    )
    files = {
        main_path.name: {"rows": len(main_rows), "sha256": sha256(main_path)},
        sentinel_path.name: {"rows": len(sentinel_rows), "sha256": sha256(sentinel_path)},
        context_path.name: {"rows": len(context_rows), "sha256": sha256(context_path)},
        subset_path.name: {"sha256": sha256(subset_path)},
        notes_path.name: {"sha256": sha256(notes_path)},
    }
    all_rows = main_rows + sentinel_rows + context_rows
    decision = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_type": "fu_zheng_block6a_fresh_360_world_prompt_design",
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_execution_performed": False,
        "model_weights_loaded": False,
        "external_preregistration": False,
        "inference_only": True,
        "parameter_updates": 0,
        "source_contracts": {
            "fresh_manifest_decision": {"path": str(source_decision_path.relative_to(repo)), "sha256": sha256(source_decision_path)},
            "fresh_world_split_manifest": {"path": str(source_worlds_path.relative_to(repo)), "sha256": sha256(source_worlds_path)},
            "fresh_controlled_corpus": {"path": str(source_corpus_path.relative_to(repo)), "sha256": sha256(source_corpus_path)},
            "frozen_model_panel": {"path": str(panel_path.relative_to(repo)), "sha256": sha256(panel_path)},
        },
        "design": {
            "source_worlds": len(worlds),
            "original_split_sizes": SPLIT_SIZES,
            "original_split_preserved": True,
            "representations": list(REPRESENTATIONS),
            "task_descriptions": list(TASK_DESCRIPTIONS),
            "context_support_levels": list(CONTEXT_SUPPORT_LEVELS),
            "semantic_equivalence": "same canonical event manifest, query, candidates, and correct answer; mechanically rerendered",
            "main_factorial": "360 worlds x 3 representations x 3 task descriptions x support0",
            "sentinel_scope": f"{SENTINEL_PER_TOPOLOGY_PER_SPLIT} worlds per topology per split x 3 representations",
            "context_scope": f"{CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT} worlds per topology per split x 3 representations x 3 descriptions x 4 support levels",
            "target_demo_disjointness": "context targets excluded globally from same-split demonstration pools",
            "human_semantic_review_required_for_claims": True,
        },
        "tokenization_contract": {
            "primary": TOKENIZATION_CONTRACT,
            "newline_terminated": TERMINATED_TOKENIZATION_CONTRACT,
            "tokenizer_analysis_ids": sorted(tokenizers),
            "exact_source_complete_vs_irrelevant_prompt_budget_required": True,
            "mismatch_policy": "retain diagnostic row but set row_scoring_eligible_after_future_authorization=false",
            "joint_candidate_boundary_all_four_required": True,
        },
        "counts": {
            "main": _counts(main_rows),
            "sentinel": _counts(sentinel_rows),
            "context": _counts(context_rows),
            "total_rows": len(all_rows),
            "total_boundary_failures": sum(not bool(row["candidate_boundary_pass_all_four"]) for row in all_rows),
            "total_token_budget_failures": sum(row["exact_token_budget_match_all_four"] is False for row in all_rows),
        },
        "outputs": files,
        "authorization_boundary": (
            "This bundle freezes human-inspectable prompts and tokenizer audits only. It is not an external "
            "preregistration, does not authorize model scoring, and cannot support empirical claims before "
            "external timestamping and the upstream authorization gates."
        ),
    }
    decision_path.write_text(
        json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"),
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/acl2027_fu_zheng_fresh_block6a_draft_20261120"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    source = args.source_dir if args.source_dir.is_absolute() else repo / args.source_dir
    panel = args.panel if args.panel.is_absolute() else repo / args.panel
    output = args.output_dir if args.output_dir.is_absolute() else repo / args.output_dir
    print(
        "Building the unscored Fu--Zheng Block 6A 360-world representation x task-description "
        "manifest; only frozen tokenizers are loaded and no model inference is performed."
    )
    decision = build_bundle(repo, source, panel, output)
    print(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
