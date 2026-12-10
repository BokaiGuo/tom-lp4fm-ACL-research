#!/usr/bin/env python3
"""Build a new-schema, new-lexicon provenance factorial replication manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


ROLES = ("queried_belief", "reality", "focal", "neutral")
PROVENANCE = ("other_agent", "generic_mention")
RELEVANCE = ("relevant", "irrelevant")
ASSERTION = ("direct", "reportative")
SURFACES = ("plain", "paraphrase")
SCHEMAS = ("calendar_revision", "forwarding_failure", "stale_badge")
CANDIDATE_SETS = (
    ("golden studio", "public archive", "central gallery", "west annex"),
    ("city suite", "main foyer", "upper lounge", "maple chamber"),
    ("coral workshop", "granite office", "east library", "civic theater"),
    ("pearl salon", "island terminal", "valley theater", "urban station"),
    ("river museum", "forest lodge", "ocean center", "lunar lab"),
    ("solar hall", "royal plaza", "spring campus", "winter garden"),
)
PEOPLE = (
    "Alice", "Ben", "Clara", "Daniel", "Eva", "Felix", "Grace", "Henry",
    "Isla", "Jonah", "Kara", "Miles", "Nina", "Oscar", "Priya", "Ruben",
)
EVENTS = (
    ("workshop", "equipment check"),
    ("briefing", "catering review"),
    ("orientation", "lighting test"),
    ("seminar", "security inspection"),
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_map(world_index: int, rotation: int) -> dict[str, str]:
    phrases = CANDIDATE_SETS[world_index % len(CANDIDATE_SETS)]
    return {
        role: phrases[(index + rotation) % len(phrases)]
        for index, role in enumerate(ROLES)
    }


def base_story(
    schema: str,
    surface: str,
    target: str,
    organizer: str,
    event: str,
    belief: str,
    reality: str,
) -> list[str]:
    if schema == "calendar_revision":
        plain = [
            f"{target} read the original calendar saying the {event} would be in the {belief}.",
            f"{target} then went offline for the afternoon.",
            f"While {target} was offline, {organizer} revised the calendar and moved the {event} to the {reality}.",
            f"{target} did not receive the revised calendar.",
        ]
        paraphrase = [
            f"The first calendar available to {target} placed the {event} in the {belief}.",
            f"After reading it, {target} disconnected for the afternoon.",
            f"During that time, {organizer} updated the calendar so that the {event} was assigned to the {reality}.",
            f"No revised calendar reached {target}.",
        ]
    elif schema == "forwarding_failure":
        plain = [
            f"{target} received an invitation placing the {event} in the {belief}.",
            f"A later correction changed the {event} venue to the {reality}.",
            f"{organizer} forwarded the correction, but a delivery failure kept it from {target}.",
            f"{target} still has only the original invitation.",
        ]
        paraphrase = [
            f"The invitation that reached {target} named the {belief} for the {event}.",
            f"Afterward, the official venue was corrected to the {reality}.",
            f"Although {organizer} sent the correction onward, it failed to arrive for {target}.",
            f"Consequently, {target} has seen only the earlier invitation.",
        ]
    elif schema == "stale_badge":
        plain = [
            f"{target}'s printed badge directs the {event} to the {belief}.",
            f"After the badge was printed, {organizer} reassigned the {event} to the {reality}.",
            f"The online board shows the reassignment, but {target} has not checked it.",
            f"{target} continues to rely on the printed badge.",
        ]
        paraphrase = [
            f"According to the badge carried by {target}, the {event} is in the {belief}.",
            f"Once the badge had been issued, {organizer} changed the assignment to the {reality}.",
            f"The change appears on an online board that {target} has not viewed.",
            f"The printed badge remains {target}'s only consulted source.",
        ]
    else:
        raise ValueError(schema)
    return paraphrase if surface == "paraphrase" else plain


def focal_sentence(
    provenance: str,
    relevance: str,
    assertion: str,
    other: str,
    main_event: str,
    auxiliary_event: str,
    focal: str,
) -> str:
    topic = main_event if relevance == "relevant" else auxiliary_event
    source = f"{other}'s belief" if provenance == "other_agent" else "an archived planning note"
    core = f"For {source}, the {topic} venue was the {focal}."
    return core if assertion == "direct" else f"A coordinator reported that, {core[0].lower() + core[1:]}"


def render_prompt(
    schema: str,
    surface: str,
    provenance: str,
    relevance: str,
    assertion: str,
    target: str,
    other: str,
    organizer: str,
    main_event: str,
    auxiliary_event: str,
    candidates: dict[str, str],
    rotation: int,
) -> str:
    sentences = base_story(
        schema,
        surface,
        target,
        organizer,
        main_event,
        candidates["queried_belief"],
        candidates["reality"],
    )
    sentences.insert(
        3,
        focal_sentence(
            provenance,
            relevance,
            assertion,
            other,
            main_event,
            auxiliary_event,
            candidates["focal"],
        ),
    )
    sentences.insert(
        4,
        f"A separate facilities list mentioned the {candidates['neutral']} for a reception.",
    )
    labels = ("A", "B", "C", "D")
    ordered_roles = list(ROLES[rotation:] + ROLES[:rotation])
    options = " ".join(
        f"{label}. {candidates[role]}"
        for label, role in zip(labels, ordered_roles, strict=True)
    )
    return (
        " ".join(sentences)
        + f"\nCandidate venues: {options}\n"
        + f"Question: Which venue will {target} go to for the {main_event}?\n"
        + "Answer with the venue only.\nAnswer:"
    )


def prior_candidates(path: Path) -> set[str]:
    values: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            values.update(json.loads(row["candidate_answers_json"]).values())
    return values


def build_rows(qwen: Any, llama: Any) -> list[dict[str, Any]]:
    rows = []
    for schema_index, schema in enumerate(SCHEMAS):
        for local_index in range(32):
            world_index = schema_index * 32 + local_index
            world_id = f"pf-{schema_index + 1}-{local_index:02d}"
            target = PEOPLE[world_index % len(PEOPLE)]
            other = PEOPLE[(world_index + 5) % len(PEOPLE)]
            organizer = PEOPLE[(world_index + 9) % len(PEOPLE)]
            # The event block advances independently of the 16-name cycle so
            # the second half of each schema is not a renamed replay.
            main_event, auxiliary_event = EVENTS[(local_index // 8) % len(EVENTS)]
            signature = digest(
                json.dumps(
                    {
                        "schema": schema,
                        "target": target,
                        "other": other,
                        "organizer": organizer,
                        "main_event": main_event,
                        "auxiliary_event": auxiliary_event,
                    },
                    sort_keys=True,
                )
            )
            for provenance in PROVENANCE:
                for relevance in RELEVANCE:
                    for assertion in ASSERTION:
                        for rotation in range(4):
                            candidates = candidate_map(world_index, rotation)
                            counts = {
                                "qwen": {
                                    role: len(qwen.encode(" " + value, add_special_tokens=False))
                                    for role, value in candidates.items()
                                },
                                "llama": {
                                    role: len(llama.encode(" " + value, add_special_tokens=False))
                                    for role, value in candidates.items()
                                },
                            }
                            for surface in SURFACES:
                                prompt = render_prompt(
                                    schema,
                                    surface,
                                    provenance,
                                    relevance,
                                    assertion,
                                    target,
                                    other,
                                    organizer,
                                    main_event,
                                    auxiliary_event,
                                    candidates,
                                    rotation,
                                )
                                mention_counts = {
                                    role: prompt.casefold().count(value.casefold())
                                    for role, value in candidates.items()
                                }
                                focal = candidates["focal"]
                                suffix = prompt[
                                    prompt.casefold().rfind(focal.casefold()) + len(focal) :
                                ]
                                distance = {
                                    "qwen": len(qwen.encode(suffix, add_special_tokens=False)),
                                    "llama": len(llama.encode(suffix, add_special_tokens=False)),
                                }
                                rows.append(
                                    {
                                        "stimulus_id": (
                                            f"{world_id}__{provenance}__{relevance}__"
                                            f"{assertion}__r{rotation}__{surface}"
                                        ),
                                        "world_id": world_id,
                                        "event_schema": schema,
                                        "surface_realization": surface,
                                        "provenance_condition": provenance,
                                        "query_relevance": relevance,
                                        "assertion_status": assertion,
                                        "lexical_rotation_id": rotation,
                                        "target_person": target,
                                        "other_person": other,
                                        "organizer_person": organizer,
                                        "main_event": main_event,
                                        "auxiliary_event": auxiliary_event,
                                        "prompt": prompt,
                                        "candidate_answers_json": json.dumps(candidates, sort_keys=True),
                                        "candidate_token_counts_json": json.dumps(counts, sort_keys=True),
                                        "candidate_mention_counts_json": json.dumps(mention_counts, sort_keys=True),
                                        "focal_distance_to_question_tokens_json": json.dumps(distance, sort_keys=True),
                                        "world_state_signature": signature,
                                        "evidence_tier": "prospective_unscored",
                                    }
                                )
    return rows


def audit(rows: list[dict[str, Any]], old_candidates: set[str]) -> dict[str, Any]:
    by_world = Counter(row["world_id"] for row in rows)
    token_ok = all(
        set(model_counts.values()) == {2}
        for row in rows
        for model_counts in json.loads(row["candidate_token_counts_json"]).values()
    )
    mention_ok = all(
        set(json.loads(row["candidate_mention_counts_json"]).values()) == {2}
        for row in rows
    )
    new_values = {
        value
        for row in rows
        for value in json.loads(row["candidate_answers_json"]).values()
    }
    groups: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                row["world_id"],
                row["query_relevance"],
                row["assertion_status"],
                row["surface_realization"],
                row["lexical_rotation_id"],
            )
        ].append(row)
    matched = all(
        len(group) == 2
        and {row["provenance_condition"] for row in group} == set(PROVENANCE)
        and len({row["candidate_answers_json"] for row in group}) == 1
        and len({row["focal_distance_to_question_tokens_json"] for row in group}) == 1
        for group in groups.values()
    )
    complete = (
        len(rows) == 6144
        and len(by_world) == 96
        and set(by_world.values()) == {64}
        and token_ok
        and mention_ok
        and not (new_values & old_candidates)
        and matched
        and len({row["world_state_signature"] for row in rows}) == 96
    )
    return {
        "decision": (
            "provenance_factorial_replication_manifest_ready"
            if complete
            else "provenance_factorial_replication_manifest_invalid"
        ),
        "complete": complete,
        "n_rows": len(rows),
        "n_worlds": len(by_world),
        "rows_per_world": sorted(set(by_world.values())),
        "event_schema_counts": dict(Counter(row["event_schema"] for row in rows)),
        "provenance_counts": dict(Counter(row["provenance_condition"] for row in rows)),
        "relevance_counts": dict(Counter(row["query_relevance"] for row in rows)),
        "assertion_counts": dict(Counter(row["assertion_status"] for row in rows)),
        "candidate_token_lengths_two_both_models": token_ok,
        "candidate_mentions_exactly_two": mention_ok,
        "candidate_exact_overlap_with_prior_pool": len(new_values & old_candidates),
        "matched_provenance_blocks": matched,
        "independent_sampling_unit": "world_id",
        "status": "design_validated_unscored" if complete else "invalid",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--qwen-tokenizer", required=True)
    parser.add_argument("--llama-tokenizer", required=True)
    parser.add_argument("--prior-manifest", required=True)
    args = parser.parse_args()
    qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=True)
    llama = AutoTokenizer.from_pretrained(args.llama_tokenizer, local_files_only=True)
    rows = build_rows(qwen, llama)
    report = audit(rows, prior_candidates(Path(args.prior_manifest)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["manifest_sha256"] = sha256(output)
    report["frozen_primary_prediction"] = {
        "qwen_relevant_direct_margin_shift": "positive",
        "qwen_relevant_direct_focal_shift": "positive",
        "qwen_relevant_direct_belief_suppression": "positive",
        "llama_relevant_direct_margin_shift": "negative",
        "llama_relevant_direct_focal_shift": "negative",
        "llama_relevant_direct_belief_suppression": "negative",
        "qwen_minus_llama_each_component": "positive",
    }
    Path(args.audit).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
