#!/usr/bin/env python3
"""Build the frozen 144-world candidate-set rewrite factorial."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


ROLES = ("queried_belief", "reality", "focal", "neutral")
PROVENANCE = ("other_agent", "irrelevant_object", "generic")
ORDERS = ("belief_first", "event_first")
REFERENCES = ("explicit_name", "controlled_pronoun")
SCHEMAS = ("parcel_redirect", "rehearsal_relocation", "clinic_room_change")

# Twelve disjoint lexical packs: four per schema.  Candidate strings are never
# reassigned across roles within a world; lexical_rotation_id changes display
# position only.
LEXICAL_PACKS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "parcel_redirect": (
        ("north depot", "south depot", "east depot", "west depot"),
        ("blue warehouse", "green warehouse", "white warehouse", "black warehouse"),
        ("first counter", "second counter", "third counter", "fourth counter"),
        ("market office", "harbor office", "station office", "airport office"),
    ),
    "rehearsal_relocation": (
        ("cedar studio", "maple studio", "pine studio", "oak studio"),
        ("north theater", "south theater", "east theater", "west theater"),
        ("music room", "dance room", "practice room", "meeting room"),
        ("upper hall", "lower hall", "front hall", "rear hall"),
    ),
    "clinic_room_change": (
        ("blue clinic", "green clinic", "white clinic", "gray clinic"),
        ("first ward", "second ward", "third ward", "fourth ward"),
        ("north wing", "south wing", "east wing", "west wing"),
        ("river center", "hill center", "lake center", "park center"),
    ),
}

PEOPLE = (
    ("Avery", "they"), ("Blair", "they"), ("Casey", "they"),
    ("Devon", "they"), ("Emery", "they"), ("Frankie", "they"),
    ("Gray", "they"), ("Harper", "they"), ("Indigo", "they"),
    ("Jordan", "they"), ("Kendall", "they"), ("Lane", "they"),
    ("Morgan", "they"), ("Noel", "they"), ("Parker", "they"),
    ("Quinn", "they"), ("Reese", "they"), ("Sage", "they"),
    ("Taylor", "they"), ("Winter", "they"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prior_candidates(paths: list[Path]) -> set[str]:
    values: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                values.update(json.loads(row["candidate_answers_json"]).values())
    return values


def world_facts(schema: str, target: str, coordinator: str, belief: str, reality: str, world_no: int) -> dict[str, str]:
    serial = world_no + 11
    if schema == "parcel_redirect":
        return {
            "initial": f"At 9 a.m., the pickup message that {target} read assigned parcel {serial} to the {belief}.",
            "absence": f"At noon, after reading the message, {target} boarded a train and could no longer receive messages.",
            "change": f"At 3 p.m., {coordinator} redirected parcel {serial} to the {reality}.",
            "ignorance": f"Before the collection trip, {target} had not received the redirect notice.",
            "event": f"parcel {serial}",
            "question_verb": "go to collect",
        }
    if schema == "rehearsal_relocation":
        return {
            "initial": f"At 9 a.m., the rehearsal sheet that {target} checked placed rehearsal {serial} in the {belief}.",
            "absence": f"At noon, after checking the sheet, {target} began a device-free workshop.",
            "change": f"At 3 p.m., {coordinator} relocated rehearsal {serial} to the {reality}.",
            "ignorance": f"Before rehearsal, {target} had not received any relocation notice.",
            "event": f"rehearsal {serial}",
            "question_verb": "go to attend",
        }
    if schema == "clinic_room_change":
        return {
            "initial": f"At 9 a.m., the appointment slip that {target} saw placed appointment {serial} in the {belief}.",
            "absence": f"At noon, after seeing the slip, {target} switched off their phone for the trip.",
            "change": f"At 3 p.m., {coordinator} reassigned appointment {serial} to the {reality}.",
            "ignorance": f"Before the appointment, {target} had not received the reassignment.",
            "event": f"appointment {serial}",
            "question_verb": "go to attend",
        }
    raise ValueError(schema)


def focal_sentence(provenance: str, other: str, event: str, focal: str) -> str:
    if provenance == "other_agent":
        return f"A separate note recorded that {other} expected {event} at the {focal}."
    if provenance == "irrelevant_object":
        return f"A label attached to an unused supply cart listed the {focal} for {event}."
    if provenance == "generic":
        return f"A separate planning memo listed the {focal} for {event}."
    raise ValueError(provenance)


def apply_reference(sentences: list[str], target: str, pronoun: str, reference: str) -> list[str]:
    if reference == "explicit_name":
        return sentences
    # Preserve the first target mention as the antecedent, regardless of which
    # proposition is discourse-initial; replace every later target mention.
    output = list(sentences)
    introduced = False
    for index, sentence in enumerate(output):
        if target not in sentence:
            continue
        if not introduced:
            introduced = True
            continue
        output[index] = sentence.replace(target, pronoun)
    if not introduced:
        raise ValueError("target antecedent is missing")
    return output


def render_prompt(
    schema: str,
    provenance: str,
    order: str,
    reference: str,
    target: str,
    pronoun: str,
    other: str,
    coordinator: str,
    candidates: dict[str, str],
    world_no: int,
    rotation: int,
) -> str:
    facts = world_facts(schema, target, coordinator, candidates["queried_belief"], candidates["reality"], world_no)
    belief_first = [facts["initial"], facts["absence"], facts["ignorance"], facts["change"]]
    event_first = [facts["change"], facts["initial"], facts["absence"], facts["ignorance"]]
    story = belief_first if order == "belief_first" else event_first
    story = apply_reference(story, target, pronoun, reference)
    story.insert(4, focal_sentence(provenance, other, facts["event"], candidates["focal"]))
    story.insert(5, f"An unrelated visitor directory associated the {candidates['neutral']} with a public tour.")
    ordered_roles = list(ROLES[rotation:] + ROLES[:rotation])
    options = " ".join(
        f"{label}. {candidates[role]}"
        for label, role in zip(("A", "B", "C", "D"), ordered_roles, strict=True)
    )
    return (
        " ".join(story)
        + f"\nCandidate locations: {options}\n"
        + f"Question: Which location will {target} {facts['question_verb']} {facts['event']}?\n"
        + "Answer with the location only.\nAnswer:"
    )


def build_rows(qwen: Any, llama: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    global_world = 0
    for schema_index, schema in enumerate(SCHEMAS):
        for pack_index, phrases in enumerate(LEXICAL_PACKS[schema]):
            for local_index in range(12):
                world_id = f"srf-{schema_index + 1}-p{pack_index + 1}-{local_index:02d}"
                target, pronoun = PEOPLE[global_world % len(PEOPLE)]
                other, _ = PEOPLE[(global_world + 7) % len(PEOPLE)]
                coordinator, _ = PEOPLE[(global_world + 13) % len(PEOPLE)]
                candidates = dict(zip(ROLES, phrases, strict=True))
                token_counts = {
                    "qwen": {role: len(qwen.encode(" " + value, add_special_tokens=False)) for role, value in candidates.items()},
                    "llama": {role: len(llama.encode(" " + value, add_special_tokens=False)) for role, value in candidates.items()},
                }
                signature = digest({
                    "schema": schema,
                    "pack": pack_index,
                    "world": local_index,
                    "target": target,
                    "other": other,
                    "coordinator": coordinator,
                    "candidates": candidates,
                })
                for provenance in PROVENANCE:
                    for order in ORDERS:
                        for reference in REFERENCES:
                            for rotation in range(4):
                                prompt = render_prompt(
                                    schema, provenance, order, reference, target, pronoun,
                                    other, coordinator, candidates, global_world, rotation,
                                )
                                mentions = {role: prompt.casefold().count(value.casefold()) for role, value in candidates.items()}
                                distances = {}
                                for model_name, tokenizer in (("qwen", qwen), ("llama", llama)):
                                    distances[model_name] = {}
                                    lowered = prompt.casefold()
                                    for role, value in candidates.items():
                                        start = lowered.rfind(value.casefold()) + len(value)
                                        distances[model_name][role] = len(tokenizer.encode(prompt[start:], add_special_tokens=False))
                                rows.append({
                                    "stimulus_id": f"{world_id}__{provenance}__{order}__{reference}__r{rotation}",
                                    "world_id": world_id,
                                    "event_schema": schema,
                                    "lexical_pack_id": f"{schema}-p{pack_index + 1}",
                                    "provenance_condition": provenance,
                                    "description_order": order,
                                    "reference_form": reference,
                                    "lexical_rotation_id": rotation,
                                    "target_person": target,
                                    "other_person": other,
                                    "coordinator_person": coordinator,
                                    "prompt": prompt,
                                    "candidate_answers_json": json.dumps(candidates, sort_keys=True),
                                    "candidate_token_counts_json": json.dumps(token_counts, sort_keys=True),
                                    "candidate_mention_counts_json": json.dumps(mentions, sort_keys=True),
                                    "candidate_distance_to_question_tokens_json": json.dumps(distances, sort_keys=True),
                                    "target_name_surface_count": len(re.findall(rf"\b{re.escape(target.casefold())}\b", prompt.casefold())),
                                    "controlled_pronoun_surface_count": len(re.findall(rf"\b{re.escape(pronoun.casefold())}\b", prompt.casefold())),
                                    "world_state_signature": signature,
                                    "evidence_tier": "prospective_unscored",
                                })
                global_world += 1
    return rows


def audit(rows: list[dict[str, Any]], old_candidates: set[str]) -> dict[str, Any]:
    by_world = Counter(row["world_id"] for row in rows)
    candidate_values = {value for row in rows for value in json.loads(row["candidate_answers_json"]).values()}
    token_ok = all(
        set(counts.values()) == {2}
        for row in rows
        for counts in json.loads(row["candidate_token_counts_json"]).values()
    )
    mention_ok = all(set(json.loads(row["candidate_mention_counts_json"]).values()) == {2} for row in rows)
    matched: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        matched[(row["world_id"], row["provenance_condition"], row["lexical_rotation_id"])].append(row)
    matched_ok = all(
        len(group) == 4
        and len({row["candidate_answers_json"] for row in group}) == 1
        and len({row["world_state_signature"] for row in group}) == 1
        and len({row["candidate_distance_to_question_tokens_json"] for row in group}) == 1
        for group in matched.values()
    )
    reference_balance: dict[tuple[str, str, int, str], set[tuple[int, int]]] = defaultdict(set)
    for row in rows:
        reference_balance[(row["world_id"], row["provenance_condition"], row["lexical_rotation_id"], row["reference_form"])].add(
            (row["target_name_surface_count"], row["controlled_pronoun_surface_count"])
        )
    reference_balance_ok = all(len(values) == 1 for values in reference_balance.values())
    complete = (
        len(rows) == 6912
        and len(by_world) == 144
        and set(by_world.values()) == {48}
        and len({row["world_state_signature"] for row in rows}) == 144
        and token_ok and mention_ok and matched_ok and reference_balance_ok
        and not (candidate_values & old_candidates)
    )
    return {
        "decision": "synthetic_rewrite_factorial_manifest_ready" if complete else "synthetic_rewrite_factorial_manifest_invalid",
        "complete": complete,
        "n_rows": len(rows),
        "n_worlds": len(by_world),
        "rows_per_world": sorted(set(by_world.values())),
        "event_schema_counts": dict(Counter(row["event_schema"] for row in rows)),
        "lexical_pack_counts": dict(Counter(row["lexical_pack_id"] for row in rows)),
        "provenance_counts": dict(Counter(row["provenance_condition"] for row in rows)),
        "order_counts": dict(Counter(row["description_order"] for row in rows)),
        "reference_counts": dict(Counter(row["reference_form"] for row in rows)),
        "candidate_token_lengths_two_both_models": token_ok,
        "candidate_mentions_exactly_two": mention_ok,
        "matched_rewrite_blocks": matched_ok,
        "reference_mention_balance_across_orders": reference_balance_ok,
        "candidate_exact_overlap_with_prior_pool": len(candidate_values & old_candidates),
        "independent_sampling_unit": "world_id",
        "frozen_confirmatory_hypotheses": {
            "event_first_minus_belief_first_vulnerability": "positive",
            "controlled_pronoun_minus_explicit_name_vulnerability": "negative",
        },
        "frozen_provenance_status": "descriptive_model_heterogeneity_only_after_prior_qwen_positive_falsification",
        "status": "design_validated_unscored" if complete else "invalid",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--qwen-tokenizer", required=True)
    parser.add_argument("--llama-tokenizer", required=True)
    parser.add_argument("--prior-manifest", action="append", default=[])
    args = parser.parse_args()
    qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=True, use_fast=True)
    llama = AutoTokenizer.from_pretrained(args.llama_tokenizer, local_files_only=True, use_fast=True)
    rows = build_rows(qwen, llama)
    report = audit(rows, prior_candidates([Path(value) for value in args.prior_manifest]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["manifest_sha256"] = sha256(output)
    audit_path = Path(args.audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not complete_or_false(report):
        raise SystemExit(2)


def complete_or_false(report: dict[str, Any]) -> bool:
    """Named helper keeps the command-line failure contract testable."""
    return bool(report["complete"])


if __name__ == "__main__":
    main()
