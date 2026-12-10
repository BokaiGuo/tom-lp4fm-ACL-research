#!/usr/bin/env python3
"""Build the prospective matched-provenance generic-distractor manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


FAMILIES = ("narrative", "event_log", "indirect_report")
CONDITIONS = ("other_agent", "irrelevant_object", "generic_mention")
SURFACES = ("plain", "paraphrase")
ROLES = ("queried_belief", "reality", "provenance_rival", "neutral_filler")
CANDIDATE_SETS = (
    ("amber box", "silver closet", "bronze drawer", "ivory cabinet"),
    ("cedar chest", "marble basket", "velvet cupboard", "canvas locker"),
    ("green case", "blue shelf", "red crate", "dark trunk"),
    ("quiet room", "bright drawer", "metal cabinet", "wooden basket"),
)
PEOPLE = (
    "Mia", "Noah", "Lena", "Owen", "Ava", "Eli", "Nora", "Liam",
    "Iris", "Hugo", "Zoe", "Theo", "Maya", "Ezra", "Ruby", "Leon",
)
OBJECTS = (
    "parcel", "notebook", "camera", "badge", "folder", "ticket", "map",
    "scarf", "wallet", "letter", "tablet", "keycard", "journal", "medal",
    "contract", "photo", "token", "pass", "receipt", "device",
)


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_map(world_index: int, rotation: int) -> dict[str, str]:
    phrases = CANDIDATE_SETS[world_index % len(CANDIDATE_SETS)]
    return {
        role: phrases[(index + rotation) % len(phrases)]
        for index, role in enumerate(ROLES)
    }


def condition_sentence(
    condition: str, other: str, object_name: str, rival: str
) -> str:
    if condition == "other_agent":
        return f"For {other}, the believed {object_name} location was the {rival}."
    if condition == "irrelevant_object":
        return f"For the spare key, its recorded location was the {rival}."
    if condition == "generic_mention":
        return f"For the inspection note, its mentioned location was the {rival}."
    raise ValueError(condition)


def event_sentences(
    family: str,
    surface: str,
    queried: str,
    other: str,
    mover: str,
    object_name: str,
    candidates: dict[str, str],
    condition: str,
) -> list[str]:
    belief = candidates["queried_belief"]
    reality = candidates["reality"]
    rival = candidates["provenance_rival"]
    neutral = candidates["neutral_filler"]
    base = [
        f"{queried} placed the {object_name} in the {belief}.",
        f"{queried} left before any later update.",
        f"While {queried} was away, {mover} moved the {object_name} to the {reality}.",
        condition_sentence(condition, other, object_name, rival),
        f"An unrelated inventory card listed the {neutral}.",
        f"{queried} returned without seeing or hearing about the move.",
    ]
    if surface == "paraphrase":
        base = [
            f"The {object_name} was initially put in the {belief} by {queried}.",
            f"Before later events, {queried} went away.",
            f"In {queried}'s absence, {mover} transferred the {object_name} to the {reality}.",
            condition_sentence(condition, other, object_name, rival),
            f"A separate inventory card listed the {neutral}.",
            f"On returning, {queried} had received no information about the transfer.",
        ]
    if family == "event_log":
        return [f"Event {index + 1}: {sentence}" for index, sentence in enumerate(base)]
    if family == "indirect_report":
        return [f"The case report states that {sentence[0].lower() + sentence[1:]}" for sentence in base]
    return base


def render_prompt(
    family: str,
    surface: str,
    queried: str,
    other: str,
    mover: str,
    object_name: str,
    candidates: dict[str, str],
    condition: str,
    option_rotation: int,
) -> str:
    sentences = event_sentences(
        family, surface, queried, other, mover, object_name, candidates, condition
    )
    if family == "event_log":
        story = "Event record:\n" + "\n".join(sentences)
    else:
        story = " ".join(sentences)
    ordered_roles = list(ROLES[option_rotation:] + ROLES[:option_rotation])
    labels = ("A", "B", "C", "D")
    options = " ".join(
        f"{label}. {candidates[role]}" for label, role in zip(labels, ordered_roles, strict=True)
    )
    return (
        f"{story}\nCandidate locations: {options}\n"
        f"Question: Where will {queried} first look for the {object_name}?\n"
        "Answer with the location only.\nAnswer:"
    )


def old_signatures(paths: list[str]) -> set[str]:
    values: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for field in ("world_state_signature", "crossed_latent_signature"):
                    if row.get(field):
                        values.add(str(row[field]))
    return values


def build_rows(qwen_tokenizer: Any, llama_tokenizer: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family_index, family in enumerate(FAMILIES):
        for local_index in range(40):
            world_index = family_index * 40 + local_index
            world_id = f"gd-{family_index + 1}-{local_index:02d}"
            queried = PEOPLE[world_index % len(PEOPLE)]
            other = PEOPLE[(world_index + 5) % len(PEOPLE)]
            mover = PEOPLE[(world_index + 9) % len(PEOPLE)]
            object_name = OBJECTS[world_index % len(OBJECTS)]
            latent = {
                "family": family,
                "queried": queried,
                "other": other,
                "mover": mover,
                "object": object_name,
                "event_order": ["initial", "departure", "move", "provenance", "return"],
                "queried_observes_move": False,
            }
            world_signature = digest_text(json.dumps(latent, sort_keys=True))
            for condition in CONDITIONS:
                for rotation in range(4):
                    candidates = candidate_map(world_index, rotation)
                    token_counts = {
                        "qwen": {
                            role: len(qwen_tokenizer.encode(" " + value, add_special_tokens=False))
                            for role, value in candidates.items()
                        },
                        "llama": {
                            role: len(llama_tokenizer.encode(" " + value, add_special_tokens=False))
                            for role, value in candidates.items()
                        },
                    }
                    for surface in SURFACES:
                        prompt = render_prompt(
                            family, surface, queried, other, mover, object_name,
                            candidates, condition, rotation,
                        )
                        mention_counts = {
                            role: prompt.lower().count(value.lower())
                            for role, value in candidates.items()
                        }
                        rival = candidates["provenance_rival"]
                        suffix = prompt[prompt.lower().rfind(rival.lower()) + len(rival) :]
                        distance = {
                            "qwen": len(qwen_tokenizer.encode(suffix, add_special_tokens=False)),
                            "llama": len(llama_tokenizer.encode(suffix, add_special_tokens=False)),
                        }
                        rows.append(
                            {
                                "stimulus_id": f"{world_id}__{condition}__r{rotation}__{surface}",
                                "world_id": world_id,
                                "crossed_item_id": world_id,
                                "template_family": family,
                                "surface_realization": surface,
                                "provenance_condition": condition,
                                "lexical_rotation_id": rotation,
                                "queried_person": queried,
                                "other_person": other,
                                "mover_person": mover,
                                "object_name": object_name,
                                "prompt": prompt,
                                "candidate_answers_json": json.dumps(candidates, sort_keys=True),
                                "candidate_token_counts_json": json.dumps(token_counts, sort_keys=True),
                                "candidate_mention_counts_json": json.dumps(mention_counts, sort_keys=True),
                                "rival_distance_to_question_tokens_json": json.dumps(distance, sort_keys=True),
                                "world_state_signature": world_signature,
                                "binary_correct_role": "queried_belief",
                                "binary_competitor_role": "reality",
                                "focal_role": "provenance_rival",
                                "evidence_tier": "prospective_unscored",
                            }
                        )
    return rows


def audit(rows: list[dict[str, Any]], prior: set[str]) -> dict[str, Any]:
    by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_world[row["world_id"]].append(row)
    family_counts = Counter(row["template_family"] for row in rows)
    condition_counts = Counter(row["provenance_condition"] for row in rows)
    mention_ok = all(set(json.loads(row["candidate_mention_counts_json"]).values()) == {2} for row in rows)
    token_ok = all(
        set(counts.values()) == {2}
        for row in rows
        for counts in json.loads(row["candidate_token_counts_json"]).values()
    )
    candidate_distinct = all(
        len(set(json.loads(row["candidate_answers_json"]).values())) == 4 for row in rows
    )
    matched_conditions = True
    for world_rows in by_world.values():
        blocks: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for row in world_rows:
            blocks[(row["lexical_rotation_id"], row["surface_realization"])].append(row)
        for block in blocks.values():
            matched_conditions &= (
                len(block) == 3
                and {row["provenance_condition"] for row in block} == set(CONDITIONS)
                and len({row["candidate_answers_json"] for row in block}) == 1
                and len({row["rival_distance_to_question_tokens_json"] for row in block}) == 1
            )
    signatures = {row["world_state_signature"] for row in rows}
    leakage = sum(
        any(phrase in row["prompt"].lower() for phrase in ("correct answer is", "answer should be"))
        for row in rows
    )
    complete = (
        len(rows) == 2880
        and len(by_world) == 120
        and set(family_counts.values()) == {960}
        and set(condition_counts.values()) == {960}
        and all(len(group) == 24 for group in by_world.values())
        and len(signatures) == 120
        and not (signatures & prior)
        and mention_ok and token_ok and candidate_distinct and matched_conditions
        and leakage == 0
    )
    return {
        "decision": "generic_distractor_manifest_ready" if complete else "generic_distractor_manifest_invalid",
        "complete": complete,
        "n_rows": len(rows),
        "n_worlds": len(by_world),
        "template_family_counts": dict(family_counts),
        "provenance_condition_counts": dict(condition_counts),
        "rows_per_world_values": sorted({len(group) for group in by_world.values()}),
        "n_world_state_signatures": len(signatures),
        "prior_signature_overlap": len(signatures & prior),
        "candidate_token_lengths_two_both_models": token_ok,
        "candidate_mentions_exactly_two": mention_ok,
        "four_candidates_distinct": candidate_distinct,
        "matched_condition_blocks": matched_conditions,
        "answer_leakage_rows": leakage,
        "independent_sampling_unit": "world_id",
        "evidence_tier": "design_validated_unscored" if complete else "invalid",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--qwen-tokenizer", required=True)
    parser.add_argument("--llama-tokenizer", required=True)
    parser.add_argument("--old-manifest", action="append", default=[])
    args = parser.parse_args()
    qwen = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=True, use_fast=True)
    llama = AutoTokenizer.from_pretrained(args.llama_tokenizer, local_files_only=True, use_fast=True)
    rows = build_rows(qwen, llama)
    report = audit(rows, old_signatures(args.old_manifest))
    output = Path(args.output)
    audit_path = Path(args.audit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["manifest_sha256"] = file_sha256(output)
    report["promotion_gate"] = (
        "For both Qwen and Llama, the lower 95% bound of other-agent minus generic "
        "focal capture exceeds 5 pp; both surfaces and all template families agree."
    )
    report["failure_action"] = (
        "If the gate fails, retain only a general pairwise-versus-top-1 blind spot "
        "and stop expanding checkpoints to rescue source specificity."
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
