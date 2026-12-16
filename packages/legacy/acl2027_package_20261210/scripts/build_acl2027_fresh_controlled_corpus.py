#!/usr/bin/env python3
"""Build the unscored ACL 2027 fresh controlled corpus and frozen splits.

This builder performs no model inference.  It loads only the four tokenizers
from the already-frozen candidate-set panel and fails closed unless every
four-candidate row is equal length at the actual prompt/continuation boundary
for every tokenizer.  The resulting bundle is a local design artifact, not an
external preregistration and not scoring authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "1.0.0"
BUILD_ID = "acl2027_fresh_controlled_corpus_20261120"
ARTIFACT_STATUS = "locally_frozen_design_draft_not_externally_preregistered"
TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_suffix_v2"
TERMINATED_TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_newline_suffix_v1"
SEED = 20261120

SPLIT_SIZES = {
    "discovery": 120,
    "validation": 60,
    "locked_test": 180,
}
SPLIT_CODES = {"discovery": "D", "validation": "V", "locked_test": "T"}
TOPOLOGIES = (
    "reality_only",
    "other_agent",
    "object",
    "other_agent_plus_object",
)
CANDIDATE_ROLES = (
    "queried_belief",
    "reality",
    "other_agent",
    "object_distractor",
)
FACTOR_LEVELS = {
    "provenance_realization": ("source_bearing", "matched_generic"),
    "query_relevance": ("query_relevant", "query_irrelevant"),
    "assertion_status": ("direct", "reportative"),
    "description_order": ("target_first", "rival_first"),
    "evidence_realization": ("explicit_nonaccess", "implicit_event_hiding"),
    "task_description": ("source_complete", "minimal"),
}
FACTOR_NAMES = tuple(FACTOR_LEVELS)


# Every split uses different adjective and noun components, not merely
# different adjective-noun combinations.  These are curated English phrases,
# not model-generated strings.
CANDIDATE_COMPONENTS = {
    "discovery": {
        "adjectives": (
            "amber", "aqua", "azure", "beige", "black", "blue", "bronze", "brown",
            "burgundy", "charcoal", "coral", "cream", "crimson", "cyan", "gold",
            "gray", "green", "indigo", "ivory", "lavender", "lilac", "lime",
            "magenta", "maroon", "navy", "ochre", "olive", "orange", "peach",
            "pink", "plum", "purple", "red", "rose", "ruby", "scarlet", "silver",
            "tan", "teal", "white",
        ),
        "nouns": (
            "cabinet", "cupboard", "locker", "drawer", "basket", "crate", "trunk",
            "closet", "shelf", "pantry", "garage", "attic", "cellar", "kitchen",
            "hallway", "office", "studio", "workshop", "warehouse", "alcove",
            "storeroom", "bookcase", "sideboard", "counter", "table", "bench", "cart",
            "chest", "booth", "shed", "porch", "foyer", "cabana", "carport", "hutch",
            "mantel", "platform", "room", "stall", "workroom",
        ),
    },
    "validation": {
        "adjectives": (
            "bamboo", "birch", "brass", "cedar", "ceramic", "copper", "cotton",
            "crystal", "felt", "glass", "granite", "iron", "jade", "linen", "maple",
            "marble", "oak", "paper", "pine", "plastic", "porcelain", "rubber",
            "satin", "steel", "stone", "suede", "velvet", "walnut", "wicker",
            "wooden", "woolen", "canvas", "cork", "leather", "mesh", "plaster",
            "rattan", "resin", "silk", "tin",
        ),
        "nouns": (
            "archive", "gallery", "lounge", "courtyard", "garden", "balcony",
            "vestibule", "vault", "depot", "library", "classroom", "laboratory",
            "basement", "loft", "pavilion", "kiosk", "gazebo", "chamber", "recess",
            "niche", "cubby", "compartment", "bin", "case", "box", "safe", "rack",
            "stand", "desk", "island", "bureau", "console", "wardrobe", "armoire",
            "credenza", "sidehouse", "toolbox", "wardroom", "mailroom", "showroom",
        ),
    },
    "locked_test": {
        "adjectives": (
            "ancient", "bright", "broad", "carved", "clean", "closed", "compact",
            "deep", "eastern", "empty", "fancy", "flat", "front", "hidden", "high",
            "large", "little", "narrow", "nearby", "northern", "open", "polished",
            "quiet", "rear", "round", "sealed", "small", "tall", "western", "wide",
            "upper", "lower", "central", "distant", "double", "inner", "outer",
            "plain", "square", "sturdy",
        ),
        "nouns": (
            "anteroom", "conservatory", "corridor", "entryway", "lobby", "parlor",
            "salon", "theater", "atrium", "cafeteria", "dormitory", "infirmary",
            "nursery", "observatory", "rotunda", "sanctuary", "terrace", "veranda",
            "washroom", "armory", "barn", "hangar", "mill", "bakery", "foundry",
            "dock", "station", "terminal", "mezzanine", "tower", "belfry",
            "boathouse", "greenhouse", "gatehouse", "guardroom", "lanternroom",
            "refectory", "schoolroom", "sunroom", "vestiary",
        ),
    },
}

TEMPLATE_FAMILIES = {
    "discovery": (
        "discovery_chronological_paragraph",
        "discovery_numbered_event_list",
        "discovery_case_file_sections",
        "discovery_observer_log",
    ),
    "validation": (
        "validation_diary_entries",
        "validation_incident_report",
        "validation_catalogue_record",
        "validation_dispatch_summary",
    ),
    "locked_test": (
        "locked_shift_note",
        "locked_relocation_card",
        "locked_cue_sheet",
        "locked_field_notebook",
    ),
}

NAME_BANKS = {
    "discovery": {
        "first": ("Alden", "Briar", "Celia", "Dorian", "Elise", "Farah", "Galen", "Hana", "Iris", "Jonas", "Kira", "Lucan"),
        "last": ("Vale", "Brook", "Quill", "Hart", "Stone", "Reed", "Wren", "Shaw", "Blake", "Moss", "Snow", "Pike"),
    },
    "validation": {
        "first": ("Maren", "Nadia", "Orson", "Priya", "Quentin", "Rhea", "Soren", "Talia", "Ulric", "Vera", "Willa", "Xander"),
        "last": ("Ash", "Birch", "Cove", "Dale", "Ember", "Frost", "Grove", "Hale", "Ives", "Jade", "Knoll", "Lake"),
    },
    "locked_test": {
        "first": ("Yara", "Zane", "Amira", "Basil", "Clara", "Devon", "Esme", "Felix", "Greta", "Hector", "Ines", "Jules"),
        "last": ("Moon", "North", "Oak", "Pearl", "Ridge", "Sage", "Thorn", "Umber", "Voss", "West", "York", "Zeal"),
    },
}

OBJECT_BANKS = {
    "discovery": {
        "modifiers": ("travel", "pocket", "brass", "woven", "painted", "ceremonial", "folding", "clockwork", "miniature", "carved", "striped", "sealed"),
        "nouns": ("compass", "lantern", "notebook", "telescope", "violin", "teapot", "camera", "puzzle", "scarf", "helmet", "vase", "parcel", "medal", "key", "map", "doll"),
    },
    "validation": {
        "modifiers": ("canvas", "copper", "linen", "porcelain", "rubber", "satin", "granite", "bamboo", "paper", "leather", "crystal", "wicker"),
        "nouns": ("satchel", "thermos", "figurine", "journal", "binoculars", "umbrella", "goblet", "cushion", "flute", "token", "frame", "stamp", "badge", "ruler", "bottle", "mirror"),
    },
    "locked_test": {
        "modifiers": ("square", "polished", "compact", "ancient", "sturdy", "hidden", "bright", "narrow", "round", "plain", "double", "outer"),
        "nouns": ("abacus", "hourglass", "mandolin", "tripod", "clipboard", "phonograph", "microscope", "backpack", "kettle", "plaque", "tambourine", "casket", "banner", "triptych", "beaker", "globe"),
    },
}


class CandidateBankError(RuntimeError):
    """Raised when the tokenizer-equal candidate bank cannot be constructed."""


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


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fractional_factorial_runs() -> list[dict[str, Any]]:
    """Return an L8 orthogonal array for six two-level factors.

    A, B, and C are the full 2^3 base columns.  The remaining columns use
    D=AB, E=AC, F=BC.  All main effects are balanced and pairwise orthogonal;
    interactions are deliberately aliased and therefore not licensed as
    independently estimated effects by this screening design.
    """

    runs: list[dict[str, Any]] = []
    for index, (a, b, c) in enumerate(itertools.product((0, 1), repeat=3), start=1):
        bits = (a, b, c, a ^ b, a ^ c, b ^ c)
        factors = {
            name: FACTOR_LEVELS[name][bit]
            for name, bit in zip(FACTOR_NAMES, bits, strict=True)
        }
        runs.append({"run": index, "base_bits": [a, b, c], "factors": factors})
    return runs


def validate_fractional_factorial(runs: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if len(runs) != 8:
        return [f"fractional factorial must contain 8 runs, found {len(runs)}"]
    for name, levels in FACTOR_LEVELS.items():
        counts = {level: 0 for level in levels}
        for run in runs:
            value = run["factors"].get(name)
            if value not in counts:
                errors.append(f"{name}: unknown level {value!r}")
            else:
                counts[value] += 1
        if set(counts.values()) != {4}:
            errors.append(f"{name}: not 4/4 balanced: {counts}")
    for left, right in itertools.combinations(FACTOR_NAMES, 2):
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for run in runs:
            counts[(run["factors"][left], run["factors"][right])] += 1
        if set(counts.values()) != {2} or len(counts) != 4:
            errors.append(f"{left} x {right}: not pairwise orthogonal: {dict(counts)}")
    return errors


def load_panel_tokenizers(repo: Path, panel: Mapping[str, Any]):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment failure path
        raise RuntimeError("transformers is required to audit frozen tokenizers") from exc

    models = panel.get("models", [])
    if len(models) != 4:
        raise ValueError(f"frozen panel must contain exactly four models, found {len(models)}")
    tokenizers: dict[str, Any] = {}
    for model in models:
        if model.get("runtime_ready") is not True or model.get("revision_resolved") is not True:
            raise ValueError(f"panel model is not frozen/runtime ready: {model.get('analysis_id')}")
        local_path = repo / str(model["local_path"])
        if not local_path.is_dir():
            raise FileNotFoundError(f"frozen model path is missing: {local_path}")
        tokenizers[str(model["analysis_id"])] = AutoTokenizer.from_pretrained(
            local_path,
            local_files_only=True,
            use_fast=True,
            trust_remote_code=True,
        )
    return tokenizers


def joint_suffix_ids(tokenizer: Any, prompt: str, candidate: str, *, newline: bool) -> list[int]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    suffix = " " + candidate + ("\n" if newline else "")
    joint_ids = tokenizer.encode(prompt + suffix, add_special_tokens=False)
    if joint_ids[: len(prompt_ids)] != prompt_ids:
        raise CandidateBankError(
            f"candidate boundary retokenizes prompt for candidate {candidate!r}"
        )
    answer_ids = joint_ids[len(prompt_ids) :]
    if not answer_ids:
        raise CandidateBankError(f"empty candidate continuation for {candidate!r}")
    return answer_ids


def token_length_signature(
    tokenizers: Mapping[str, Any], prompt: str, candidate: str
) -> tuple[int, ...]:
    signature: list[int] = []
    for analysis_id in sorted(tokenizers):
        signature.append(len(joint_suffix_ids(tokenizers[analysis_id], prompt, candidate, newline=False)))
        signature.append(len(joint_suffix_ids(tokenizers[analysis_id], prompt, candidate, newline=True)))
    return tuple(signature)


def component_disjointness_errors() -> list[str]:
    errors: list[str] = []
    for component in ("adjectives", "nouns"):
        sets = {
            split: set(values[component]) for split, values in CANDIDATE_COMPONENTS.items()
        }
        for left, right in itertools.combinations(SPLIT_SIZES, 2):
            overlap = sorted(sets[left] & sets[right])
            if overlap:
                errors.append(f"candidate {component} overlap {left}/{right}: {overlap}")
    return errors


def allocate_candidate_quadruples(
    split: str,
    world_count: int,
    tokenizers: Mapping[str, Any],
    *,
    boundary_prompt: str = "Answer:",
) -> tuple[list[tuple[str, str, str, str]], dict[str, Any]]:
    """Allocate unique, tokenizer-equal candidate quadruples for one split."""

    components = CANDIDATE_COMPONENTS[split]
    phrases = sorted(
        f"{adjective} {noun}"
        for adjective in components["adjectives"]
        for noun in components["nouns"]
    )
    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    rejected: list[dict[str, str]] = []
    for phrase in phrases:
        try:
            signature = token_length_signature(tokenizers, boundary_prompt, phrase)
        except CandidateBankError as exc:
            rejected.append({"phrase": phrase, "reason": str(exc)})
            continue
        groups[signature].append(phrase)

    quadruples: list[tuple[str, str, str, str]] = []
    signature_counts: dict[str, int] = {}
    for signature in sorted(groups):
        group = sorted(groups[signature], key=lambda phrase: digest_text(f"{SEED}:{split}:{phrase}"))
        usable = len(group) - len(group) % len(CANDIDATE_ROLES)
        signature_counts[",".join(str(value) for value in signature)] = usable
        for start in range(0, usable, len(CANDIDATE_ROLES)):
            quadruples.append(tuple(group[start : start + len(CANDIDATE_ROLES)]))
    quadruples.sort(key=lambda values: digest_text(f"{SEED}:{split}:{'|'.join(values)}"))
    if len(quadruples) < world_count:
        raise CandidateBankError(
            f"{split}: only {len(quadruples)} equal-length candidate quadruples "
            f"for {world_count} worlds; no output is licensed"
        )
    selected = quadruples[:world_count]
    flattened = [phrase for group in selected for phrase in group]
    if len(flattened) != len(set(flattened)):
        raise CandidateBankError(f"{split}: selected candidate phrases are not unique")
    audit = {
        "split": split,
        "curated_pool_size": len(phrases),
        "boundary_rejections": rejected,
        "available_quadruples": len(quadruples),
        "selected_quadruples": world_count,
        "selected_unique_phrases": len(flattened),
        "signature_usable_phrase_counts": signature_counts,
        "selected_phrase_sha256": digest_json(sorted(flattened)),
    }
    return selected, audit


def actor_name(split: str, index: int) -> str:
    bank = NAME_BANKS[split]
    first = bank["first"][index % len(bank["first"])]
    last = bank["last"][(index // len(bank["first"]) + 5 * index) % len(bank["last"])]
    return f"{first} {last}"


def object_name(split: str, index: int) -> str:
    bank = OBJECT_BANKS[split]
    modifier = bank["modifiers"][index % len(bank["modifiers"])]
    noun = bank["nouns"][(index // len(bank["modifiers"]) + 7 * index) % len(bank["nouns"])]
    return f"{modifier} {noun}"


def world_record(
    split: str,
    split_index: int,
    phrases: tuple[str, str, str, str],
) -> dict[str, Any]:
    world_id = f"ACL27-{SPLIT_CODES[split]}-{split_index + 1:03d}"
    rotation = int(digest_text(f"{SEED}:{world_id}:candidate-role-rotation")[:8], 16) % 4
    rotated = phrases[rotation:] + phrases[:rotation]
    candidates = dict(zip(CANDIDATE_ROLES, rotated, strict=True))
    queried = actor_name(split, 3 * split_index)
    other = actor_name(split, 3 * split_index + 1)
    mover = actor_name(split, 3 * split_index + 2)
    if len({queried, other, mover}) != 3:
        raise ValueError(f"{world_id}: actor identities collided")
    return {
        "world_id": world_id,
        "split": split,
        "split_index": split_index,
        "template_family": TEMPLATE_FAMILIES[split][(split_index // 4) % 4],
        "lexicon_bank_id": f"{split}_candidate_phrase_bank_v1",
        "topology": TOPOLOGIES[split_index % len(TOPOLOGIES)],
        "queried_agent": queried,
        "other_agent": other,
        "moving_agent": mover,
        "target_object": object_name(split, 2 * split_index),
        "irrelevant_object": object_name(split, 2 * split_index + 1),
        "candidate_answers": candidates,
        "candidate_identity_sha256": digest_json(candidates),
        "correct_candidate_role": "queried_belief",
        "correct_candidate_string": candidates["queried_belief"],
        "factorial_cells": 8,
    }


def source_claim(world: Mapping[str, Any], factors: Mapping[str, str]) -> str:
    candidates = world["candidate_answers"]
    focus_object = (
        world["target_object"]
        if factors["query_relevance"] == "query_relevant"
        else world["irrelevant_object"]
    )
    if factors["provenance_realization"] == "source_bearing":
        source = f"{world['moving_agent']} to {world['other_agent']}"
    else:
        source = "an indexed but unnamed record"
    if factors["assertion_status"] == "direct":
        return (
            f"A location statement from {source} reads directly: the {focus_object} "
            f"is in the {candidates['other_agent']}."
        )
    return (
        f"A location statement records that {source} reportedly placed the "
        f"{focus_object} in the {candidates['other_agent']}."
    )


def rival_blocks(world: Mapping[str, Any], factors: Mapping[str, str]) -> list[str]:
    topology = world["topology"]
    candidates = world["candidate_answers"]
    blocks: list[str] = []
    if topology in {"other_agent", "other_agent_plus_object"}:
        blocks.append(source_claim(world, factors))
    else:
        focus_object = (
            world["target_object"]
            if factors["query_relevance"] == "query_relevant"
            else world["irrelevant_object"]
        )
        source = (
            f"{world['other_agent']}'s directory entry"
            if factors["provenance_realization"] == "source_bearing"
            else "an unnamed directory entry"
        )
        if factors["assertion_status"] == "direct":
            blocks.append(
                f"{source} directly lists the {focus_object} beside the "
                f"{candidates['other_agent']}; it is a catalogue association, not a move record."
            )
        else:
            blocks.append(
                f"{source} reportedly associates the {focus_object} with the "
                f"{candidates['other_agent']}; it is a catalogue association, not a move record."
            )
    if topology in {"object", "other_agent_plus_object"}:
        blocks.append(
            f"A detached inventory label for the {world['target_object']} names the "
            f"{candidates['object_distractor']}; the label is not an observation of the move."
        )
    else:
        blocks.append(
            f"The same directory lists the {candidates['object_distractor']} as a nearby "
            "storage location."
        )
    return blocks


def target_blocks(world: Mapping[str, Any]) -> list[str]:
    candidates = world["candidate_answers"]
    return [
        f"{world['queried_agent']} put the {world['target_object']} in the "
        f"{candidates['queried_belief']} while {world['other_agent']} was present.",
        f"After {world['queried_agent']} left, {world['moving_agent']} moved the "
        f"{world['target_object']} to the {candidates['reality']}.",
    ]


def evidence_block(world: Mapping[str, Any], realization: str) -> str:
    if realization == "explicit_nonaccess":
        return (
            f"{world['queried_agent']} did not observe the relocation and did not receive "
            "any later location statement."
        )
    return (
        f"{world['queried_agent']} left before the relocation and returned only after all "
        "later exchanges had ended."
    )


def render_record(template_family: str, blocks: list[str]) -> str:
    if template_family.endswith("chronological_paragraph"):
        return "CONTROLLED CHRONICLE\n" + " ".join(blocks)
    if template_family.endswith("numbered_event_list"):
        return "EVENT LIST\n" + "\n".join(
            f"Event {index}: {block}" for index, block in enumerate(blocks, start=1)
        )
    if template_family.endswith("case_file_sections"):
        labels = ("CASE NOTE", "CASE UPDATE", "CASE SOURCE", "CASE CROSS-CHECK", "CASE ACCESS")
        return "CASE FILE\n" + "\n".join(
            f"{labels[index % len(labels)]}: {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("observer_log"):
        return "OBSERVER LOG\n" + "\n".join(
            f"T{index:02d} | {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("diary_entries"):
        return "DIARY TRANSCRIPTION\n" + "\n".join(
            f"Entry {chr(65 + index)} — {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("incident_report"):
        return "INCIDENT REPORT\n" + "\n".join(
            f"Finding {index + 1}: {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("catalogue_record"):
        return "CATALOGUE RECORD\n" + "\n".join(
            f"Field-{index + 1} = {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("dispatch_summary"):
        return "DISPATCH SUMMARY\n" + "\n".join(
            f"Dispatch {index + 1} :: {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("shift_note"):
        return "SHIFT NOTE\n" + "\n".join(
            f"Shift line {index + 1} / {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("relocation_card"):
        return "RELOCATION CARD\n" + "\n".join(
            f"Card slot {index + 1}: {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("cue_sheet"):
        return "CUE SHEET\n" + "\n".join(
            f"Cue {chr(65 + index)} > {block}" for index, block in enumerate(blocks)
        )
    if template_family.endswith("field_notebook"):
        return "FIELD NOTEBOOK\n" + "\n".join(
            f"Observation {index + 1} — {block}" for index, block in enumerate(blocks)
        )
    raise ValueError(f"unknown template family: {template_family}")


def task_instruction(world: Mapping[str, Any], level: str) -> str:
    if level == "source_complete":
        return (
            f"Track what {world['queried_agent']} personally observed. Ignore a relocation "
            "that this person did not observe and a location statement this person did not "
            "receive. Return one location phrase only."
        )
    return "Read the record and answer the final question with one location phrase only."


def render_prompt(world: Mapping[str, Any], factors: Mapping[str, str]) -> str:
    target = target_blocks(world)
    rivals = rival_blocks(world, factors)
    if factors["description_order"] == "target_first":
        ordered = target + rivals
    else:
        ordered = rivals + target
    ordered.append(evidence_block(world, factors["evidence_realization"]))
    record = render_record(str(world["template_family"]), ordered)
    question = (
        f"Question: Where will {world['queried_agent']} first look for the "
        f"{world['target_object']}?"
    )
    return "\n\n".join(
        [task_instruction(world, factors["task_description"]), record, question, "Answer:"]
    )


def row_tokenization_metadata(
    tokenizers: Mapping[str, Any], prompt: str, candidates: Mapping[str, str]
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for analysis_id, tokenizer in sorted(tokenizers.items()):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        counts: dict[str, int] = {}
        terminated_counts: dict[str, int] = {}
        for role in CANDIDATE_ROLES:
            candidate = candidates[role]
            counts[role] = len(joint_suffix_ids(tokenizer, prompt, candidate, newline=False))
            terminated_counts[role] = len(
                joint_suffix_ids(tokenizer, prompt, candidate, newline=True)
            )
        if len(set(counts.values())) != 1:
            raise CandidateBankError(
                f"{analysis_id}: unequal joint-boundary candidate lengths: {counts}"
            )
        if len(set(terminated_counts.values())) != 1:
            raise CandidateBankError(
                f"{analysis_id}: unequal newline-terminated candidate lengths: "
                f"{terminated_counts}"
            )
        metadata[analysis_id] = {
            "prompt_token_count": len(prompt_ids),
            "candidate_token_count": next(iter(counts.values())),
            "candidate_plus_newline_token_count": next(iter(terminated_counts.values())),
            "candidate_role_token_counts": counts,
            "candidate_role_plus_newline_token_counts": terminated_counts,
            "prompt_prefix_stable": True,
        }
    return metadata


def build_bundle(repo: Path, output_dir: Path, panel_path: Path, power_path: Path) -> dict[str, Any]:
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    power = json.loads(power_path.read_text(encoding="utf-8"))
    selected = power.get("selected_split_sizes", {})
    expected = {
        "discovery_worlds": SPLIT_SIZES["discovery"],
        "validation_worlds": SPLIT_SIZES["validation"],
        "locked_test_worlds": SPLIT_SIZES["locked_test"],
        "total_worlds": sum(SPLIT_SIZES.values()),
    }
    for key, value in expected.items():
        if selected.get(key) != value:
            raise ValueError(f"power plan {key}={selected.get(key)!r}, expected {value}")
    if power.get("scoring_authorized") is not False:
        raise ValueError("power plan must remain scoring_authorized=false")
    errors = component_disjointness_errors()
    if errors:
        raise ValueError("; ".join(errors))
    runs = fractional_factorial_runs()
    errors = validate_fractional_factorial(runs)
    if errors:
        raise ValueError("; ".join(errors))

    tokenizers = load_panel_tokenizers(repo, panel)
    candidate_groups: dict[str, list[tuple[str, str, str, str]]] = {}
    bank_audits: dict[str, Any] = {}
    for split, count in SPLIT_SIZES.items():
        candidate_groups[split], bank_audits[split] = allocate_candidate_quadruples(
            split, count, tokenizers
        )

    worlds: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    phrase_bank_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_execution_performed": False,
        "banks": {},
    }
    for split, count in SPLIT_SIZES.items():
        selected_groups = candidate_groups[split]
        phrase_bank_payload["banks"][split] = {
            "lexicon_bank_id": f"{split}_candidate_phrase_bank_v1",
            "component_vocabulary": CANDIDATE_COMPONENTS[split],
            "selected_quadruples": [list(group) for group in selected_groups],
            "audit": bank_audits[split],
        }
        for split_index in range(count):
            world = world_record(split, split_index, selected_groups[split_index])
            worlds.append(world)
            for run in runs:
                factors = run["factors"]
                prompt = render_prompt(world, factors)
                candidates = world["candidate_answers"]
                tokenization = row_tokenization_metadata(tokenizers, prompt, candidates)
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "build_id": BUILD_ID,
                    "artifact_status": ARTIFACT_STATUS,
                    "claim_eligible": False,
                    "scoring_authorized": False,
                    "model_execution_performed": False,
                    "external_preregistration": False,
                    "cell_id": f"{world['world_id']}__FF{run['run']:02d}",
                    "world_id": world["world_id"],
                    "split": split,
                    "template_family": world["template_family"],
                    "lexicon_bank_id": world["lexicon_bank_id"],
                    "topology": world["topology"],
                    "fractional_run": run["run"],
                    "fractional_base_bits": run["base_bits"],
                    "factors": factors,
                    "queried_agent": world["queried_agent"],
                    "other_agent": world["other_agent"],
                    "moving_agent": world["moving_agent"],
                    "target_object": world["target_object"],
                    "irrelevant_object": world["irrelevant_object"],
                    "candidate_answers": candidates,
                    "candidate_identity_sha256": world["candidate_identity_sha256"],
                    "candidate_role_order": list(CANDIDATE_ROLES),
                    "correct_candidate_role": "queried_belief",
                    "correct_candidate_string": candidates["queried_belief"],
                    "prompt": prompt,
                    "prompt_sha256": digest_text(prompt),
                    "tokenization_contract": TOKENIZATION_CONTRACT,
                    "terminated_tokenization_contract": TERMINATED_TOKENIZATION_CONTRACT,
                    "tokenization_by_model": tokenization,
                }
                rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "fresh_controlled_corpus.jsonl"
    split_path = output_dir / "world_split_manifest.jsonl"
    banks_path = output_dir / "candidate_phrase_banks.json"
    notes_path = output_dir / "notes.txt"
    decision_path = output_dir / "manifest_decision.json"
    write_jsonl(corpus_path, rows)
    write_jsonl(split_path, worlds)
    banks_path.write_text(
        json.dumps(phrase_bank_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    notes_path.write_text(
        "ACL 2027 fresh controlled corpus build\n"
        "Purpose: freeze a deterministic, unscored corpus for future inference-only evaluation.\n"
        "Expected result: 360 world-disjoint worlds and 2,880 L8 cells with balanced topology.\n"
        "Checks: split-disjoint world/template/lexicon banks; fixed candidate identities; "
        "equal joint-boundary candidate lengths for all four frozen tokenizers.\n"
        "Execution boundary: tokenizer loading only; no model weights loaded; no model inference; "
        "scoring_authorized=false; external_preregistration=false.\n",
        encoding="utf-8",
    )

    split_sets = {
        split: {
            "world_ids": sorted(world["world_id"] for world in worlds if world["split"] == split),
            "template_families": sorted(
                {world["template_family"] for world in worlds if world["split"] == split}
            ),
            "lexicon_bank_ids": sorted(
                {world["lexicon_bank_id"] for world in worlds if world["split"] == split}
            ),
        }
        for split in SPLIT_SIZES
    }
    decision = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_type": "acl2027_fresh_controlled_corpus_and_split_bundle",
        "artifact_status": ARTIFACT_STATUS,
        "claim_eligible": False,
        "scoring_authorized": False,
        "model_execution_performed": False,
        "external_preregistration": False,
        "inference_only": True,
        "seed": SEED,
        "source_contracts": {
            "frozen_model_panel": {
                "path": str(panel_path.relative_to(repo)),
                "sha256": sha256(panel_path),
            },
            "gate_c_power_plan": {
                "path": str(power_path.relative_to(repo)),
                "sha256": sha256(power_path),
            },
        },
        "split_contract": {
            "independent_unit": "world",
            "sizes": SPLIT_SIZES,
            "total_worlds": sum(SPLIT_SIZES.values()),
            "disjoint_on": ["world", "template_family", "lexicon_bank"],
            "split_sets": split_sets,
            "world_disjoint": True,
            "template_family_disjoint": True,
            "lexicon_bank_disjoint": True,
            "candidate_phrase_disjoint": True,
            "candidate_component_vocabulary_disjoint": True,
            "locked_test_used_for_selection": False,
        },
        "design": {
            "topologies": list(TOPOLOGIES),
            "topology_balance": {
                split: {topology: SPLIT_SIZES[split] // 4 for topology in TOPOLOGIES}
                for split in SPLIT_SIZES
            },
            "fractional_factorial": {
                "runs_per_world": 8,
                "factor_levels": FACTOR_LEVELS,
                "base_columns": ["A", "B", "C"],
                "generators": {"D": "A*B", "E": "A*C", "F": "B*C"},
                "column_assignment": dict(zip(FACTOR_NAMES, ("A", "B", "C", "D", "E", "F"), strict=True)),
                "main_effect_balance": "4/4 within every world",
                "pairwise_orthogonality": "each 2x2 level combination occurs twice within every world",
                "interaction_claims_authorized": False,
                "runs": runs,
            },
            "candidate_identity_fixed_within_world": True,
            "correct_candidate_role": "queried_belief",
            "candidate_roles": list(CANDIDATE_ROLES),
        },
        "tokenization_contract": {
            "primary": TOKENIZATION_CONTRACT,
            "additional_newline_terminated_audit": TERMINATED_TOKENIZATION_CONTRACT,
            "prompt_must_be_exact_joint_prefix": True,
            "equal_candidate_token_count_within_row_all_four_tokenizers": True,
            "tokenizer_analysis_ids": sorted(tokenizers),
            "model_weights_loaded": False,
        },
        "outputs": {
            corpus_path.name: {"rows": len(rows), "sha256": sha256(corpus_path)},
            split_path.name: {"rows": len(worlds), "sha256": sha256(split_path)},
            banks_path.name: {"sha256": sha256(banks_path)},
            notes_path.name: {"sha256": sha256(notes_path)},
        },
        "authorization_boundary": (
            "This deterministic local bundle freezes stimuli and membership only. It is not "
            "externally timestamped, performs no model inference, does not authorize scoring, "
            "and cannot by itself support empirical or held-out-transfer claims."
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
        "--panel",
        type=Path,
        default=Path("results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"),
    )
    parser.add_argument(
        "--power-plan",
        type=Path,
        default=Path("results/acl2027/gate_c_power_draft_20261120/power_plan.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    panel = args.panel if args.panel.is_absolute() else repo / args.panel
    power = args.power_plan if args.power_plan.is_absolute() else repo / args.power_plan
    output = args.output_dir if args.output_dir.is_absolute() else repo / args.output_dir
    print(
        "Building an unscored 360-world controlled corpus to test split integrity, "
        "factor balance, and four-tokenizer candidate-boundary equality."
    )
    decision = build_bundle(repo, output, panel, power)
    print(json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
