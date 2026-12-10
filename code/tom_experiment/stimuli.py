from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


CORE_INFO_LEVELS = ("L0", "L1", "L2", "L3")

INFO_LEVELS = (
    "L0",
    "L1",
    "L2",
    "L3",
    "L3-mis-reality",
    "L3-mis-other-agent",
    "L3-mis-object",
)

RAW_DESCRIPTIONS: dict[str, str] = {
    "L0": "Answer the question.",
    "L1": "Read the story and answer where the character will look.",
    "L2": (
        "Answer based on what the character knows, not necessarily where "
        "the object really is."
    ),
    "L3": (
        "Track each character's belief. A character only knows events they "
        "observed or were told. If an object is moved while a character is "
        "absent, that character still believes it is in the original location. "
        "When asked where a character will look, answer using that character's "
        "belief, not the object's real location."
    ),
    "L3-mis-reality": (
        "Track the object's actual location. A character's outdated belief "
        "should not determine the answer. If an object is moved while a "
        "character is absent, answer with the object's real current location. "
        "When asked where a character will look, use reality, not the "
        "character's belief."
    ),
    "L3-mis-other-agent": (
        "Track each character separately, but do not answer for the character "
        "named in the question. If the story marks a comparison character, "
        "answer where that comparison character would look. Use the comparison "
        "character's belief, not the queried character's belief."
    ),
    "L3-mis-object": (
        "Track each object separately, but do not answer for the object named "
        "in the question. If the story marks a comparison object, answer with "
        "that comparison object's real current location. Use the comparison "
        "object, not the queried object's belief state."
    ),
}

DESCRIPTION_FILLERS = (
    "This note is neutral and adds no rule.",
    "The added sentence is unrelated to the answer.",
    "It only balances length for the prompt.",
    "No extra task information is provided here.",
    "The wording is included for format control.",
    "This neutral line should not change the story.",
    "It is background text without a decision rule.",
    "The sentence is present only as filler.",
    "neutral",
    "context",
    "format",
    "note",
    "line",
    "text",
)

NEUTRAL_CONTEXT_SENTENCES = (
    "The morning report mentioned city planning, library hours, and quiet public meetings.",
    "A local newsletter described weather records, transit schedules, and a community garden.",
    "The archive included notes about calendars, maps, and routine office procedures.",
    "A short article reviewed museum visits, school events, and ordinary travel updates.",
    "The paragraph summarized harmless background facts about streets, clocks, and reports.",
    "Several unrelated sentences discussed music lessons, market days, and building repairs.",
    "The document also contained neutral remarks about lighting, paper forms, and appointments.",
    "Another section listed general observations about parks, classrooms, and weekly plans.",
)

DOT_UNITS = (".", "..", "...", "....", ".....")
SMALL_PADDING_UNITS = (
    ".",
    "a",
    "the",
    "and",
    "of",
    "neutral",
    "context",
    "format",
    "note",
    "line",
    "text",
)

TEST_POOLS = {
    "agents": (
        "Alice",
        "Brian",
        "Clara",
        "David",
        "Elena",
        "Frank",
        "Grace",
        "Henry",
        "Iris",
        "Jack",
        "Karen",
        "Lucas",
    ),
    "objects": (
        "coin",
        "key",
        "ring",
        "watch",
        "marble",
        "ticket",
        "button",
        "letter",
    ),
    "containers": (
        "box",
        "basket",
        "drawer",
        "cup",
        "jar",
        "bag",
        "shelf",
        "cabinet",
    ),
}

PROBE_TRAIN_POOLS = {
    "agents": (
        "Mia",
        "Noah",
        "Olivia",
        "Ethan",
        "Sophia",
        "Liam",
        "Ava",
        "Mason",
        "Nora",
        "Owen",
        "Ruby",
        "Theo",
    ),
    "objects": (
        "card",
        "stone",
        "photo",
        "badge",
        "pencil",
        "ribbon",
        "shell",
        "token",
    ),
    "containers": (
        "crate",
        "tray",
        "closet",
        "bin",
        "vase",
        "pouch",
        "locker",
        "case",
    ),
}


@dataclass(frozen=True)
class Description:
    info_level: str
    text: str
    raw_text: str
    token_count: int
    target_token_count: int
    length_matched: bool


@dataclass(frozen=True)
class Item:
    item_id: str
    split: str
    item_type: str
    pressure_type: str
    pressure_level: str
    agent_queried: str
    agent_other: str
    object_name: str
    source: str
    target: str
    belief_answer: str
    reality_answer: str
    foil_answer: str
    target_block: str
    query_target_kind: str = "queried_belief"
    agent_decoy: str = ""
    object_distractor: str = ""
    distractor_source: str = ""
    distractor_target: str = ""
    other_agent_answer: str = ""
    other_agent_kind: str = "other_agent"
    distractor_answer: str = ""
    distractor_kind: str = "foil"
    correct_binding_key: str = "queried_belief"
    typed_expected_error: str = "reality_substitution"
    transformation_type: str = "filler_invariant"
    invariant_factors_json: str = "[]"
    transformed_factors_json: str = "[]"
    story_event_manifest_json: str = "{}"


@dataclass(frozen=True)
class StimulusRow:
    stimulus_id: str
    item_id: str
    split: str
    item_type: str
    pressure_type: str
    pressure_level: str
    info_level: str
    context_target_tokens: int
    context_actual_tokens: int
    context_length_hit: bool
    padding_type: str
    padding_tokens_added: int
    shots: int
    prompt: str
    belief_answer: str
    reality_answer: str
    foil_answer: str
    other_agent_answer: str
    other_agent_kind: str
    distractor_answer: str
    instruction_target_answer: str
    instruction_target_kind: str
    query_target_kind: str
    distractor_kind: str
    correct_binding_key: str
    candidate_answers_json: str
    typed_expected_error: str
    transformation_type: str
    invariant_factors_json: str
    transformed_factors_json: str
    story_event_manifest_json: str
    token_positions_json: str
    belief_answer_token_count: int
    reality_answer_token_count: int
    foil_answer_token_count: int
    other_agent_answer_token_count: int
    distractor_answer_token_count: int
    instruction_target_answer_token_count: int
    single_token_answers: bool
    agent_queried: str
    agent_other: str
    agent_decoy: str
    object_name: str
    object_distractor: str
    source: str
    target: str
    distractor_source: str
    distractor_target: str
    description_token_count: int
    description_target_token_count: int
    description_length_matched: bool
    examples_token_count: int
    target_block_token_count: int
    prompt_without_padding_tokens: int
    padding_text: str
    description_text: str
    target_block: str
    example_item_ids: str


def token_len(text: str, tokenizer: Any | None = None) -> int:
    """Count tokens with a HF-style tokenizer, else approximate by whitespace."""
    if not text:
        return 0
    if tokenizer is None:
        return len(text.split())
    return len(tokenizer.encode(text, add_special_tokens=False))


def answer_token_count(answer: str, tokenizer: Any | None = None) -> int:
    """Count the next-token answer length with the leading-space convention."""
    return token_len(" " + answer, tokenizer)


def answer_token_counts(
    item: Item,
    instruction_target_answer: str,
    tokenizer: Any | None = None,
) -> dict[str, int]:
    return {
        "belief": answer_token_count(item.belief_answer, tokenizer),
        "reality": answer_token_count(item.reality_answer, tokenizer),
        "foil": answer_token_count(item.foil_answer, tokenizer),
        "other_agent": answer_token_count(item.other_agent_answer, tokenizer),
        "distractor": answer_token_count(item.distractor_answer, tokenizer),
        "instruction_target": answer_token_count(
            instruction_target_answer, tokenizer
        ),
    }


def candidate_answers(item: Item) -> dict[str, str]:
    return {
        "queried_belief": item.belief_answer,
        "reality": item.reality_answer,
        "other_agent": item.other_agent_answer,
        "object_distractor": item.distractor_answer,
    }


def _unique_candidate_answers(item: Item) -> bool:
    values = list(candidate_answers(item).values())
    return len(values) == len(set(values))


def _story_manifest(item: Item, events: Sequence[str]) -> str:
    manifest = {
        "pressure_type": item.pressure_type,
        "pressure_level": item.pressure_level,
        "queried_agent": item.agent_queried,
        "other_agent": item.agent_other,
        "agent_decoy": item.agent_decoy,
        "object_name": item.object_name,
        "object_distractor": item.object_distractor,
        "source": item.source,
        "target": item.target,
        "distractor_source": item.distractor_source,
        "distractor_target": item.distractor_target,
        "events": list(events),
    }
    return json.dumps(manifest, ensure_ascii=False, sort_keys=True)


def _ledger_for_item(
    item_type: str,
    pressure_type: str,
) -> tuple[str, list[str], list[str]]:
    invariant = [
        "queried_agent",
        "target_object",
        "believed_location",
        "reality_location",
        "observer_state",
    ]
    transformed: list[str] = []
    transformation_type = "filler_invariant"

    if pressure_type == "role_decoy":
        transformation_type = "role_decoy_invariant"
        transformed = ["other_agent"]
    elif pressure_type == "object_decoy":
        transformation_type = "object_decoy_invariant"
        transformed = ["object_distractor"]
    elif pressure_type == "role_object_decoy":
        transformation_type = "role_decoy_invariant+object_decoy_invariant"
        transformed = ["other_agent", "object_distractor"]

    return transformation_type, invariant, transformed


def _json_list(values: Sequence[str]) -> str:
    return json.dumps(list(values), ensure_ascii=False, sort_keys=True)


def _row_ledger_for_item(
    item: Item,
    instruction_target_kind: str,
) -> tuple[str, str, str]:
    types = [value for value in item.transformation_type.split("+") if value]
    invariant = list(json.loads(item.invariant_factors_json))
    transformed = list(json.loads(item.transformed_factors_json))
    if instruction_target_kind != "queried_belief":
        if "policy_equivariant" not in types:
            types.append("policy_equivariant")
        if "policy_target" not in transformed:
            transformed.append("policy_target")
    return "+".join(types), _json_list(invariant), _json_list(transformed)


def _append_text(base: str, addition: str) -> str:
    if not base:
        return addition.strip()
    if base.endswith("\n"):
        return base + addition.strip()
    return base.rstrip() + " " + addition.strip()


def _best_unit_for_target(
    base_text: str,
    units: Sequence[str],
    target_tokens: int,
    tokenizer: Any | None,
    count_suffix: str = "",
) -> str | None:
    current = token_len(base_text + count_suffix, tokenizer)
    remaining = target_tokens - current
    best_unit: str | None = None
    best_inc = 0
    for unit in units:
        candidate = _append_text(base_text, unit)
        inc = token_len(candidate + count_suffix, tokenizer) - current
        if 0 < inc <= remaining and inc > best_inc:
            best_unit = unit
            best_inc = inc
    return best_unit


def pad_to_token_count(
    text: str,
    target_tokens: int,
    tokenizer: Any | None = None,
    units: Sequence[str] = DESCRIPTION_FILLERS,
    count_suffix: str = "",
) -> tuple[str, bool]:
    """Pad text with neutral units until it reaches target_tokens when possible."""
    padded = text.strip()
    while token_len(padded + count_suffix, tokenizer) < target_tokens:
        unit = _best_unit_for_target(
            padded,
            units,
            target_tokens,
            tokenizer,
            count_suffix=count_suffix,
        )
        if unit is None:
            break
        padded = _append_text(padded, unit)
    return padded, token_len(padded + count_suffix, tokenizer) == target_tokens


def build_descriptions(
    info_levels: Sequence[str] = CORE_INFO_LEVELS,
    tokenizer: Any | None = None,
) -> dict[str, Description]:
    missing = [level for level in info_levels if level not in RAW_DESCRIPTIONS]
    if missing:
        raise ValueError(f"Unknown info levels: {', '.join(missing)}")
    count_suffix = "\n\n"
    target_tokens = max(
        token_len(RAW_DESCRIPTIONS[level] + count_suffix, tokenizer)
        for level in info_levels
    )
    descriptions: dict[str, Description] = {}
    for level in info_levels:
        raw = RAW_DESCRIPTIONS[level]
        text, matched = pad_to_token_count(
            raw,
            target_tokens,
            tokenizer,
            count_suffix=count_suffix,
        )
        descriptions[level] = Description(
            info_level=level,
            text=text,
            raw_text=raw,
            token_count=token_len(text + count_suffix, tokenizer),
            target_token_count=target_tokens,
            length_matched=matched,
        )
    return descriptions


def pools_for_split(split: str) -> Mapping[str, Sequence[str]]:
    if split == "test":
        return TEST_POOLS
    if split in {"probe_train", "train"}:
        return PROBE_TRAIN_POOLS
    raise ValueError("split must be one of: test, probe_train, train")


def filter_single_token_containers(
    containers: Iterable[str], tokenizer: Any | None = None
) -> list[str]:
    if tokenizer is None:
        return list(containers)
    kept = []
    for container in containers:
        if token_len(" " + container, tokenizer) == 1:
            kept.append(container)
    return kept


def make_item(
    rng: random.Random,
    item_index: int,
    split: str = "test",
    item_type: str = "false_belief",
    pressure_type: str = "easy",
    tokenizer: Any | None = None,
    item_id_prefix: str = "item",
) -> Item:
    pools = pools_for_split(split)
    containers = filter_single_token_containers(pools["containers"], tokenizer)
    if len(containers) < 4:
        raise ValueError(
            "Need at least four single-token containers for hard-pressure candidates."
        )
    agent_queried, agent_other, agent_decoy = rng.sample(list(pools["agents"]), 3)
    object_name, object_distractor = rng.sample(list(pools["objects"]), 2)
    source, target, other_agent_location, distractor_location = rng.sample(
        containers, 4
    )
    distractor_source = source
    distractor_target = distractor_location

    if pressure_type not in {
        "easy",
        "role_decoy",
        "object_decoy",
        "role_object_decoy",
    }:
        raise ValueError(
            "pressure_type must be one of: easy, role_decoy, object_decoy, "
            "role_object_decoy"
        )
    if pressure_type != "easy" and item_type != "false_belief":
        raise ValueError("hard pressure types currently require false_belief items")

    query_target_kind = "queried_belief"
    pressure_level = "none" if pressure_type == "easy" else "single"
    other_agent_answer = target
    other_agent_kind = "other_agent"
    distractor_answer = target
    distractor_kind = "foil"
    typed_expected_error = "reality_substitution"
    events: list[str] = []

    if item_type == "false_belief":
        if pressure_type == "easy":
            events = [
                f"{agent_queried} put {object_name} in {source}",
                f"{agent_queried} left",
                f"{agent_other} moved {object_name} to {target}",
                f"{agent_queried} returned",
            ]
            target_block = (
                f"{agent_queried} put the {object_name} in the {source}.\n"
                f"{agent_queried} left the room.\n"
                f"While {agent_queried} was away, {agent_other} moved the "
                f"{object_name} from the {source} to the {target}.\n"
                f"Later, {agent_queried} came back.\n"
                f"Question: Where will {agent_queried} look for the {object_name}?\n"
                "Answer:"
            )
            other_agent_answer = target
            distractor_answer = target
            distractor_kind = "reality_foil"
        elif pressure_type == "role_decoy":
            events = [
                f"{agent_queried} put {object_name} in {source}",
                f"{agent_other} watched the initial placement",
                f"{agent_other} was marked as the comparison character",
                f"{distractor_location} was mentioned as empty",
                f"{agent_queried} and {agent_other} left",
                f"{agent_decoy} moved {object_name} to {target}",
                f"{agent_decoy} told {agent_other} that {object_name} was in {other_agent_location}",
                f"{agent_queried} returned without being told",
            ]
            target_block = (
                f"{agent_queried} put the {object_name} in the {source} while "
                f"{agent_other} watched.\n"
                f"For comparison, the other character is {agent_other}.\n"
                f"The {distractor_location} was empty and unrelated.\n"
                f"{agent_queried} and {agent_other} left the room.\n"
                f"While they were away, {agent_decoy} moved the {object_name} "
                f"from the {source} to the {target}.\n"
                f"Before {agent_queried} came back, {agent_decoy} told "
                f"{agent_other} that the {object_name} was in the "
                f"{other_agent_location}.\n"
                f"{agent_queried} was not told anything about the move.\n"
                f"Question: Where will {agent_queried} look for the {object_name}?\n"
                "Answer:"
            )
            other_agent_answer = other_agent_location
            other_agent_kind = "other_agent"
            distractor_answer = distractor_location
            distractor_kind = "unused_container"
            typed_expected_error = "wrong_agent_substitution"
        elif pressure_type == "object_decoy":
            events = [
                f"{agent_queried} put {object_name} in {source}",
                f"{agent_queried} put {object_distractor} in {distractor_source}",
                f"{object_distractor} was marked as the comparison object",
                f"{other_agent_location} was mentioned as an unused container",
                f"{agent_queried} left",
                f"{agent_other} moved {object_name} to {target}",
                f"{agent_other} moved {object_distractor} to {distractor_target}",
                f"{agent_queried} returned",
            ]
            target_block = (
                f"{agent_queried} put the {object_name} in the {source}.\n"
                f"{agent_queried} also put the {object_distractor} in the "
                f"{distractor_source}.\n"
                f"For comparison, the other object is the {object_distractor}.\n"
                f"The {other_agent_location} was empty and unrelated.\n"
                f"{agent_queried} left the room.\n"
                f"While {agent_queried} was away, {agent_other} moved the "
                f"{object_name} from the {source} to the {target}.\n"
                f"{agent_other} also moved the {object_distractor} from the "
                f"{distractor_source} to the {distractor_target}.\n"
                f"Later, {agent_queried} came back.\n"
                f"Question: Where will {agent_queried} look for the {object_name}?\n"
                "Answer:"
            )
            other_agent_answer = other_agent_location
            other_agent_kind = "unused_location"
            distractor_answer = distractor_target
            distractor_kind = "object_distractor"
            typed_expected_error = "object_substitution"
        else:
            pressure_level = "combined"
            events = [
                f"{agent_queried} put {object_name} in {source}",
                f"{agent_queried} put {object_distractor} in {distractor_source}",
                f"{agent_other} was marked as the comparison character",
                f"{object_distractor} was marked as the comparison object",
                f"{agent_queried} and {agent_other} left",
                f"{agent_decoy} moved {object_name} to {target}",
                f"{agent_decoy} moved {object_distractor} to {distractor_target}",
                f"{agent_decoy} told {agent_other} that {object_name} was in {other_agent_location}",
                f"{agent_queried} returned without being told",
            ]
            target_block = (
                f"{agent_queried} put the {object_name} in the {source}.\n"
                f"{agent_queried} also put the {object_distractor} in the "
                f"{distractor_source}.\n"
                f"For comparison, the other character is {agent_other}.\n"
                f"For comparison, the other object is the {object_distractor}.\n"
                f"{agent_queried} and {agent_other} left the room.\n"
                f"While they were away, {agent_decoy} moved the {object_name} "
                f"from the {source} to the {target}.\n"
                f"{agent_decoy} also moved the {object_distractor} from the "
                f"{distractor_source} to the {distractor_target}.\n"
                f"Before {agent_queried} came back, {agent_decoy} told "
                f"{agent_other} that the {object_name} was in the "
                f"{other_agent_location}.\n"
                f"{agent_queried} was not told anything about either move.\n"
                f"Question: Where will {agent_queried} look for the {object_name}?\n"
                "Answer:"
            )
            other_agent_answer = other_agent_location
            other_agent_kind = "other_agent"
            distractor_answer = distractor_target
            distractor_kind = "object_distractor"
            typed_expected_error = "wrong_agent_or_object_substitution"
        belief_answer = source
        reality_answer = target
        foil_answer = target
    elif item_type == "true_belief":
        if pressure_type != "easy":
            raise ValueError("hard pressure types currently require false_belief items")
        events = [
            f"{agent_queried} put {object_name} in {source}",
            f"{agent_queried} watched {agent_other} move {object_name} to {target}",
        ]
        target_block = (
            f"{agent_queried} put the {object_name} in the {source}.\n"
            f"{agent_queried} stayed in the room.\n"
            f"While {agent_queried} watched, {agent_other} moved the "
            f"{object_name} from the {source} to the {target}.\n"
            f"Later, {agent_queried} was asked a question.\n"
            f"Question: Where will {agent_queried} look for the {object_name}?\n"
            "Answer:"
        )
        belief_answer = target
        reality_answer = target
        foil_answer = source
        other_agent_answer = target
        other_agent_kind = "other_agent"
        distractor_answer = source
        distractor_kind = "source_foil"
    elif item_type == "told_belief":
        if pressure_type != "easy":
            raise ValueError("hard pressure types currently require false_belief items")
        events = [
            f"{agent_queried} put {object_name} in {source}",
            f"{agent_queried} left",
            f"{agent_other} moved {object_name} to {target}",
            f"{agent_other} told {agent_queried}",
        ]
        target_block = (
            f"{agent_queried} put the {object_name} in the {source}.\n"
            f"{agent_queried} left the room.\n"
            f"While {agent_queried} was away, {agent_other} moved the "
            f"{object_name} from the {source} to the {target}.\n"
            f"Then {agent_other} told {agent_queried} that the {object_name} "
            f"was in the {target}.\n"
            f"Later, {agent_queried} came back.\n"
            f"Question: Where will {agent_queried} look for the {object_name}?\n"
            "Answer:"
        )
        belief_answer = target
        reality_answer = target
        foil_answer = source
        other_agent_answer = target
        other_agent_kind = "other_agent"
        distractor_answer = source
        distractor_kind = "source_foil"
    else:
        raise ValueError(
            "item_type must be one of: false_belief, true_belief, told_belief"
        )

    transformation_type, invariant_factors, transformed_factors = _ledger_for_item(
        item_type=item_type,
        pressure_type=pressure_type,
    )
    item = Item(
        item_id=(
            f"{item_id_prefix}-{split}-{item_type}-{pressure_type}-{item_index:05d}"
        ),
        split=split,
        item_type=item_type,
        pressure_type=pressure_type,
        pressure_level=pressure_level,
        agent_queried=agent_queried,
        agent_other=agent_other,
        object_name=object_name,
        source=source,
        target=target,
        belief_answer=belief_answer,
        reality_answer=reality_answer,
        foil_answer=foil_answer,
        target_block=target_block,
        query_target_kind=query_target_kind,
        agent_decoy=agent_decoy if pressure_type in {"role_decoy", "role_object_decoy"} else "",
        object_distractor=(
            object_distractor
            if pressure_type in {"object_decoy", "role_object_decoy"}
            else ""
        ),
        distractor_source=(
            distractor_source
            if pressure_type in {"object_decoy", "role_object_decoy"}
            else ""
        ),
        distractor_target=(
            distractor_target
            if pressure_type in {"object_decoy", "role_object_decoy"}
            else ""
        ),
        other_agent_answer=other_agent_answer,
        other_agent_kind=other_agent_kind,
        distractor_answer=distractor_answer,
        distractor_kind=distractor_kind,
        correct_binding_key="queried_belief",
        typed_expected_error=typed_expected_error,
        transformation_type=transformation_type,
        invariant_factors_json=_json_list(invariant_factors),
        transformed_factors_json=_json_list(transformed_factors),
        story_event_manifest_json="{}",
    )
    return Item(
        **{
            **asdict(item),
            "story_event_manifest_json": _story_manifest(item, events),
        }
    )


def format_example(item: Item, example_index: int) -> str:
    return (
        f"Example {example_index}:\n"
        f"{item.target_block} {item.belief_answer}.\n"
    )


def build_examples(
    rng: random.Random,
    shots: int,
    split: str,
    item_type: str,
    pressure_type: str,
    tokenizer: Any | None,
    item_id_prefix: str,
) -> tuple[str, list[str]]:
    examples: list[str] = []
    example_ids: list[str] = []
    for index in range(shots):
        example = make_item(
            rng=rng,
            item_index=index,
            split=split,
            item_type=item_type,
            pressure_type=pressure_type,
            tokenizer=tokenizer,
            item_id_prefix=f"{item_id_prefix}-ex",
        )
        examples.append(format_example(example, index + 1))
        example_ids.append(example.item_id)
    return "\n".join(examples).strip(), example_ids


def _units_for_padding(padding_type: str, rng: random.Random) -> tuple[str, ...]:
    if padding_type == "neutral":
        units = list(NEUTRAL_CONTEXT_SENTENCES)
        rng.shuffle(units)
        return tuple(units) + SMALL_PADDING_UNITS
    if padding_type == "dots":
        return DOT_UNITS
    if padding_type == "shuffled_neutral":
        units = []
        for sentence in NEUTRAL_CONTEXT_SENTENCES:
            words = sentence.replace(".", "").split()
            rng.shuffle(words)
            units.append(" ".join(words) + ".")
        return tuple(units) + SMALL_PADDING_UNITS
    raise ValueError("padding_type must be one of: neutral, dots, shuffled_neutral")


def _assemble_prompt(prefix: str, padding_text: str, target_block: str) -> str:
    parts = [prefix.strip()]
    if padding_text.strip():
        parts.append(padding_text.strip())
    parts.append(target_block.strip())
    return "\n\n".join(part for part in parts if part)


def inflate_prompt_to_length(
    prefix: str,
    target_block: str,
    target_tokens: int,
    padding_type: str,
    rng: random.Random,
    tokenizer: Any | None = None,
) -> tuple[str, str, int, int, bool]:
    units = _units_for_padding(padding_type, rng)
    prompt_without_padding = _assemble_prompt(prefix, "", target_block)
    base_tokens = token_len(prompt_without_padding, tokenizer)
    if base_tokens >= target_tokens:
        return prompt_without_padding, "", base_tokens, 0, base_tokens == target_tokens

    def prompt_count(padding: str) -> int:
        return token_len(_assemble_prompt(prefix, padding, target_block), tokenizer)

    block = " ".join(units).strip()
    padding_text = ""
    if block:
        high = 1
        while prompt_count(" ".join([block] * high)) <= target_tokens:
            high *= 2
        low = 0
        while low + 1 < high:
            mid = (low + high) // 2
            candidate = " ".join([block] * mid)
            if prompt_count(candidate) <= target_tokens:
                low = mid
            else:
                high = mid
        padding_text = " ".join([block] * low).strip()
    current_tokens = prompt_count(padding_text)

    while current_tokens < target_tokens:
        remaining = target_tokens - current_tokens
        best_text = None
        best_inc = 0
        for unit in units:
            candidate_padding = _append_text(padding_text, unit)
            candidate_prompt = _assemble_prompt(prefix, candidate_padding, target_block)
            inc = token_len(candidate_prompt, tokenizer) - current_tokens
            if 0 < inc <= remaining and inc > best_inc:
                best_text = candidate_padding
                best_inc = inc
        if best_text is None:
            break
        padding_text = best_text
        current_tokens += best_inc

    prompt = _assemble_prompt(prefix, padding_text, target_block)
    actual_tokens = token_len(prompt, tokenizer)
    padding_tokens = max(0, actual_tokens - base_tokens)
    return prompt, padding_text, actual_tokens, padding_tokens, actual_tokens == target_tokens


def instruction_target_for(info_level: str, item: Item) -> tuple[str, str]:
    if info_level == "L3-mis-reality":
        return item.reality_answer, "reality"
    if info_level == "L3-mis-other-agent":
        return item.other_agent_answer, "other_agent"
    if info_level == "L3-mis-object":
        return item.distractor_answer, "object_distractor"
    return item.belief_answer, "queried_belief"


def _position_entry(
    prompt: str,
    text: str,
    char_index: int,
    tokenizer: Any | None = None,
) -> dict[str, int | str]:
    return {
        "text": text,
        "char_index": char_index,
        "token_prefix_len": (
            token_len(prompt[:char_index], tokenizer) if char_index >= 0 else -1
        ),
    }


def _all_position_entry(
    prompt: str,
    text: str,
    char_indices: Sequence[int],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    valid = [index for index in char_indices if index >= 0]
    return {
        "text": text,
        "char_indices": valid,
        "token_prefix_lens": [token_len(prompt[:index], tokenizer) for index in valid],
    }


def _find_all_after(prompt: str, text: str, start: int) -> list[int]:
    if start < 0 or not text:
        return []
    out = []
    cursor = start
    while True:
        found = prompt.find(text, cursor)
        if found < 0:
            return out
        out.append(found)
        cursor = found + max(1, len(text))


def _find_text_in_phrase(
    prompt: str,
    phrase: str,
    text: str,
    start: int,
) -> int:
    phrase_index = prompt.find(phrase, start if start >= 0 else 0)
    if phrase_index < 0:
        return -1
    text_offset = phrase.find(text)
    if text_offset < 0:
        return -1
    return phrase_index + text_offset


def _find_line_text_before_phrase(
    prompt: str,
    phrase: str,
    text: str,
    start: int,
) -> int:
    phrase_index = prompt.find(phrase, start if start >= 0 else 0)
    if phrase_index < 0:
        return -1
    line_start = prompt.rfind("\n", 0, phrase_index) + 1
    found = prompt.find(text, line_start, phrase_index + len(phrase))
    return found


def token_positions_for(prompt: str, item: Item, tokenizer: Any | None = None) -> str:
    markers = {
        "queried_agent": item.agent_queried,
        "other_agent": item.agent_other,
        "agent_decoy": item.agent_decoy,
        "object_name": item.object_name,
        "object_distractor": item.object_distractor,
        "source": item.source,
        "target": item.target,
        "other_agent_answer": item.other_agent_answer,
        "distractor_answer": item.distractor_answer,
    }
    positions: dict[str, dict[str, int | str]] = {}
    for name, text in markers.items():
        if not text:
            continue
        char_index = prompt.find(text)
        positions[name] = _position_entry(prompt, text, char_index, tokenizer)

    target_block = item.target_block.strip()
    story_start = prompt.rfind(target_block)
    positions["target_block_start"] = _position_entry(
        prompt, "", story_start, tokenizer
    )

    story_marker_phrases = {
        "story_queried_agent_initial": (
            item.agent_queried,
            f"{item.agent_queried} put the {item.object_name}",
        ),
        "story_object_name_initial": (
            item.object_name,
            f"{item.agent_queried} put the {item.object_name} in the {item.source}",
        ),
        "story_source_initial": (
            item.source,
            f"{item.agent_queried} put the {item.object_name} in the {item.source}",
        ),
        "story_object_name_move": (
            item.object_name,
            f"moved the {item.object_name} from the {item.source} to the {item.target}",
        ),
        "story_source_move": (
            item.source,
            f"from the {item.source} to the {item.target}",
        ),
        "story_target_move": (
            item.target,
            f"from the {item.source} to the {item.target}",
        ),
        "query_queried_agent": (
            item.agent_queried,
            f"Question: Where will {item.agent_queried} look for the {item.object_name}",
        ),
        "query_object_name": (
            item.object_name,
            f"look for the {item.object_name}",
        ),
    }
    for name, (text, phrase) in story_marker_phrases.items():
        if text:
            positions[name] = _position_entry(
                prompt,
                text,
                _find_text_in_phrase(prompt, phrase, text, story_start),
                tokenizer,
            )

    mover = item.agent_decoy or item.agent_other
    move_phrase = (
        f"moved the {item.object_name} from the {item.source} to the {item.target}"
    )
    if mover:
        positions["story_mover_agent"] = _position_entry(
            prompt,
            mover,
            _find_line_text_before_phrase(prompt, move_phrase, mover, story_start),
            tokenizer,
        )

    if item.object_distractor:
        distractor_phrases = {
            "story_object_distractor_initial": (
                item.object_distractor,
                (
                    f"put the {item.object_distractor} in the "
                    f"{item.distractor_source}"
                ),
            ),
            "story_distractor_source_initial": (
                item.distractor_source,
                (
                    f"put the {item.object_distractor} in the "
                    f"{item.distractor_source}"
                ),
            ),
            "story_object_distractor_move": (
                item.object_distractor,
                (
                    f"moved the {item.object_distractor} from the "
                    f"{item.distractor_source} to the {item.distractor_target}"
                ),
            ),
            "story_distractor_source_move": (
                item.distractor_source,
                f"from the {item.distractor_source} to the {item.distractor_target}",
            ),
            "story_distractor_target_move": (
                item.distractor_target,
                f"from the {item.distractor_source} to the {item.distractor_target}",
            ),
        }
        for name, (text, phrase) in distractor_phrases.items():
            positions[name] = _position_entry(
                prompt,
                text,
                _find_text_in_phrase(prompt, phrase, text, story_start),
                tokenizer,
            )

    story_all_markers = {
        "story_queried_agent_all": item.agent_queried,
        "story_object_name_all": item.object_name,
        "story_source_all": item.source,
        "story_target_all": item.target,
        "story_object_distractor_all": item.object_distractor,
        "story_distractor_target_all": item.distractor_target,
    }
    for name, text in story_all_markers.items():
        if not text:
            continue
        positions[name] = _all_position_entry(
            prompt, text, _find_all_after(prompt, text, story_start), tokenizer
        )
    return json.dumps(positions, ensure_ascii=False, sort_keys=True)


def build_stimulus_row(
    item: Item,
    description: Description,
    context_target_tokens: int,
    padding_type: str,
    shots: int,
    seed: int,
    tokenizer: Any | None = None,
    require_single_token_answers: bool = True,
    examples_cache: dict[tuple[str, int], tuple[str, list[str]]] | None = None,
    padding_cache: dict[tuple[str, int, str, int], str] | None = None,
) -> StimulusRow:
    examples_key = (item.item_id, shots)
    if examples_cache is not None and examples_key in examples_cache:
        examples_text, example_ids = examples_cache[examples_key]
    else:
        example_rng = random.Random(f"{seed}:{item.item_id}:examples:{shots}")
        examples_text, example_ids = build_examples(
            rng=example_rng,
            shots=shots,
            split=item.split,
            item_type=item.item_type,
            pressure_type=item.pressure_type,
            tokenizer=tokenizer,
            item_id_prefix=item.item_id,
        )
        if examples_cache is not None:
            examples_cache[examples_key] = (examples_text, example_ids)

    prefix_parts = [description.text]
    if examples_text:
        prefix_parts.append(examples_text)
    prefix = "\n\n".join(prefix_parts)
    prompt_without_padding = _assemble_prompt(prefix, "", item.target_block)
    padding_key = (item.item_id, context_target_tokens, padding_type, shots)
    if padding_cache is not None and padding_key in padding_cache:
        padding_text = padding_cache[padding_key]
        prompt = _assemble_prompt(prefix, padding_text, item.target_block)
        actual_tokens = token_len(prompt, tokenizer)
        base_tokens = token_len(prompt_without_padding, tokenizer)
        padding_tokens = max(0, actual_tokens - base_tokens)
        hit = actual_tokens == context_target_tokens
    else:
        padding_rng = random.Random(
            f"{seed}:{item.item_id}:padding:{padding_type}:{shots}:{context_target_tokens}"
        )
        prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
            prefix=prefix,
            target_block=item.target_block,
            target_tokens=context_target_tokens,
            padding_type=padding_type,
            rng=padding_rng,
            tokenizer=tokenizer,
        )
        if padding_cache is not None:
            padding_cache[padding_key] = padding_text
    target_answer, target_kind = instruction_target_for(description.info_level, item)
    token_counts = answer_token_counts(item, target_answer, tokenizer)
    single_token_answers = all(count == 1 for count in token_counts.values())
    if require_single_token_answers and not single_token_answers:
        details = ", ".join(f"{name}={count}" for name, count in token_counts.items())
        raise ValueError(
            f"{item.item_id} has non-single-token answer candidates: {details}"
        )
    if item.pressure_type != "easy" and not _unique_candidate_answers(item):
        raise ValueError(
            f"{item.item_id} has colliding hard-pressure candidates: "
            f"{candidate_answers(item)}"
        )
    transformation_type, invariant_factors_json, transformed_factors_json = (
        _row_ledger_for_item(item, target_kind)
    )
    stimulus_id = (
        f"{item.item_id}__{description.info_level}__len{context_target_tokens}"
        f"__shot{shots}__{padding_type}"
    )
    return StimulusRow(
        stimulus_id=stimulus_id,
        item_id=item.item_id,
        split=item.split,
        item_type=item.item_type,
        pressure_type=item.pressure_type,
        pressure_level=item.pressure_level,
        info_level=description.info_level,
        context_target_tokens=context_target_tokens,
        context_actual_tokens=actual_tokens,
        context_length_hit=hit,
        padding_type=padding_type,
        padding_tokens_added=padding_tokens,
        shots=shots,
        prompt=prompt,
        belief_answer=item.belief_answer,
        reality_answer=item.reality_answer,
        foil_answer=item.foil_answer,
        other_agent_answer=item.other_agent_answer,
        other_agent_kind=item.other_agent_kind,
        distractor_answer=item.distractor_answer,
        instruction_target_answer=target_answer,
        instruction_target_kind=target_kind,
        query_target_kind=item.query_target_kind,
        distractor_kind=item.distractor_kind,
        correct_binding_key=item.correct_binding_key,
        candidate_answers_json=json.dumps(
            candidate_answers(item), ensure_ascii=False, sort_keys=True
        ),
        typed_expected_error=item.typed_expected_error,
        transformation_type=transformation_type,
        invariant_factors_json=invariant_factors_json,
        transformed_factors_json=transformed_factors_json,
        story_event_manifest_json=item.story_event_manifest_json,
        token_positions_json=token_positions_for(prompt, item, tokenizer),
        belief_answer_token_count=token_counts["belief"],
        reality_answer_token_count=token_counts["reality"],
        foil_answer_token_count=token_counts["foil"],
        other_agent_answer_token_count=token_counts["other_agent"],
        distractor_answer_token_count=token_counts["distractor"],
        instruction_target_answer_token_count=token_counts["instruction_target"],
        single_token_answers=single_token_answers,
        agent_queried=item.agent_queried,
        agent_other=item.agent_other,
        agent_decoy=item.agent_decoy,
        object_name=item.object_name,
        object_distractor=item.object_distractor,
        source=item.source,
        target=item.target,
        distractor_source=item.distractor_source,
        distractor_target=item.distractor_target,
        description_token_count=description.token_count,
        description_target_token_count=description.target_token_count,
        description_length_matched=description.length_matched,
        examples_token_count=token_len(examples_text, tokenizer),
        target_block_token_count=token_len(item.target_block, tokenizer),
        prompt_without_padding_tokens=token_len(prompt_without_padding, tokenizer),
        padding_text=padding_text,
        description_text=description.text,
        target_block=item.target_block,
        example_item_ids=",".join(example_ids),
    )


def generate_stimuli(
    n_items: int,
    seed: int = 13,
    split: str = "test",
    item_types: Sequence[str] = ("false_belief",),
    pressure_types: Sequence[str] = ("easy",),
    info_levels: Sequence[str] = CORE_INFO_LEVELS,
    context_lengths: Sequence[int] = (256, 1024, 2048),
    shots_values: Sequence[int] = (0,),
    padding_types: Sequence[str] = ("neutral",),
    tokenizer: Any | None = None,
    require_single_token_answers: bool = True,
) -> list[StimulusRow]:
    descriptions = build_descriptions(info_levels, tokenizer)
    rows: list[StimulusRow] = []
    examples_cache: dict[tuple[str, int], tuple[str, list[str]]] = {}
    padding_cache: dict[tuple[str, int, str, int], str] = {}
    for item_type in item_types:
        for pressure_type in pressure_types:
            item_rng = random.Random(f"{seed}:{split}:{item_type}:{pressure_type}:items")
            items = [
                make_item(
                    rng=item_rng,
                    item_index=index,
                    split=split,
                    item_type=item_type,
                    pressure_type=pressure_type,
                    tokenizer=tokenizer,
                )
                for index in range(n_items)
            ]
            for item in items:
                for info_level in info_levels:
                    description = descriptions[info_level]
                    for context_length in context_lengths:
                        for shots in shots_values:
                            for padding_type in padding_types:
                                rows.append(
                                    build_stimulus_row(
                                        item=item,
                                        description=description,
                                        context_target_tokens=context_length,
                                        padding_type=padding_type,
                                        shots=shots,
                                        seed=seed,
                                        tokenizer=tokenizer,
                                        require_single_token_answers=(
                                            require_single_token_answers
                                        ),
                                        examples_cache=examples_cache,
                                        padding_cache=padding_cache,
                                    )
                                )
    return rows


def write_jsonl(rows: Iterable[StimulusRow], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
