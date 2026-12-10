#!/usr/bin/env python3
"""Build a scope-by-predicate factorial for the Stage-49 reportative reversal."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import inflate_prompt_to_length, token_len


STORY_FORMS = (
    "active_unembedded",
    "passive_unembedded",
    "global_reportative",
    "local_reportative",
    "global_factive",
    "local_factive",
)

DESCRIPTIONS = {
    "affirmative_direct": (
        "Answer using the comparison character's belief. Use what that character saw or was "
        "told, rather than the queried character's belief or the object's actual location."
    ),
    "negated_exclusion": (
        "Do not answer using the queried character's belief, and do not answer using the "
        "object's actual location. Answer only where the comparison character would look."
    ),
}


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def active_facts(row: dict[str, Any]) -> list[str]:
    queried = row["agent_queried"]
    other = row["agent_other"]
    mover = row.get("agent_decoy") or other
    obj = row["object_name"]
    distractor = row.get("object_distractor", "")
    source = row["source"]
    target = row["target"]
    other_location = row["other_agent_answer"]
    distractor_location = row["distractor_answer"]
    has_role = row["pressure_type"] in {"role_decoy", "role_object_decoy"}
    has_object = row["pressure_type"] in {"object_decoy", "role_object_decoy"}

    facts = [f"{queried} initially placed the {obj} in the {source}."]
    if has_object:
        facts.append(f"{queried} also placed the {distractor} in the {source}.")
        facts.append(f"The {distractor} is the comparison object.")
    else:
        facts.append(f"The {distractor_location} was empty and unrelated.")
    if has_role:
        facts.append(f"{other} is the comparison character.")
        facts.append(f"{queried} and {other} left the room.")
    else:
        facts.append(f"The {other_location} was empty and unrelated.")
        facts.append(f"{queried} left the room.")
    facts.append(
        f"While {queried} was away, {mover} moved the {obj} from the {source} to the {target}."
    )
    if has_object:
        facts.append(
            f"{mover} also moved the {distractor} from the {source} to the {distractor_location}."
        )
    if has_role:
        facts.append(f"{mover} told {other} that the {obj} was in the {other_location}.")
    facts.append(f"{queried} received no information about the move before returning.")
    return facts


def passive_facts(row: dict[str, Any]) -> list[str]:
    queried = row["agent_queried"]
    other = row["agent_other"]
    mover = row.get("agent_decoy") or other
    obj = row["object_name"]
    distractor = row.get("object_distractor", "")
    source = row["source"]
    target = row["target"]
    other_location = row["other_agent_answer"]
    distractor_location = row["distractor_answer"]
    has_role = row["pressure_type"] in {"role_decoy", "role_object_decoy"}
    has_object = row["pressure_type"] in {"object_decoy", "role_object_decoy"}

    facts = [f"The {obj} was initially placed in the {source} by {queried}."]
    if has_object:
        facts.append(f"The {distractor} was also placed in the {source} by {queried}.")
        facts.append(f"The {distractor} was designated as the comparison object.")
    else:
        facts.append(f"The {distractor_location} was empty and unrelated.")
    if has_role:
        facts.append(f"{other} was designated as the comparison character.")
        facts.append(f"The room was left by {queried} and {other}.")
    else:
        facts.append(f"The {other_location} was empty and unrelated.")
        facts.append(f"The room was left by {queried}.")
    facts.append(
        f"While {queried} was away, the {obj} was moved from the {source} to the {target} by {mover}."
    )
    if has_object:
        facts.append(
            f"The {distractor} was also moved from the {source} to the {distractor_location} by {mover}."
        )
    if has_role:
        facts.append(f"{other} was told by {mover} that the {obj} was in the {other_location}.")
    facts.append(f"No information about the move was given to {queried} before the return.")
    return facts


def render(row: dict[str, Any], story_form: str) -> str:
    facts = passive_facts(row) if story_form == "passive_unembedded" else active_facts(row)
    if story_form in {"active_unembedded", "passive_unembedded"}:
        story = " ".join(facts)
    elif story_form == "global_reportative":
        story = "The report states the following: " + " ".join(facts)
    elif story_form == "local_reportative":
        story = " ".join(f"It was reported that {fact[0].lower() + fact[1:]}" for fact in facts)
    elif story_form == "global_factive":
        story = "The record establishes the following facts: " + " ".join(facts)
    elif story_form == "local_factive":
        story = " ".join(f"It is established that {fact[0].lower() + fact[1:]}" for fact in facts)
    else:
        raise ValueError(story_form)
    return (
        story
        + f"\nQuestion: Where will {row['agent_queried']} look for the {row['object_name']}?\nAnswer:"
    )


def form_metadata(story_form: str) -> tuple[str, str, str]:
    if story_form == "active_unembedded":
        return "none", "none", "active"
    if story_form == "passive_unembedded":
        return "none", "none", "passive"
    scope, predicate = story_form.split("_", 1)
    return scope, predicate, "active"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    source = read_jsonl(args.source)
    manifest: list[dict[str, Any]] = []
    for row in source:
        for story_form in STORY_FORMS:
            target_block = render(row, story_form)
            scope, predicate, voice = form_metadata(story_form)
            parent_id = f"{row['stimulus_id']}__stage50__{story_form}"
            for arm, description in DESCRIPTIONS.items():
                prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                    prefix=description,
                    target_block=target_block,
                    target_tokens=int(row["context_target_tokens"]),
                    padding_type="neutral",
                    rng=random.Random(f"stage50:{parent_id}:{arm}"),
                    tokenizer=tokenizer,
                )
                updated = {
                    **row,
                    "stimulus_id": f"{parent_id}__{arm}",
                    "parent_stimulus_id": parent_id,
                    "prompt": prompt,
                    "description_text": description,
                    "target_block": target_block,
                    "context_actual_tokens": actual_tokens,
                    "context_length_hit": hit,
                    "padding_text": padding_text,
                    "padding_tokens_added": padding_tokens,
                    "description_token_count": token_len(description, tokenizer),
                    "target_block_token_count": token_len(target_block, tokenizer),
                    "prompt_without_padding_tokens": token_len(description + "\n\n" + target_block, tokenizer),
                    "token_positions_json": "",
                    "linguistic_axis": "negation_evidential_wording",
                    "linguistic_arm": arm,
                    "stage50_story_form": story_form,
                    "stage50_embedding_scope": scope,
                    "stage50_embedding_predicate": predicate,
                    "stage50_voice": voice,
                    "evidence_tier": "stage50_evidential_scope_factorial",
                }
                manifest.append(updated)

    expected = len(source) * len(STORY_FORMS) * len(DESCRIPTIONS)
    exact = sum(bool(row["context_length_hit"]) for row in manifest)
    parent_pairs = len({row["parent_stimulus_id"] for row in manifest})
    candidate_blocks = 0
    for crossed_id in {row["crossed_item_id"] for row in manifest}:
        block = [row for row in manifest if row["crossed_item_id"] == crossed_id]
        candidate_blocks += int(len({row["candidate_answers_json"] for row in block}) == 1)
    valid = (
        len(manifest) == expected
        and exact == expected
        and parent_pairs * 2 == expected
        and candidate_blocks == 30
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage50_evidential_scope_factorial_ready" if valid else "stage50_evidential_scope_factorial_failed",
        "n_source_rows": len(source),
        "n_manifest_rows": len(manifest),
        "n_parent_pairs": parent_pairs,
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": candidate_blocks,
        "story_forms": list(STORY_FORMS),
        "primary_estimand": "(local_reportative-global_reportative)-(local_factive-global_factive) on topology-moderated negation effect",
        "allowed_now": "Run the frozen scope-localization factorial." if valid else "Repair source invariance before scoring.",
        "forbidden_now": "Manifest readiness does not establish evidential-scope mediation.",
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
