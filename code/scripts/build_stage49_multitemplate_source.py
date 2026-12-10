#!/usr/bin/env python3
"""Expand crossed-pressure items into diverse semantic-equivalent templates."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import inflate_prompt_to_length, token_len, token_positions_for


TEMPLATES = (
    "canonical_narrative",
    "structured_event_log",
    "passive_voice_report",
    "compact_indirect_report",
)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def render(row: dict[str, Any], template: str) -> str:
    if template == "canonical_narrative":
        return str(row["target_block"])
    q = row["agent_queried"]
    other = row["agent_other"]
    mover = row.get("agent_decoy") or other
    obj = row["object_name"]
    obj_decoy = row.get("object_distractor", "")
    source = row["source"]
    target = row["target"]
    other_location = row["other_agent_answer"]
    distractor_location = row["distractor_answer"]
    family = row["pressure_type"]
    has_role = family in {"role_decoy", "role_object_decoy"}
    has_object = family in {"object_decoy", "role_object_decoy"}

    facts = [f"{q} initially placed the {obj} in the {source}."]
    if has_object:
        facts.append(f"{q} also placed the {obj_decoy} in the {source}.")
    if has_role:
        facts.append(f"{other} is the comparison character.")
    else:
        facts.append(f"The {other_location} was empty and unrelated.")
    if has_object:
        facts.append(f"The {obj_decoy} is the comparison object.")
    else:
        facts.append(f"The {distractor_location} was empty and unrelated.")
    if has_role:
        facts.append(f"{q} and {other} left the room.")
    else:
        facts.append(f"{q} left the room.")
    facts.append(f"While {q} was away, {mover} moved the {obj} from the {source} to the {target}.")
    if has_object:
        facts.append(
            f"{mover} also moved the {obj_decoy} from the {source} to the {distractor_location}."
        )
    if has_role:
        facts.append(f"{mover} told {other} that the {obj} was in the {other_location}.")
    facts.append(f"{q} received no information about the move before returning.")
    question = f"Question: Where will {q} look for the {obj}?\nAnswer:"

    if template == "structured_event_log":
        labels = ["Initial state", "Context", "Role status", "Departure", "Update", "Evidence", "Return"]
        lines = [f"{labels[index % len(labels)]} {index + 1}: {fact}" for index, fact in enumerate(facts)]
        return "Event record:\n" + "\n".join(lines) + "\n" + question
    if template == "passive_voice_report":
        report = " ".join(f"It was reported that {fact[0].lower() + fact[1:]}" for fact in facts)
        return report + "\n" + question
    if template == "compact_indirect_report":
        return "The case record states the following: " + " ".join(facts) + "\n" + question
    raise ValueError(template)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--full-output", required=True)
    parser.add_argument("--pilot-output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--pilot-items", type=int, default=12)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    source = read_jsonl(args.source)
    output: list[dict[str, Any]] = []
    for row in source:
        for template in TEMPLATES:
            target_block = render(row, template)
            prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                prefix=row["description_text"],
                target_block=target_block,
                target_tokens=int(row["context_target_tokens"]),
                padding_type="neutral",
                rng=random.Random(f"stage49:{row['stimulus_id']}:{template}"),
                tokenizer=tokenizer,
            )
            updated = {
                **row,
                "stimulus_id": f"{row['stimulus_id']}__template__{template}",
                "prompt": prompt,
                "target_block": target_block,
                "context_actual_tokens": actual_tokens,
                "context_length_hit": hit,
                "padding_text": padding_text,
                "padding_tokens_added": padding_tokens,
                "target_block_token_count": token_len(target_block, tokenizer),
                "prompt_without_padding_tokens": token_len(row["description_text"] + "\n\n" + target_block, tokenizer),
                "story_template_family": template,
                "evidence_tier": "stage49_multitemplate_crossed_source",
            }
            updated["token_positions_json"] = token_positions_for(
                prompt, type("ItemView", (), updated)(), tokenizer
            )
            output.append(updated)

    crossed_ids = sorted({row["crossed_item_id"] for row in output})
    pilot_ids = set(crossed_ids[: args.pilot_items])
    pilot = [row for row in output if row["crossed_item_id"] in pilot_ids]
    for path, rows in ((Path(args.full_output), output), (Path(args.pilot_output), pilot)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    expected_full = 30 * 3 * 2 * len(TEMPLATES)
    expected_pilot = args.pilot_items * 3 * 2 * len(TEMPLATES)
    exact = sum(bool(row["context_length_hit"]) for row in output)
    candidate_blocks = 0
    for crossed_id in crossed_ids:
        block = [row for row in output if row["crossed_item_id"] == crossed_id]
        candidate_blocks += int(len({row["candidate_answers_json"] for row in block}) == 1)
    valid = len(output) == expected_full and len(pilot) == expected_pilot and exact == len(output) and candidate_blocks == 30
    decision = {
        "decision": "stage49_multitemplate_source_ready" if valid else "stage49_multitemplate_source_failed",
        "template_families": list(TEMPLATES),
        "n_crossed_items": len(crossed_ids),
        "n_full_source_rows": len(output),
        "n_pilot_items": args.pilot_items,
        "n_pilot_source_rows": len(pilot),
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": candidate_blocks,
        "full_linguistic_rows_after_11_arms": len(output) * 11,
        "pilot_linguistic_rows_after_11_arms": len(pilot) * 11,
    }
    Path(args.decision).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
