#!/usr/bin/env python3
"""Build a frozen ternary linguistic-composition lattice."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_stage50_evidential_scope_factorial import active_facts, passive_facts
from tom_experiment.stimuli import inflate_prompt_to_length, token_len


PREDICATES = ("reportative", "factive")
ARMS = ("affirmative_direct", "negated_exclusion")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def description(arm: str, exclusion_first: int) -> str:
    if arm == "affirmative_direct":
        target = "Answer using the comparison character's belief."
        exclusion = (
            "Use what that character saw or was told, rather than the queried "
            "character's belief or the object's actual location."
        )
    elif arm == "negated_exclusion":
        target = "Answer only where the comparison character would look."
        exclusion = (
            "Do not answer using the queried character's belief, and do not answer "
            "using the object's actual location."
        )
    else:
        raise ValueError(arm)
    clauses = (exclusion, target) if exclusion_first else (target, exclusion)
    return " ".join(clauses)


def render_story(row: dict[str, Any], voice: int, embedded: int, predicate: str) -> str:
    facts = passive_facts(row) if voice else active_facts(row)
    if not embedded:
        return " ".join(facts)
    if predicate == "reportative":
        return " ".join(
            f"It was reported that {fact[0].lower() + fact[1:]}" for fact in facts
        )
    if predicate == "factive":
        return " ".join(
            f"It is established that {fact[0].lower() + fact[1:]}" for fact in facts
        )
    raise ValueError(predicate)


def construction_cells() -> list[tuple[int, int, int, str]]:
    cells: list[tuple[int, int, int, str]] = []
    for voice in (0, 1):
        for order in (0, 1):
            cells.append((voice, 0, order, "shared"))
            for predicate in PREDICATES:
                cells.append((voice, 1, order, predicate))
    return cells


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
        for voice, embedded, order, predicate in construction_cells():
            story = render_story(row, voice, embedded, predicate)
            target_block = (
                story
                + f"\nQuestion: Where will {row['agent_queried']} look for the "
                + f"{row['object_name']}?\nAnswer:"
            )
            cell = f"v{voice}e{embedded}o{order}p{predicate}"
            parent_id = f"{row['stimulus_id']}__stage53__{cell}"
            for arm in ARMS:
                desc = description(arm, order)
                prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                    prefix=desc,
                    target_block=target_block,
                    target_tokens=int(row["context_target_tokens"]),
                    padding_type="neutral",
                    rng=random.Random(f"stage53:{parent_id}:{arm}"),
                    tokenizer=tokenizer,
                )
                manifest.append(
                    {
                        **row,
                        "stimulus_id": f"{parent_id}__{arm}",
                        "parent_stimulus_id": parent_id,
                        "prompt": prompt,
                        "description_text": desc,
                        "target_block": target_block,
                        "context_actual_tokens": actual_tokens,
                        "context_length_hit": hit,
                        "padding_text": padding_text,
                        "padding_tokens_added": padding_tokens,
                        "description_token_count": token_len(desc, tokenizer),
                        "target_block_token_count": token_len(target_block, tokenizer),
                        "prompt_without_padding_tokens": token_len(
                            desc + "\n\n" + target_block, tokenizer
                        ),
                        "token_positions_json": "",
                        "linguistic_axis": "ternary_operator_discrimination",
                        "linguistic_arm": arm,
                        "stage53_voice": voice,
                        "stage53_embedding": embedded,
                        "stage53_order": order,
                        "stage53_predicate": predicate,
                        "stage53_cell": cell,
                        "evidence_tier": "stage53_preregistered_ternary_operator_test",
                    }
                )

    expected = len(source) * len(construction_cells()) * len(ARMS)
    exact = sum(bool(row["context_length_hit"]) for row in manifest)
    item_ids = {row["crossed_item_id"] for row in manifest}
    invariant_blocks = sum(
        len(
            {
                row["candidate_answers_json"]
                for row in manifest
                if row["crossed_item_id"] == item
            }
        )
        == 1
        for item in item_ids
    )
    valid = len(manifest) == expected and exact == expected and invariant_blocks == len(item_ids)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": (
            "stage53_ternary_operator_manifest_ready"
            if valid
            else "stage53_ternary_operator_manifest_failed"
        ),
        "n_source_rows": len(source),
        "n_crossed_items": len(item_ids),
        "n_manifest_rows": len(manifest),
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": invariant_blocks,
        "factors": ["passive_voice", "local_source_embedding", "exclusion_first_order"],
        "predicate_families": list(PREDICATES),
        "held_out_target": "voice+embedding+order triple cell",
        "forbidden_now": "Manifest readiness does not identify a composition operator.",
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
