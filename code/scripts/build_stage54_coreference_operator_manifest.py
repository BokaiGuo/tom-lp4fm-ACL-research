#!/usr/bin/env python3
"""Build an independent ternary lattice with coreference as the third factor."""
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


def description(row: dict[str, Any], arm: str, ambiguous: int) -> str:
    queried = row["agent_queried"]
    other = row["agent_other"]
    if ambiguous:
        referent = (
            f"{queried} and {other} are the two relevant characters. "
            "When the instruction says 'their', the intended referent is the comparison character. "
        )
        target = "Answer only where they would look."
        evidence = "Use what they saw or were told."
    else:
        referent = f"The comparison character is {other}. The queried character is {queried}. "
        target = f"Answer only where {other} would look."
        evidence = f"Use what {other} saw or was told."

    if arm == "affirmative_direct":
        return referent + target + " " + evidence
    if arm == "negated_exclusion":
        return (
            referent
            + f"Do not answer using {queried}'s belief, and do not answer using the object's actual location. "
            + target
        )
    raise ValueError(arm)


def render_story(row: dict[str, Any], voice: int, embedded: int, predicate: str) -> str:
    facts = passive_facts(row) if voice else active_facts(row)
    if not embedded:
        return " ".join(facts)
    prefix = "It was reported that" if predicate == "reportative" else "It is established that"
    return " ".join(f"{prefix} {fact[0].lower() + fact[1:]}" for fact in facts)


def construction_cells() -> list[tuple[int, int, int, str]]:
    cells: list[tuple[int, int, int, str]] = []
    for voice in (0, 1):
        for ambiguous in (0, 1):
            cells.append((voice, 0, ambiguous, "shared"))
            for predicate in PREDICATES:
                cells.append((voice, 1, ambiguous, predicate))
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
        for voice, embedded, ambiguous, predicate in construction_cells():
            story = render_story(row, voice, embedded, predicate)
            target_block = (
                story
                + f"\nQuestion: Where will {row['agent_queried']} look for the "
                + f"{row['object_name']}?\nAnswer:"
            )
            cell = f"v{voice}e{embedded}c{ambiguous}p{predicate}"
            parent_id = f"{row['stimulus_id']}__stage54__{cell}"
            for arm in ARMS:
                desc = description(row, arm, ambiguous)
                prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                    prefix=desc,
                    target_block=target_block,
                    target_tokens=int(row["context_target_tokens"]),
                    padding_type="neutral",
                    rng=random.Random(f"stage54:{parent_id}:{arm}"),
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
                        "prompt_without_padding_tokens": token_len(desc + "\n\n" + target_block, tokenizer),
                        "token_positions_json": "",
                        "linguistic_axis": "coreference_factor_substitution",
                        "linguistic_arm": arm,
                        "stage54_voice": voice,
                        "stage54_embedding": embedded,
                        "stage54_coreference": ambiguous,
                        "stage54_predicate": predicate,
                        "stage54_cell": cell,
                        "evidence_tier": "stage54_preregistered_factor_substitution",
                    }
                )

    expected = len(source) * len(construction_cells()) * len(ARMS)
    exact = sum(bool(row["context_length_hit"]) for row in manifest)
    item_ids = {row["crossed_item_id"] for row in manifest}
    invariant_blocks = sum(
        len({row["candidate_answers_json"] for row in manifest if row["crossed_item_id"] == item}) == 1
        for item in item_ids
    )
    valid = len(manifest) == expected and exact == expected and invariant_blocks == len(item_ids)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage54_factor_substitution_ready" if valid else "stage54_factor_substitution_failed",
        "n_source_rows": len(source),
        "n_crossed_items": len(item_ids),
        "n_manifest_rows": len(manifest),
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": invariant_blocks,
        "factors": ["passive_voice", "local_source_embedding", "coreference_ambiguity"],
        "predicate_families": list(PREDICATES),
        "confirmatory_target": "joint-topology localization of the third-order interaction",
        "forbidden_now": "Manifest readiness does not identify a composition operator.",
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
