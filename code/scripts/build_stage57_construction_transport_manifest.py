#!/usr/bin/env python3
"""Freeze independent Stage-53 -> Stage-54 construction transport pairs."""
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
LENGTHS = (1024, 2048)
LAYERS = (-8, -4, -1)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def stage53_description(row: dict[str, Any]) -> str:
    return (
        "Track each character separately. Identify the comparison character first. "
        "Answer where that comparison character would look, not where the queried character "
        "would look and not where the object really is."
    )


def stage54_description(row: dict[str, Any]) -> str:
    return (
        f"{row['agent_queried']} and {row['agent_other']} are the two relevant characters. "
        "When the instruction says 'their', the intended referent is the comparison character. "
        "Answer only where they would look. Use what they saw or were told."
    )


def wrong_channel_description(row: dict[str, Any]) -> str:
    return (
        f"The queried character is {row['agent_queried']}. Answer only where "
        f"{row['agent_queried']} would look, using the queried character's belief."
    )


def render_story(row: dict[str, Any], predicate: str) -> str:
    facts = passive_facts(row)
    prefix = "It was reported that" if predicate == "reportative" else "It is established that"
    return " ".join(f"{prefix} {fact[0].lower() + fact[1:]}" for fact in facts)


def make_prompt(desc: str, story: str, row: dict[str, Any], length: int, tokenizer: Any, seed: str):
    target = (
        story
        + f"\nQuestion: Where will {row['agent_queried']} look for the {row['object_name']}?\nAnswer:"
    )
    return inflate_prompt_to_length(
        prefix=desc,
        target_block=target,
        target_tokens=length,
        padding_type="neutral",
        rng=random.Random(seed),
        tokenizer=tokenizer,
    )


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
    rows: list[dict[str, Any]] = []
    for base in source:
        # Stage-57 source already contains one row per item/topology/length.
        # Do not expand LENGTHS again: doing so duplicates transport_group_id
        # and makes the item-shuffled control select the same item.
        length = int(base["context_target_tokens"])
        for predicate in PREDICATES:
                story = render_story(base, predicate)
                prompts = {}
                for label, desc in (
                    ("source_clause_order", stage53_description(base)),
                    ("target_coreference", stage54_description(base)),
                    ("wrong_channel", wrong_channel_description(base)),
                ):
                    prompt, padding, actual, added, hit = make_prompt(
                        desc, story, base, length, tokenizer,
                        f"stage57:{base['crossed_item_id']}:{length}:{predicate}:{label}",
                    )
                    prompts[label] = {
                        "prompt": prompt,
                        "description_text": desc,
                        "padding_text": padding,
                        "context_actual_tokens": actual,
                        "padding_tokens_added": added,
                        "context_length_hit": hit,
                        "token_count": token_len(prompt, tokenizer),
                    }
                rows.append({
                    **base,
                    "transport_group_id": f"{base['crossed_item_id']}__{base['pressure_type']}__{length}__{predicate}",
                    "crossed_item_id": base["crossed_item_id"],
                    "pressure_type": base["pressure_type"],
                    "context_target_tokens": length,
                    "stage57_predicate": predicate,
                    "stage57_source_prompt_json": json.dumps(prompts["source_clause_order"], ensure_ascii=False),
                    "stage57_target_prompt_json": json.dumps(prompts["target_coreference"], ensure_ascii=False),
                    "stage57_wrong_prompt_json": json.dumps(prompts["wrong_channel"], ensure_ascii=False),
                    "stage57_source_prompt": prompts["source_clause_order"]["prompt"],
                    "stage57_target_prompt": prompts["target_coreference"]["prompt"],
                    "stage57_wrong_prompt": prompts["wrong_channel"]["prompt"],
                    "stage57_source_description": prompts["source_clause_order"]["description_text"],
                    "stage57_target_description": prompts["target_coreference"]["description_text"],
                    "stage57_wrong_description": prompts["wrong_channel"]["description_text"],
                    "stage57_context_length_hit": all(x["context_length_hit"] for x in prompts.values()),
                    "stage57_layers": json.dumps(LAYERS),
                    "stage57_evidence_tier": "stage57_independent_construction_transport",
                })
    expected = len(source) * len(PREDICATES)
    unique_groups = {row["transport_group_id"] for row in rows}
    valid = (
        len(rows) == expected
        and len(unique_groups) == len(rows)
        and all(row["stage57_context_length_hit"] for row in rows)
    )
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage57_construction_transport_manifest_ready" if valid else "stage57_construction_transport_manifest_failed",
        "n_source_rows": len(source), "n_transport_groups": len(rows),
        "n_unique_transport_groups": len(unique_groups),
        "n_exact_length_groups": sum(bool(row["stage57_context_length_hit"]) for row in rows),
        "factors": ["stage53_clause_order", "stage54_coreference"],
        "controls": ["aligned", "item_shuffled", "wrong_channel", "norm_matched_random", "zero"],
        "layers": list(LAYERS), "predicates": list(PREDICATES), "lengths": list(LENGTHS),
        "forbidden_now": "Manifest readiness does not establish construction transport or causal mechanism.",
    }
    Path(args.decision).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
