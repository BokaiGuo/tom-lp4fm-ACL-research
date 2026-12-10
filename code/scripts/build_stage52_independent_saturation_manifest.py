#!/usr/bin/env python3
"""Build the independent six-cell saturation confirmation manifest."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_stage50_evidential_scope_factorial import (
    DESCRIPTIONS,
    active_facts,
    passive_facts,
)
from tom_experiment.stimuli import inflate_prompt_to_length, token_len


FORMS = (
    "active_unembedded",
    "passive_unembedded",
    "local_reportative",
    "local_factive",
    "passive_local_reportative",
    "passive_local_factive",
)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def render(row: dict[str, Any], form: str) -> str:
    facts = passive_facts(row) if form.startswith("passive_") else active_facts(row)
    if form in {"active_unembedded", "passive_unembedded"}:
        story = " ".join(facts)
    elif form.endswith("local_reportative"):
        story = " ".join(f"It was reported that {fact[0].lower() + fact[1:]}" for fact in facts)
    elif form.endswith("local_factive"):
        story = " ".join(f"It is established that {fact[0].lower() + fact[1:]}" for fact in facts)
    else:
        raise ValueError(form)
    return story + f"\nQuestion: Where will {row['agent_queried']} look for the {row['object_name']}?\nAnswer:"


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
        for form in FORMS:
            target_block = render(row, form)
            parent_id = f"{row['stimulus_id']}__stage52__{form}"
            for arm, description in DESCRIPTIONS.items():
                prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                    prefix=description,
                    target_block=target_block,
                    target_tokens=int(row["context_target_tokens"]),
                    padding_type="neutral",
                    rng=random.Random(f"stage52:{parent_id}:{arm}"),
                    tokenizer=tokenizer,
                )
                manifest.append({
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
                    "stage52_story_form": form,
                    "evidence_tier": "stage52_independent_saturation_confirmation",
                })

    expected = len(source) * len(FORMS) * len(DESCRIPTIONS)
    exact = sum(bool(row["context_length_hit"]) for row in manifest)
    candidate_blocks = sum(
        len({row["candidate_answers_json"] for row in manifest if row["crossed_item_id"] == item}) == 1
        for item in {row["crossed_item_id"] for row in manifest}
    )
    valid = len(manifest) == expected and exact == expected and candidate_blocks == 20
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage52_independent_saturation_manifest_ready" if valid else "stage52_independent_saturation_manifest_failed",
        "n_source_rows": len(source),
        "n_manifest_rows": len(manifest),
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": candidate_blocks,
        "forms": list(FORMS),
        "primary_hypothesis": "compound accessibility constraints are subadditive relative to the frozen additive prediction",
        "forbidden_now": "Manifest readiness does not validate saturation.",
    }
    decision_path = Path(args.decision); decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
