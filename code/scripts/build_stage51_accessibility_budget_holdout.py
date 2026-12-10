#!/usr/bin/env python3
"""Build held-out passive-by-embedding cells for accessibility-budget prediction."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_stage50_evidential_scope_factorial import DESCRIPTIONS, passive_facts
from tom_experiment.stimuli import inflate_prompt_to_length, token_len


FORMS = (
    "passive_global_reportative",
    "passive_local_reportative",
    "passive_global_factive",
    "passive_local_factive",
)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def render(row: dict[str, Any], form: str) -> str:
    facts = passive_facts(row)
    if form == "passive_global_reportative":
        story = "The report states the following: " + " ".join(facts)
    elif form == "passive_local_reportative":
        story = " ".join(f"It was reported that {fact[0].lower() + fact[1:]}" for fact in facts)
    elif form == "passive_global_factive":
        story = "The record establishes the following facts: " + " ".join(facts)
    elif form == "passive_local_factive":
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
            active_form = form.removeprefix("passive_")
            parent_id = f"{row['stimulus_id']}__stage51__{form}"
            for arm, description in DESCRIPTIONS.items():
                prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                    prefix=description,
                    target_block=target_block,
                    target_tokens=int(row["context_target_tokens"]),
                    padding_type="neutral",
                    rng=random.Random(f"stage51:{parent_id}:{arm}"),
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
                    "stage51_story_form": form,
                    "stage51_active_analogue": active_form,
                    "stage51_prediction_status": "held_out_before_scoring",
                    "evidence_tier": "stage51_accessibility_budget_holdout",
                })

    expected = len(source) * len(FORMS) * len(DESCRIPTIONS)
    exact = sum(bool(row["context_length_hit"]) for row in manifest)
    parent_pairs = len({row["parent_stimulus_id"] for row in manifest})
    candidate_blocks = sum(
        len({row["candidate_answers_json"] for row in manifest if row["crossed_item_id"] == item}) == 1
        for item in {row["crossed_item_id"] for row in manifest}
    )
    valid = len(manifest) == expected and exact == expected and parent_pairs * 2 == expected and candidate_blocks == 30

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage51_accessibility_budget_holdout_ready" if valid else "stage51_accessibility_budget_holdout_failed",
        "n_manifest_rows": len(manifest),
        "n_parent_pairs": parent_pairs,
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": candidate_blocks,
        "held_out_forms": list(FORMS),
        "frozen_prediction": "Gamma(passive, construction) = Gamma(active, construction) + leave-one-item-out mean voice cost from Stage50",
        "forbidden_now": "A held-out manifest does not validate additive accessibility costs.",
    }
    decision_path = Path(args.decision)
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
