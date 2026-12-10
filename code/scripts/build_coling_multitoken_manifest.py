#!/usr/bin/env python3
"""Build an exact-length two-token-candidate manifest from independent worlds."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import inflate_prompt_to_length, token_len, token_positions_for


PHRASES = {
    "bin": "bronze bin", "case": "amber case", "closet": "silver closet",
    "crate": "cedar crate", "locker": "green locker", "pouch": "linen pouch",
    "tray": "copper tray", "vase": "marble vase",
}
PHRASE_PROFILES = {
    "default": PHRASES,
    # Mistral's tokenizer splits several default phrases into three or four
    # tokens.  These eight location phrases are all exactly two tokens under
    # Mistral-7B-Instruct-v0.3 and are fixed before any model scoring.
    "mistral_v03": {
        "bin": "red box",
        "case": "blue box",
        "closet": "green box",
        "crate": "black box",
        "locker": "metal box",
        "pouch": "wood box",
        "tray": "glass box",
        "vase": "stone box",
    },
    # A second frozen Mistral profile for a lexical-interface ablation.  All
    # 16 wordpieces are distinct within the profile and none is used by the
    # original shared-head ``mistral_v03`` profile.
    "mistral_v03_lexical_b": {
        "bin": "iron bin",
        "case": "hard case",
        "closet": "oak closet",
        "crate": "pine crate",
        "locker": "old chest",
        "pouch": "paper bag",
        "tray": "food tray",
        "vase": "clear bowl",
    },
    # Under joint prompt+continuation tokenization these phrases are uniformly
    # two continuation tokens for Phi-3.5.  Isolated suffix encoding would add
    # a spurious standalone whitespace token and must not be used.
    "phi35_mini": {
        "bin": "red box",
        "case": "blue box",
        "closet": "green box",
        "crate": "black box",
        "locker": "metal box",
        "pouch": "wood box",
        "tray": "glass box",
        "vase": "stone box",
    },
}
PAIRS = {
    "description_order": {"role_first", "state_first"},
    "coreference_pronoun_ambiguity": {"name_explicit", "pronoun_ambiguous"},
    "negation_evidential_wording": {"affirmative_direct", "negated_exclusion"},
}
ANSWER_FIELDS = (
    "belief_answer", "reality_answer", "foil_answer", "other_agent_answer",
    "distractor_answer", "instruction_target_answer", "source", "target",
    "distractor_source", "distractor_target",
)


def replace_words(text: str, mapping: dict[str, str]) -> str:
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")\b")
    return pattern.sub(lambda match: mapping[match.group(0)], text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--candidate-tokens", type=int, default=2)
    parser.add_argument(
        "--phrase-profile", choices=sorted(PHRASE_PROFILES), default="default"
    )
    args = parser.parse_args()
    phrases = PHRASE_PROFILES[args.phrase_profile]
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, use_fast=True, local_files_only=True
    )
    with open(args.input, encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    selected = set(sorted({row["crossed_item_id"] for row in source})[:args.worlds])
    source = [row for row in source if row["crossed_item_id"] in selected
              and row["linguistic_axis"] in PAIRS
              and row["linguistic_arm"] in PAIRS[row["linguistic_axis"]]]

    output = []
    failures = []
    for row in source:
        typed = json.loads(row["candidate_answers_json"])
        mapping = {value: phrases[value] for value in typed.values()}
        new_typed = {key: mapping[value] for key, value in typed.items()}
        new = dict(row)
        for field in ANSWER_FIELDS:
            value = new.get(field)
            if value in mapping:
                new[field] = mapping[value]
        new["candidate_answers_json"] = json.dumps(new_typed, sort_keys=True)
        new["target_block"] = replace_words(row["target_block"], mapping)
        new["story_event_manifest_json"] = replace_words(row["story_event_manifest_json"], mapping)
        prompt, padding, actual, added, hit = inflate_prompt_to_length(
            prefix=row["description_text"], target_block=new["target_block"],
            target_tokens=int(row["context_target_tokens"]), padding_type="neutral",
            rng=random.Random("multitoken:" + row["stimulus_id"]), tokenizer=tokenizer)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        counts = {}
        boundary_valid = True
        for key, value in new_typed.items():
            joint_ids = tokenizer.encode(
                prompt + " " + value, add_special_tokens=False
            )
            if joint_ids[: len(prompt_ids)] != prompt_ids:
                boundary_valid = False
                break
            counts[key] = len(joint_ids) - len(prompt_ids)
        if (
            len(set(new_typed.values())) != 4
            or not boundary_valid
            or set(counts.values()) != {args.candidate_tokens}
        ):
            failures.append(row["stimulus_id"])
            continue
        new.update({
            "stimulus_id": row["stimulus_id"] + "__multitoken",
            "prompt": prompt, "padding_text": padding,
            "context_actual_tokens": actual, "context_length_hit": hit,
            "padding_tokens_added": added,
            "prompt_without_padding_tokens": token_len(row["description_text"] + "\n\n" + new["target_block"], tokenizer),
            "candidate_sequence_token_counts_json": json.dumps(counts, sort_keys=True),
            "candidate_tokenization_contract": "joint_prompt_space_candidate_suffix_v2",
            "multitoken_mapping_json": json.dumps(mapping, sort_keys=True),
            "belief_answer_token_count": args.candidate_tokens,
            "reality_answer_token_count": args.candidate_tokens,
            "foil_answer_token_count": args.candidate_tokens,
            "other_agent_answer_token_count": args.candidate_tokens,
            "distractor_answer_token_count": args.candidate_tokens,
            "instruction_target_answer_token_count": args.candidate_tokens,
            "single_token_answers": False,
            "evidence_tier": "coling_multitoken_robustness",
        })
        new["token_positions_json"] = token_positions_for(
            prompt, type("ItemView", (), new)(), tokenizer)
        output.append(new)

    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "multitoken_manifest_ready" if not failures and len(output) == args.worlds * 3 * 2 * 3 * 2 else "multitoken_manifest_not_ready",
        "n_worlds": len(selected), "n_rows": len(output), "expected_rows": args.worlds * 36,
        "n_exact_length_rows": sum(bool(row["context_length_hit"]) for row in output),
        "candidate_token_counts": sorted({count for row in output for count in json.loads(row["candidate_sequence_token_counts_json"]).values()}),
        "candidate_tokens": args.candidate_tokens,
        "n_failures": len(failures),
        "phrase_profile": args.phrase_profile,
        "allowed_now": "Run frozen full-sequence scoring." if not failures and output and all(row["context_length_hit"] for row in output) else "Resolve manifest failures before scoring.",
        "forbidden_now": "Manifest readiness is not multi-token robustness evidence.",
    }
    Path(args.decision).parent.mkdir(parents=True, exist_ok=True)
    Path(args.decision).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
