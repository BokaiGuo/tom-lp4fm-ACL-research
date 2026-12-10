#!/usr/bin/env python3
"""Build exact token-by-role balanced label rotations from Stage 58 prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tom_experiment.stimuli import token_len


TOKENS = ("bin", "case", "closet", "crate", "locker", "pouch", "tray", "vase")
PAIRS = {
    "description_order": {"role_first", "state_first"},
    "coreference_pronoun_ambiguity": {"name_explicit", "pronoun_ambiguous"},
    "negation_evidential_wording": {"affirmative_direct", "negated_exclusion"},
}
ROLES = ("queried_belief", "reality", "other_agent", "object_distractor")
ANSWER_FIELDS = (
    "belief_answer",
    "reality_answer",
    "foil_answer",
    "other_agent_answer",
    "distractor_answer",
    "instruction_target_answer",
    "source",
    "target",
    "distractor_source",
    "distractor_target",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_words(text: str, mapping: dict[str, str]) -> str:
    pattern = re.compile(
        r"\b(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")\b"
    )
    return pattern.sub(lambda match: mapping[match.group(0)], text)


def rotation_mapping(rotation: int) -> dict[str, str]:
    if rotation not in range(len(TOKENS)):
        raise ValueError(f"rotation must be in [0, {len(TOKENS) - 1}]")
    return {
        token: TOKENS[(index + rotation) % len(TOKENS)]
        for index, token in enumerate(TOKENS)
    }


def relabel_row(row: dict[str, Any], rotation: int, tokenizer: Any) -> dict[str, Any]:
    mapping = rotation_mapping(rotation)
    typed = json.loads(row["candidate_answers_json"])
    if set(typed) != set(ROLES) or len(set(typed.values())) != len(ROLES):
        raise ValueError(f"{row['stimulus_id']}: invalid typed candidate mapping")
    if not set(typed.values()).issubset(TOKENS):
        raise ValueError(f"{row['stimulus_id']}: candidate outside frozen token set")

    new = dict(row)
    new_typed = {role: mapping[value] for role, value in typed.items()}
    for field in ANSWER_FIELDS:
        value = new.get(field)
        if value in mapping:
            new[field] = mapping[value]
    new["candidate_answers_json"] = json.dumps(new_typed, sort_keys=True)
    new["target_block"] = replace_words(row["target_block"], mapping)
    if not row["prompt"].endswith(row["target_block"]):
        raise ValueError(f"{row['stimulus_id']}: prompt does not end with target block")
    prefix = row["prompt"][: -len(row["target_block"])]
    new["prompt"] = prefix + new["target_block"]
    new["story_event_manifest_json"] = replace_words(
        row["story_event_manifest_json"], mapping
    )

    source_stimulus_id = row["stimulus_id"]
    source_parent_id = row["parent_stimulus_id"]
    suffix = f"lexrot{rotation:02d}"
    new.update(
        {
            "stimulus_id": f"{source_stimulus_id}__{suffix}",
            "parent_stimulus_id": f"{source_parent_id}__{suffix}",
            "source_stimulus_id": source_stimulus_id,
            "source_parent_stimulus_id": source_parent_id,
            "lexical_rotation_id": rotation,
            "lexical_mapping_json": json.dumps(mapping, sort_keys=True),
            "prompt_without_padding_tokens": token_len(
                row["description_text"] + "\n\n" + new["target_block"], tokenizer
            ),
            "evidence_tier": "stage66_balanced_answer_label_rotation",
        }
    )
    counts = {
        role: len(tokenizer.encode(" " + answer, add_special_tokens=False))
        for role, answer in new_typed.items()
    }
    if set(counts.values()) != {1}:
        raise ValueError(f"{new['stimulus_id']}: non-single-token candidate: {counts}")
    for field in (
        "belief_answer_token_count",
        "reality_answer_token_count",
        "foil_answer_token_count",
        "other_agent_answer_token_count",
        "distractor_answer_token_count",
        "instruction_target_answer_token_count",
    ):
        new[field] = 1
    new["single_token_answers"] = True
    actual_tokens = token_len(new["prompt"], tokenizer)
    expected_tokens = int(row["context_target_tokens"])
    if actual_tokens != expected_tokens:
        raise ValueError(
            f"{new['stimulus_id']}: prompt length {actual_tokens} != {expected_tokens}"
        )
    new["context_actual_tokens"] = actual_tokens
    new["context_length_hit"] = True
    # Character offsets change when labels have different string lengths. The
    # scorer and Stage 66 audit do not consume token-position metadata, so clear
    # it explicitly instead of retaining stale offsets or performing many
    # unnecessary prefix tokenizations.
    new["token_positions_json"] = ""
    new["token_positions_status"] = "not_used_in_balanced_label_audit"
    return new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    input_path = Path(args.input)
    output_path = Path(args.output)
    decision_path = Path(args.decision)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    with input_path.open(encoding="utf-8") as handle:
        source_all = [json.loads(line) for line in handle if line.strip()]
    source = [
        row
        for row in source_all
        if row["linguistic_axis"] in PAIRS
        and row["linguistic_arm"] in PAIRS[row["linguistic_axis"]]
    ]
    print(
        "Experiment purpose: test whether typed wrong-source capture persists "
        "when each role receives every answer token exactly once per source prompt."
    )
    manifest = [
        relabel_row(row, rotation, tokenizer)
        for row in source
        for rotation in range(len(TOKENS))
    ]

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest:
        by_source[row["source_stimulus_id"]].append(row)
    source_prompt_balance = all(
        len(group) == len(TOKENS)
        and all(
            Counter(
                json.loads(row["candidate_answers_json"])[role] for row in group
            )
            == Counter({token: 1 for token in TOKENS})
            for role in ROLES
        )
        for group in by_source.values()
    )
    global_balance = {
        role: Counter(
            json.loads(row["candidate_answers_json"])[role] for row in manifest
        )
        for role in ROLES
    }
    global_role_token_balance = all(
        len(set(counts.values())) == 1 and set(counts) == set(TOKENS)
        for counts in global_balance.values()
    )
    worlds = {row["crossed_item_id"] for row in manifest}
    expected_source_rows = len(worlds) * 3 * 2 * 6
    expected_rows = expected_source_rows * len(TOKENS)
    complete = (
        len(worlds) == 40
        and len(source) == expected_source_rows
        and len(manifest) == expected_rows
        and len(by_source) == expected_source_rows
        and source_prompt_balance
        and global_role_token_balance
        and all(bool(row["context_length_hit"]) for row in manifest)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": (
            "stage66_balanced_answer_label_manifest_ready"
            if complete
            else "stage66_balanced_answer_label_manifest_invalid"
        ),
        "complete": complete,
        "n_worlds": len(worlds),
        "n_source_rows": len(source),
        "n_manifest_rows": len(manifest),
        "n_rotations": len(TOKENS),
        "answer_tokens": list(TOKENS),
        "source_prompt_role_token_balance_exact": source_prompt_balance,
        "global_role_token_balance_exact": global_role_token_balance,
        "n_exact_length_rows": sum(bool(row["context_length_hit"]) for row in manifest),
        "input_sha256": sha256(input_path),
        "output_sha256": sha256(output_path),
        "allowed_now": "Score the frozen balanced-label manifest.",
        "forbidden_now": "Manifest balance does not establish robustness before scoring.",
    }
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
