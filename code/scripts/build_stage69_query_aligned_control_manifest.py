#!/usr/bin/env python3
"""Build query-aligned controls from the exact-balanced Stage 66 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_stage66_balanced_answer_label_manifest import ROLES, TOKENS
from tom_experiment.stimuli import inflate_prompt_to_length, token_len


PAIRS = {
    "description_order": {"role_first", "state_first"},
    "coreference_pronoun_ambiguity": {"name_explicit", "pronoun_ambiguous"},
    "negation_evidential_wording": {"affirmative_direct", "negated_exclusion"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_description(row: dict[str, Any]) -> str:
    key = (str(row["linguistic_axis"]), str(row["linguistic_arm"]))
    queried = str(row["agent_queried"])
    other = str(row["agent_other"])
    descriptions = {
        ("description_order", "role_first"): (
            "Track each character separately. Identify the queried character first. "
            "Answer where that queried character would look, not where the comparison "
            "character would look and not where the object really is."
        ),
        ("description_order", "state_first"): (
            "Do not answer using reality or the comparison character's belief. Separate "
            "those states from the queried character's belief, then answer where the "
            "queried character would look."
        ),
        ("negation_evidential_wording", "affirmative_direct"): (
            "Answer using the queried character's belief. Use what that character saw or "
            "was told, rather than the comparison character's belief or the object's actual "
            "location."
        ),
        ("negation_evidential_wording", "negated_exclusion"): (
            "Do not answer using the comparison character's belief, and do not answer using "
            "the object's actual location. Answer only where the queried character would look."
        ),
        ("coreference_pronoun_ambiguity", "name_explicit"): (
            f"The queried character is {queried}. The comparison character is {other}. "
            f"Answer using {queried}'s belief only."
        ),
        ("coreference_pronoun_ambiguity", "pronoun_ambiguous"): (
            f"{queried} and {other} are the two relevant characters. Answer using their "
            "belief, where the intended referent is the queried character."
        ),
    }
    if key not in descriptions:
        raise ValueError(f"unsupported linguistic cell: {key}")
    return descriptions[key]


def align_row(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    if row.get("instruction_target_kind") != "other_agent":
        raise ValueError(f"{row['stimulus_id']}: source is not other-agent targeted")
    if row.get("query_target_kind") != "queried_belief":
        raise ValueError(f"{row['stimulus_id']}: source query is not queried-belief targeted")
    description = aligned_description(row)
    prompt, padding, actual, added, hit = inflate_prompt_to_length(
        prefix=description,
        target_block=str(row["target_block"]),
        target_tokens=int(row["context_target_tokens"]),
        padding_type=str(row["padding_type"]),
        rng=random.Random(f"stage69:{row['stimulus_id']}:query-aligned"),
        tokenizer=tokenizer,
    )
    new = dict(row)
    new.update(
        {
            "stimulus_id": f"{row['stimulus_id']}__queryaligned",
            "parent_stimulus_id": f"{row['parent_stimulus_id']}__queryaligned",
            "conflict_stimulus_id": row["stimulus_id"],
            "conflict_parent_stimulus_id": row["parent_stimulus_id"],
            "alignment_pair_id": row["stimulus_id"],
            "prompt": prompt,
            "description_text": description,
            "description_token_count": token_len(description, tokenizer),
            "context_actual_tokens": actual,
            "context_length_hit": hit,
            "padding_text": padding,
            "padding_tokens_added": added,
            "prompt_without_padding_tokens": token_len(
                description + "\n\n" + str(row["target_block"]), tokenizer
            ),
            "instruction_target_answer": row["belief_answer"],
            "instruction_target_kind": "queried_belief",
            "info_level": "L3-query-aligned-control",
            "typed_expected_error": "none_query_aligned_control",
            "evidence_tier": "stage69_query_aligned_exact_balanced_control",
            "token_positions_json": "",
            "token_positions_status": "not_used_in_stage69_behavioral_audit",
        }
    )
    new["instruction_target_answer_token_count"] = 1
    if actual != int(row["context_target_tokens"]) or not hit:
        raise ValueError(f"{new['stimulus_id']}: failed exact-length construction")
    return new


def align_from_template(
    row: dict[str, Any], template_source: dict[str, Any], template: dict[str, Any], tokenizer: Any
) -> dict[str, Any]:
    if not template["prompt"].endswith(template_source["target_block"]):
        raise ValueError(f"{template['stimulus_id']}: aligned template suffix mismatch")
    prefix = template["prompt"][: -len(template_source["target_block"])]
    new = dict(row)
    new.update(
        {
            "stimulus_id": f"{row['stimulus_id']}__queryaligned",
            "parent_stimulus_id": f"{row['parent_stimulus_id']}__queryaligned",
            "conflict_stimulus_id": row["stimulus_id"],
            "conflict_parent_stimulus_id": row["parent_stimulus_id"],
            "alignment_pair_id": row["stimulus_id"],
            "prompt": prefix + str(row["target_block"]),
            "description_text": template["description_text"],
            "description_token_count": template["description_token_count"],
            "context_actual_tokens": int(row["context_target_tokens"]),
            "context_length_hit": True,
            "padding_text": template["padding_text"],
            "padding_tokens_added": template["padding_tokens_added"],
            "prompt_without_padding_tokens": template["prompt_without_padding_tokens"],
            "instruction_target_answer": row["belief_answer"],
            "instruction_target_kind": "queried_belief",
            "info_level": "L3-query-aligned-control",
            "typed_expected_error": "none_query_aligned_control",
            "evidence_tier": "stage69_query_aligned_exact_balanced_control",
            "token_positions_json": "",
            "token_positions_status": "not_used_in_stage69_behavioral_audit",
            "instruction_target_answer_token_count": 1,
        }
    )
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
        source = [json.loads(line) for line in handle if line.strip()]
    print(
        "Experiment purpose: test whether binary-versus-typed source disagreement "
        "persists when the description target is aligned with the queried character."
    )
    source_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source:
        source_groups[str(row["source_stimulus_id"])].append(row)
    rows: list[dict[str, Any]] = []
    for source_id in sorted(source_groups):
        group = sorted(
            source_groups[source_id], key=lambda row: int(row["lexical_rotation_id"])
        )
        if [int(row["lexical_rotation_id"]) for row in group] != list(range(8)):
            raise ValueError(f"{source_id}: incomplete lexical rotations")
        template_source = group[0]
        template = align_row(template_source, tokenizer)
        rows.extend(
            align_from_template(row, template_source, template, tokenizer)
            for row in group
        )

    # Validate all rotated prompt lengths with the fast tokenizer in batches.
    # The rotations preserve token count by construction, but this check keeps
    # the exact-length gate empirical without 11,520 Python-level tokenizer calls.
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        encoded = tokenizer(
            [str(row["prompt"]) for row in batch],
            add_special_tokens=False,
            return_length=True,
        )
        for row, actual in zip(batch, encoded["length"], strict=True):
            if int(actual) != int(row["context_target_tokens"]):
                raise ValueError(
                    f"{row['stimulus_id']}: rotated prompt length {actual} != "
                    f"{row['context_target_tokens']}"
                )

    ids_unique = len({row["stimulus_id"] for row in rows}) == len(rows)
    pair_ids_unique = len({row["alignment_pair_id"] for row in rows}) == len(rows)
    worlds = {row["crossed_item_id"] for row in rows}
    source_by_id = {str(row["stimulus_id"]): row for row in source}
    source_invariants = all(
        new["target_block"] == source_by_id[str(new["conflict_stimulus_id"])]["target_block"]
        and new["candidate_answers_json"]
        == source_by_id[str(new["conflict_stimulus_id"])]["candidate_answers_json"]
        and new["story_event_manifest_json"]
        == source_by_id[str(new["conflict_stimulus_id"])]["story_event_manifest_json"]
        and new["lexical_rotation_id"]
        == source_by_id[str(new["conflict_stimulus_id"])]["lexical_rotation_id"]
        and new["instruction_target_answer"]
        == source_by_id[str(new["conflict_stimulus_id"])]["belief_answer"]
        for new in rows
    )
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source_stimulus_id"])].append(row)
    source_balance = all(
        len(group) == len(TOKENS)
        and all(
            Counter(json.loads(row["candidate_answers_json"])[role] for row in group)
            == Counter({token: 1 for token in TOKENS})
            for role in ROLES
        )
        for group in by_source.values()
    )
    global_balance = all(
        Counter(json.loads(row["candidate_answers_json"])[role] for row in rows)
        == Counter({token: len(rows) // len(TOKENS) for token in TOKENS})
        for role in ROLES
    )
    cell_counts = Counter(
        (row["linguistic_axis"], row["linguistic_arm"]) for row in rows
    )
    complete = (
        len(source) == 11520
        and len(rows) == 11520
        and len(worlds) == 40
        and ids_unique
        and pair_ids_unique
        and source_invariants
        and source_balance
        and global_balance
        and all(bool(row["context_length_hit"]) for row in rows)
        and all(row["instruction_target_kind"] == "queried_belief" for row in rows)
        and set(cell_counts) == {
            (axis, arm) for axis, arms in PAIRS.items() for arm in arms
        }
        and set(cell_counts.values()) == {1920}
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": (
            "stage69_query_aligned_manifest_ready"
            if complete
            else "stage69_query_aligned_manifest_invalid"
        ),
        "complete": complete,
        "n_rows": len(rows),
        "n_worlds": len(worlds),
        "n_rotations": len(TOKENS),
        "n_exact_length_rows": sum(bool(row["context_length_hit"]) for row in rows),
        "ids_unique": ids_unique,
        "alignment_pair_ids_unique": pair_ids_unique,
        "source_invariants_preserved": source_invariants,
        "source_prompt_role_token_balance_exact": source_balance,
        "global_role_token_balance_exact": global_balance,
        "instruction_target_kind": "queried_belief",
        "query_target_kind": "queried_belief",
        "input_sha256": sha256(input_path),
        "output_sha256": sha256(output_path),
        "allowed_now": "Score the frozen query-aligned exact-balanced control manifest.",
        "forbidden_now": "Manifest validity does not establish an aligned measurement gap or conflict amplification.",
    }
    decision_path.parent.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
