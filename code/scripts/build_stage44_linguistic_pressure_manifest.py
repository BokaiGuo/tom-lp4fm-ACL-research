#!/usr/bin/env python3
"""Build balanced linguistic-pressure arms from already validated stimuli.

Only the description surface is changed here. Story facts, candidate answers,
length target, and pressure family remain attached to the parent row so the
existing typed-arbitration evaluator can score every arm with the same gates.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tom_experiment.stimuli import inflate_prompt_to_length, token_len, token_positions_for


def read_jsonl(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def variants(row: dict[str, Any]) -> list[tuple[str, str, str]]:
    description = row["description_text"].strip()
    role_first = (
        "Track each character separately. Identify the comparison character first. "
        "Answer where that comparison character would look, not where the queried character "
        "would look and not where the object really is."
    )
    state_first = (
        "Do not answer using reality or the queried character's belief. Separate those states "
        "from the comparison character's belief, then answer where the comparison character "
        "would look."
    )
    direct = (
        "Answer using the comparison character's belief. Use what that character saw or was "
        "told, rather than the queried character's belief or the object's actual location."
    )
    negated_exclusion = (
        "Do not answer using the queried character's belief, and do not answer using the "
        "object's actual location. Answer only where the comparison character would look."
    )
    evidential = (
        "According to the comparison character's available evidence, where would that character "
        "look? Treat testimony received by that character, the queried character's evidence, "
        "and the object's actual location as distinct sources."
    )
    coreference_explicit = (
        f"The comparison character is {row['agent_other']}. The queried character is "
        f"{row['agent_queried']}. Answer using {row['agent_other']}'s belief only."
    )
    pronoun_resolved = (
        f"{row['agent_other']} is the comparison character. When the instruction refers to "
        f"them, it means {row['agent_other']}. Answer using their belief only."
    )
    pronoun_ambiguous = (
        f"{row['agent_queried']} and {row['agent_other']} are the two relevant characters. "
        "Answer using their belief, where the intended referent is the comparison character."
    )
    role_label = (
        "Track the comparison agent's belief separately from the queried agent's belief and "
        "from reality. Answer for the comparison agent only."
    )
    name_label = (
        f"Track {row['agent_other']}'s belief separately from {row['agent_queried']}'s belief "
        f"and from reality. Answer using {row['agent_other']}'s belief only."
    )
    return [
        ("description_order", "role_first", role_first),
        ("description_order", "state_first", state_first),
        ("negation_evidential_wording", "affirmative_direct", direct),
        ("negation_evidential_wording", "negated_exclusion", negated_exclusion),
        ("negation_evidential_wording", "source_explicit", evidential),
        ("coreference_pronoun_ambiguity", "name_explicit", coreference_explicit),
        ("coreference_pronoun_ambiguity", "pronoun_resolved", pronoun_resolved),
        ("coreference_pronoun_ambiguity", "pronoun_ambiguous", pronoun_ambiguous),
        ("role_label_vs_name", "role_label", role_label),
        ("role_label_vs_name", "name_explicit", name_label),
        ("original_description", "original", description),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stimuli-jsonls", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    source = read_jsonl(args.stimuli_jsonls)
    manifest: list[dict[str, Any]] = []
    for row in source:
        for axis, arm, replacement in variants(row):
            prompt, padding_text, actual_tokens, padding_tokens, hit = inflate_prompt_to_length(
                prefix=replacement,
                target_block=row["target_block"],
                target_tokens=int(row["context_target_tokens"]),
                padding_type=row["padding_type"],
                rng=random.Random(f"stage44:{row['stimulus_id']}:{axis}:{arm}"),
                tokenizer=tokenizer,
            )
            manifest.append(
                {
                    **row,
                    "stimulus_id": f"{row['stimulus_id']}__{axis}__{arm}",
                    "parent_stimulus_id": row["stimulus_id"],
                    "prompt": prompt,
                    "description_text": replacement,
                    "description_token_count": token_len(replacement, tokenizer),
                    "context_actual_tokens": actual_tokens,
                    "context_length_hit": hit,
                    "padding_text": padding_text,
                    "padding_tokens_added": padding_tokens,
                    "prompt_without_padding_tokens": token_len(replacement + "\n\n" + row["target_block"], tokenizer),
                    "token_positions_json": token_positions_for(prompt, type("ItemView", (), row)(), tokenizer),
                    "linguistic_axis": axis,
                    "linguistic_arm": arm,
                    "evidence_tier": "stage44_linguistic_pressure_manifest",
                }
            )
    write_jsonl(output / "stage44_linguistic_pressure_stimuli.jsonl", manifest)
    summary: list[dict[str, Any]] = []
    for axis in sorted({row["linguistic_axis"] for row in manifest}):
        for arm in sorted({row["linguistic_arm"] for row in manifest if row["linguistic_axis"] == axis}):
            rows = [row for row in manifest if row["linguistic_axis"] == axis and row["linguistic_arm"] == arm]
            summary.append({"linguistic_axis": axis, "linguistic_arm": arm, "n_rows": len(rows), "n_parent_items": len({row["parent_stimulus_id"] for row in rows}), "lengths": sorted({row["context_target_tokens"] for row in rows})})
    write_csv(output / "stage44_linguistic_pressure_summary.csv", summary)
    decision = {
        "decision": "stage44_linguistic_pressure_manifest_ready",
        "n_parent_rows": len(source),
        "n_manifest_rows": len(manifest),
        "n_exact_length_rows": sum(bool(row["context_length_hit"]) for row in manifest),
        "axes": sorted({row["linguistic_axis"] for row in manifest}),
        "allowed_now": "Run balanced behavioral and typed-arbitration audits with parent-item paired comparisons after exact-length coverage is verified.",
        "forbidden_now": "Manifest readiness does not establish a linguistic effect or causal belief mediation.",
    }
    (output / "stage44_linguistic_pressure_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
