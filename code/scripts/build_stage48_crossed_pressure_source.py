#!/usr/bin/env python3
"""Build a same-item crossed pressure-topology stimulus source.

Each crossed item reuses the same sampled agents, objects, and four candidate
locations across role, object, and combined pressure. Only the conflict topology
encoded by the story changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.stimuli import build_descriptions, build_stimulus_row, make_item


FAMILIES = ("role_decoy", "object_decoy", "role_object_decoy")
LENGTHS = (1024, 2048)
INVARIANT_FIELDS = (
    "agent_queried",
    "agent_other",
    "object_name",
    "source",
    "target",
    "belief_answer",
    "reality_answer",
    "other_agent_answer",
    "distractor_answer",
)


def latent_signature(row: dict[str, Any]) -> str:
    payload = "\x1f".join(str(row.get(field, "")) for field in INVARIANT_FIELDS)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--n-items", type=int, default=30)
    parser.add_argument("--seed", type=int, default=4801)
    parser.add_argument("--id-prefix", default="stage48")
    parser.add_argument("--stage-name", default="stage48")
    parser.add_argument("--overlap-sources", nargs="*", default=[])
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    description = build_descriptions(["L3-mis-other-agent"], tokenizer)["L3-mis-other-agent"]
    rows: list[dict[str, Any]] = []
    invariant_failures = 0
    examples_cache: dict[tuple[str, int], tuple[str, list[str]]] = {}
    padding_cache: dict[tuple[str, int, str, int], str] = {}

    for item_index in range(args.n_items):
        crossed_item_id = f"{args.id_prefix}-crossed-{item_index:05d}"
        items = []
        for family in FAMILIES:
            rng = random.Random(f"{args.stage_name}:{args.seed}:{item_index}:latent")
            items.append(
                make_item(
                    rng=rng,
                    item_index=item_index,
                    split="train",
                    item_type="false_belief",
                    pressure_type=family,
                    tokenizer=tokenizer,
                    item_id_prefix=args.id_prefix,
                )
            )
        reference = asdict(items[0])
        if any(
            any(asdict(item)[field] != reference[field] for field in INVARIANT_FIELDS)
            for item in items[1:]
        ):
            invariant_failures += 1
        signature = latent_signature(reference)
        for item in items:
            for length in LENGTHS:
                row = asdict(
                    build_stimulus_row(
                        item=item,
                        description=description,
                        context_target_tokens=length,
                        padding_type="neutral",
                        shots=0,
                        seed=args.seed,
                        tokenizer=tokenizer,
                        require_single_token_answers=True,
                        examples_cache=examples_cache,
                        padding_cache=padding_cache,
                    )
                )
                row["crossed_item_id"] = crossed_item_id
                row["crossed_latent_signature"] = signature
                row["evidence_tier"] = f"{args.stage_name}_same_item_crossed_pressure_source"
                rows.append(row)

    prior_signatures: set[str] = set()
    for path in args.overlap_sources:
        for row in read_jsonl(path):
            prior_signatures.add(latent_signature(row))
    current_signatures = {str(row["crossed_latent_signature"]) for row in rows}
    overlap = current_signatures & prior_signatures
    exact = sum(bool(row["context_length_hit"]) for row in rows)
    candidate_invariance = 0
    for crossed_id in {str(row["crossed_item_id"]) for row in rows}:
        block = [row for row in rows if row["crossed_item_id"] == crossed_id]
        candidate_invariance += int(len({row["candidate_answers_json"] for row in block}) == 1)
    valid = (
        len(rows) == args.n_items * len(FAMILIES) * len(LENGTHS)
        and exact == len(rows)
        and invariant_failures == 0
        and candidate_invariance == args.n_items
        and not overlap
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": f"{args.stage_name}_same_item_crossed_source_ready" if valid else f"{args.stage_name}_same_item_crossed_source_failed",
        "n_crossed_items": args.n_items,
        "n_source_rows": len(rows),
        "n_exact_length_rows": exact,
        "candidate_invariant_item_blocks": candidate_invariance,
        "invariant_failures": invariant_failures,
        "prior_latent_signature_overlap": len(overlap),
        "pressure_families": list(FAMILIES),
        "context_lengths": list(LENGTHS),
        "instruction_target_kind": "other_agent",
    }
    Path(args.decision).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
