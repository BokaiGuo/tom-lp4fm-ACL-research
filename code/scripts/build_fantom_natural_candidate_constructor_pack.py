#!/usr/bin/env python3
"""Build a one-item-per-conversation FANToM candidate-construction pack."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_rank(seed: int, conv_id: str, set_id: str) -> str:
    return hashlib.sha256(f"{seed}|{conv_id}|{set_id}".encode()).hexdigest()


def first_order_inaccessible(item: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in item["beliefQAs"]
        if row.get("tom_type") == "first-order"
        and row.get("missed_info_accessibility") == "inaccessible"
    ]
    if len(candidates) > 1:
        raise ValueError(f"{item['set_id']}: multiple inaccessible first-order questions")
    return candidates[0] if candidates else None


def select_items(data: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    by_conv: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for item in data:
        belief = first_order_inaccessible(item)
        if belief is not None:
            by_conv[str(item["conv_id"])].append((item, belief))
    selected = []
    for conv_id in sorted(by_conv, key=lambda value: int(value)):
        item, belief = min(
            by_conv[conv_id],
            key=lambda pair: stable_rank(seed, conv_id, str(pair[0]["set_id"])),
        )
        selected.append({"item": item, "belief": belief})
    return selected


def candidate_reservoir(data: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_conv: dict[str, list[str]] = defaultdict(list)
    for item in data:
        values = [
            item["factQA"].get("correct_answer", ""),
            item["factQA"].get("wrong_answer", ""),
        ]
        for belief in item["beliefQAs"]:
            values.extend((belief.get("correct_answer", ""), belief.get("wrong_answer", "")))
        for value in values:
            clean = str(value).strip()
            if clean and clean not in by_conv[str(item["conv_id"])]:
                by_conv[str(item["conv_id"])].append(clean)
    return by_conv


def build_rows(data: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    reservoir = candidate_reservoir(data)
    output = []
    for index, selected in enumerate(select_items(data, seed), start=1):
        item = selected["item"]
        belief = selected["belief"]
        conv_id = str(item["conv_id"])
        output.append(
            {
                "construction_id": f"FAN-CAND-{index:03d}",
                "dataset": "FANToM-v1",
                "cluster_id": conv_id,
                "set_id": item["set_id"],
                "part_id": item["part_id"],
                "target_agent": item["joining_speaker"],
                "context": item["short_context"],
                "original_question": belief["question"],
                "queried_belief_candidate_official": belief["correct_answer"],
                "suggested_reality_candidate_from_official_rival": belief["wrong_answer"],
                "official_fact_question": item["factQA"]["question"],
                "official_fact_answer": item["factQA"]["correct_answer"],
                "missed_info": item["missed_info"],
                "same_conversation_candidate_reservoir_json": json.dumps(
                    reservoir[conv_id], ensure_ascii=False
                ),
                "eligibility_yes_no_uncertain": "",
                "ineligibility_reason": "",
                "reality_candidate": "",
                "reality_evidence_quote": "",
                "other_source_candidate": "",
                "other_source_provenance": "",
                "other_source_evidence_quote": "",
                "generic_plausible_candidate": "",
                "generic_candidate_rationale": "",
                "all_four_candidates_answer_same_question_yes_no": "",
                "all_four_candidate_meanings_distinct_yes_no": "",
                "constructor_comment": "",
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="external/fantom-main/data/fantom/fantom_v1.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()

    input_path = Path(args.input)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    rows = build_rows(data, args.seed)
    if len(rows) != 237 or len({row["cluster_id"] for row in rows}) != 237:
        raise ValueError("expected one item from each of 237 eligible conversations")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "candidate_constructor.csv", rows)
    decision = {
        "decision": "fantom_natural_candidate_constructor_pack_ready",
        "dataset": "FANToM-v1",
        "source": str(input_path),
        "source_sha256": sha256(input_path),
        "selection_seed": args.seed,
        "n_source_sets": len(data),
        "n_selected_items": len(rows),
        "n_independent_conversations": len({row["cluster_id"] for row in rows}),
        "selection_rule": (
            "inaccessible first-order belief items only; one deterministic hash-ranked "
            "set per conversation"
        ),
        "status": "candidate_construction_pending_human",
        "allowed_now": "Use this sheet for human candidate construction and eligibility screening.",
        "forbidden_now": (
            "Do not score models, call the four-way intervention valid, or treat official "
            "wrong answers as reality without human evidence review."
        ),
    }
    (output / "constructor_pack_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "CONSTRUCTION_PROTOCOL.md").write_text(
        """# FANToM natural candidate construction protocol

This is a candidate-authoring stage, not a model evaluation and not the blinded
validation stage. Work from the conversation and evidence, never from model
scores or the desired experimental direction.

For each row:

1. Mark the item eligible only if four distinct answers can answer the original
   belief question in the same grammatical form: queried-agent belief, reality,
   another semantically licensed information source, and a generic plausible
   distractor.
2. The official wrong answer is only a suggestion for reality. Copy or revise it
   only when the context supports it, and quote the supporting context.
3. The other-source candidate must be licensed by a named speaker, record, or
   reported belief in the context and must differ in meaning from reality.
4. The generic candidate must be locally plausible and answer-compatible but
   must not encode a character's belief or the actual state. Explain why it is
   plausible; do not use an arbitrary unrelated answer.
5. Mark ineligible rather than inventing a distinction the conversation does
   not contain. Ineligibility is a valid and expected outcome.
6. Do not normalize length or wording to favor any model. Token/length matching
   is applied only after semantic construction and before blinded validation.

After this sheet is frozen, a separate script randomizes candidate order and
creates role-blinded validation sheets for at least two independent human
annotators. The constructor must not serve as either primary validator.
""",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
