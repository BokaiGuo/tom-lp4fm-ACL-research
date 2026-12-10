#!/usr/bin/env python3
"""Select an item-disjoint other-agent target pool for Stage-46."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: str) -> list[dict[str, object]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-source", required=True)
    parser.add_argument("--stage44-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()

    candidates = read_jsonl(args.candidate_source)
    stage44 = read_jsonl(args.stage44_source)
    stage44_item_ids = {str(row["item_id"]) for row in stage44}
    selected = [
        row
        for row in candidates
        if row.get("info_level") == "L3-mis-other-agent"
        and row.get("instruction_target_kind") == "other_agent"
        and bool(row.get("single_token_answers"))
    ]
    selected_item_ids = {str(row["item_id"]) for row in selected}
    overlap = selected_item_ids & stage44_item_ids
    lengths = sorted({int(row["context_target_tokens"]) for row in selected})
    valid = len(selected) == 80 and len(selected_item_ids) == 40 and not overlap and lengths == [1024, 2048]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "stage46_independent_source_ready" if valid else "stage46_independent_source_failed",
        "n_selected_rows": len(selected),
        "n_selected_items": len(selected_item_ids),
        "stage44_item_overlap": len(overlap),
        "context_lengths": lengths,
        "info_level": "L3-mis-other-agent",
        "instruction_target_kind": "other_agent",
    }
    Path(args.decision).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
