#!/usr/bin/env python3
"""Select an item-disjoint, fixed-lexical-rotation source for bridge replication."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def world_number(value: str) -> int:
    return int(value.rsplit("-", 1)[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-world", type=int, default=20)
    parser.add_argument("--max-world", type=int, default=39)
    parser.add_argument("--lexical-rotation", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    selected = [
        row for row in rows
        if args.min_world <= world_number(row["crossed_item_id"]) <= args.max_world
        and int(row.get("lexical_rotation_id", -1)) == args.lexical_rotation
    ]
    worlds = sorted({row["crossed_item_id"] for row in selected})
    expected = len(worlds) * 36
    if len(selected) != expected:
        raise SystemExit(f"expected {expected} rows for {len(worlds)} worlds, got {len(selected)}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            row = dict(row)
            row["evidence_tier"] = "coling_fresh_world_bridge_replication_source"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    decision = {
        "decision": "fresh_bridge_source_ready",
        "source": str(output),
        "worlds": worlds,
        "n_worlds": len(worlds),
        "n_rows": len(selected),
        "lexical_rotation": args.lexical_rotation,
        "item_disjoint_from_primary_worlds": all(world_number(w) >= 20 for w in worlds),
        "scoring_status": "not_run_gpu_unavailable",
    }
    decision_path = output.with_name("source_decision.json")
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
