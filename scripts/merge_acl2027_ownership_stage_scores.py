#!/usr/bin/env python3
"""Merge disjoint stage scores and require exact prompt coverage."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def merge(prompts: list[dict[str, Any]], score_sets: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    expected = {row["row_id"] for row in prompts}
    merged: dict[str, dict[str, Any]] = {}
    for scores in score_sets:
        for row in scores:
            rid = row["row_id"]
            if rid not in expected:
                raise ValueError(f"score row not in diagnostic prompt set: {rid}")
            if rid in merged:
                raise ValueError(f"duplicate score row across inputs: {rid}")
            merged[rid] = row
    missing = expected - set(merged)
    if missing:
        raise ValueError(f"missing {len(missing)} diagnostic score rows; first={sorted(missing)[:3]}")
    return [merged[row["row_id"]] for row in prompts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = merge(read(args.run_dir / "prompts.jsonl"), [read(path) for path in args.inputs])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                           encoding="utf-8")
    print(json.dumps({"status": "complete_exact_coverage", "rows": len(rows),
                      "inputs": [str(p) for p in args.inputs], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
