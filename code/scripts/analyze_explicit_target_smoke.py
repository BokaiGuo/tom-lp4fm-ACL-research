#!/usr/bin/env python3
"""Summarize a paired explicit-target generation smoke test.

This report is intentionally descriptive: it keeps the frozen score labels
fixed and does not promote a CPU smoke test to the preregistered bridge.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


KINDS = {"queried_belief", "reality", "other_agent", "object_distractor"}


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["stimulus_id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"{path}: duplicate stimulus_id")
    return indexed


def source_outcome(row: dict[str, str]) -> str:
    if row.get("generation_mapping_status") != "mapped_unique":
        return "unmapped"
    value = row.get("generation_mapped_source_kind", "")
    return value if value in KINDS else "unmapped"


def score_labels(row: dict[str, str]) -> tuple[bool, bool]:
    scores = {
        "queried_belief": float(row["belief_logprob"]),
        "reality": float(row["reality_logprob"]),
        "other_agent": float(row["other_agent_logprob"]),
        "object_distractor": float(row["object_distractor_logprob"]),
    }
    pairwise = scores["queried_belief"] > scores["reality"]
    hidden = pairwise and max(scores, key=scores.get) != "queried_belief"
    return pairwise, hidden


def summarize(base: dict[str, dict[str, str]], variant: dict[str, dict[str, str]]) -> dict[str, Any]:
    ids = sorted(set(base) & set(variant))
    if not ids:
        raise ValueError("no paired rows")
    transitions = Counter((source_outcome(base[item]), source_outcome(variant[item])) for item in ids)
    hidden_ids = [item for item in ids if score_labels(base[item])[1]]
    object_ids = [item for item in ids if "object_decoy" in item]
    def mapped(rows: dict[str, dict[str, str]], subset: list[str]) -> int:
        return sum(source_outcome(rows[item]) != "unmapped" for item in subset)
    return {
        "n_paired_rows": len(ids),
        "n_hidden_failure_rows": len(hidden_ids),
        "n_object_decoy_rows": len(object_ids),
        "baseline_outcomes": dict(sorted(Counter(source_outcome(base[item]) for item in ids).items())),
        "variant_outcomes": dict(sorted(Counter(source_outcome(variant[item]) for item in ids).items())),
        "transitions": {f"{left}->{right}": count for (left, right), count in sorted(transitions.items())},
        "paired_source_decision_changes": sum(left != right for left, right in transitions),
        "mapped_rows": {"baseline": mapped(base, ids), "variant": mapped(variant, ids)},
        "object_decoy_outcomes": {
            "baseline": dict(sorted(Counter(source_outcome(base[item]) for item in object_ids).items())),
            "variant": dict(sorted(Counter(source_outcome(variant[item]) for item in object_ids).items())),
        },
        "hidden_failure_outcomes": {
            "baseline": dict(sorted(Counter(source_outcome(base[item]) for item in hidden_ids).items())),
            "variant": dict(sorted(Counter(source_outcome(variant[item]) for item in hidden_ids).items())),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base, variant = read(args.baseline), read(args.variant)
    report = {
        "decision": "exploratory_explicit_target_smoke",
        "baseline": {"path": str(args.baseline), "sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest()},
        "variant": {"path": str(args.variant), "sha256": hashlib.sha256(args.variant.read_bytes()).hexdigest()},
        "summary": summarize(base, variant),
        "claim_boundary": "CPU smoke only; descriptive interface evidence, not a frozen GPU bridge or preregistered gate.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
