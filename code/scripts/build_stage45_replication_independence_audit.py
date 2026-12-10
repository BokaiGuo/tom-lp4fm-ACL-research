#!/usr/bin/env python3
"""Check whether the purported Stage-45 replication uses independent parents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


IDENTITY_FIELDS = (
    "description_text",
    "target_block",
    "agent_queried",
    "agent_other",
    "belief_answer",
    "reality_answer",
    "other_agent_answer",
    "object_distractor_answer",
    "context_target_tokens",
    "pressure_type",
    "info_level",
)


def read_jsonl(path: str) -> list[dict[str, object]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def identity(row: dict[str, object]) -> tuple[str, ...]:
    return tuple(str(row.get(field)) for field in IDENTITY_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage44-manifest", required=True)
    parser.add_argument("--stage45-source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    stage44 = read_jsonl(args.stage44_manifest)
    stage45 = read_jsonl(args.stage45_source)
    stage44_parents = {
        str(row["parent_stimulus_id"]): row
        for row in stage44
        if row.get("linguistic_axis") == "original_description"
        and row.get("linguistic_arm") == "original"
    }
    stage44_identities = {identity(row) for row in stage44_parents.values()}
    overlap = sum(identity(row) in stage44_identities for row in stage45)
    independent = overlap == 0
    decision = {
        "decision": "stage45_replication_independent" if independent else "stage45_replay_equivalent_not_independent",
        "stage44_parent_count": len(stage44_parents),
        "stage45_source_count": len(stage45),
        "identity_field_overlap_count": overlap,
        "identity_fields": list(IDENTITY_FIELDS),
        "allowed_now": "Treat Stage-45 as an execution reproducibility check only." if not independent else "Use Stage-45 as an independent parent-pool replication.",
        "forbidden_now": "Do not claim held-out linguistic replication from Stage-45." if not independent else "Independence alone does not establish effect replication.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
