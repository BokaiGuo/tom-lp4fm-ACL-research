#!/usr/bin/env python3
"""Build the resumable Phi typed-choice probe input from the frozen query-aligned manifest."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--existing", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if len(manifest) != 720 or len({r["stimulus_id"] for r in manifest}) != 720:
        raise ValueError("expected 720 unique frozen query-aligned rows")
    by_id = {r["stimulus_id"]: r for r in manifest}
    existing_ids: list[str] = []
    if args.existing:
        existing = list(csv.DictReader(args.existing.open(encoding="utf-8", newline="")))
        existing_ids = [r["stimulus_id"] for r in existing]
        if len(existing) != 8 or len(set(existing_ids)) != 8:
            raise ValueError("expected exactly eight checkpointed rows")
        if any(stimulus_id not in by_id for stimulus_id in existing_ids):
            raise ValueError("checkpointed rows are not from the frozen manifest")

    object_rows = [r for r in manifest if r.get("pressure_type") == "object_decoy"]
    axis_order = {
        "coreference_pronoun_ambiguity": 0,
        "description_order": 1,
        "negation_evidential_wording": 2,
    }
    arm_order = {
        "name_explicit": 0,
        "pronoun_ambiguous": 1,
        "role_first": 0,
        "state_first": 1,
        "affirmative_direct": 0,
        "negated_exclusion": 1,
    }
    # This is the deterministic order used by the interrupted smoke run:
    # length, linguistic axis, and arm.  Resume therefore skips exactly the
    # eight checkpointed rows and evaluates the four missing rows next.
    object_rows.sort(
        key=lambda r: (
            str(r["crossed_item_id"]),
            int(r["context_target_tokens"]),
            axis_order.get(str(r.get("linguistic_axis")), 99),
            arm_order.get(str(r.get("linguistic_arm")), 99),
        )
    )
    ordered = object_rows + [r for r in manifest if r.get("pressure_type") != "object_decoy"]
    if len(ordered) != 720:
        raise ValueError("unexpected object/non-object partition")
    if existing_ids and ordered[:8] != [by_id[i] for i in existing_ids]:
        raise ValueError("checkpoint ordering differs from the existing output")
    fields: list[str] = []
    for row in ordered:
        for key in row:
            if key not in fields:
                fields.append(key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    print(json.dumps({"rows": len(ordered), "first_ids": [r["stimulus_id"] for r in ordered[:12]]}, indent=2))


if __name__ == "__main__":
    main()
