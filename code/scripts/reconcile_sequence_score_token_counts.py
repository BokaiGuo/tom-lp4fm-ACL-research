#!/usr/bin/env python3
"""Reconcile legacy manifest token counts with scored joint-boundary ids.

This is a metadata-only migration.  It never changes candidate log-probabilities
or winners and refuses inputs that lack the current joint-boundary scoring
contract and per-candidate token ids.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

try:
    from scripts.score_sequence_logprobs import (
        TOKENIZATION_CONTRACT,
        reconciled_token_count_metadata,
    )
except ModuleNotFoundError:  # direct ``python scripts/...`` execution
    from score_sequence_logprobs import (  # type: ignore[no-redef]
        TOKENIZATION_CONTRACT,
        reconciled_token_count_metadata,
    )


METADATA_CONTRACT = "joint_suffix_token_ids_reconciled_v1"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def reconcile_row(row: dict[str, str], source_sha256: str) -> dict[str, str]:
    if row.get("scoring_tokenization_contract") != TOKENIZATION_CONTRACT:
        raise ValueError(
            f"{row.get('stimulus_id', '<unknown>')}: legacy/unknown scoring contract"
        )
    candidates = json.loads(row["candidate_answers_json"])
    answer_ids = json.loads(row["candidate_token_ids_json"])
    token_scores = json.loads(row["candidate_token_logprobs_json"])
    if set(candidates) != set(answer_ids) or set(candidates) != set(token_scores):
        raise ValueError("candidate text/id/logprob kinds do not match")
    for kind in candidates:
        if len(answer_ids[kind]) != len(token_scores[kind]):
            raise ValueError(f"{row['stimulus_id']}/{kind}: token score length mismatch")

    migrated = dict(row)
    migrated.update(reconciled_token_count_metadata(row, candidates, answer_ids))
    migrated["token_count_metadata_contract"] = METADATA_CONTRACT
    migrated["token_count_metadata_source_sha256"] = source_sha256
    return migrated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise ValueError("input and output must differ; migration is non-destructive")
    source_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
    rows = read_rows(args.input)
    if not rows:
        raise ValueError("input score table is empty")
    migrated = [reconcile_row(row, source_sha256) for row in rows]
    write_rows(args.output, migrated)
    report = {
        "input": str(args.input),
        "input_sha256": source_sha256,
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rows": len(migrated),
        "metadata_contract": METADATA_CONTRACT,
        "candidate_token_counts": sorted(
            {
                int(value)
                for row in migrated
                for value in json.loads(
                    row["candidate_sequence_token_counts_json"]
                ).values()
            }
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
