#!/usr/bin/env python3
"""Rebind frozen generation outputs to corrected score rows.

The generation runner stores a complete copy of its input score row next to
the generated fields.  When score tokenization is corrected without changing
the prompt or candidates, rerunning generation is unnecessary: this utility
verifies the immutable generation interface and then overlays only the
``generation_*`` fields onto the corrected score rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


CONTRACT = "same_stimulus_prompt_candidates_generation_fields_rebound_v1"
IDENTITY_FIELDS = (
    "stimulus_id",
    "crossed_item_id",
    "prompt",
    "candidate_answers_json",
    "agent_queried",
    "agent_other",
    "object_name",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 720 or len({row["stimulus_id"] for row in rows}) != 720:
        raise ValueError(f"{path}: expected 720 unique rows")
    return rows


def expected_generation_prompt_hash(row: dict[str, str]) -> str:
    prompt = row["prompt"].rstrip()
    if not prompt.endswith("Answer:"):
        raise ValueError(f"{row['stimulus_id']}: prompt does not end in Answer:")
    generation_prompt = (
        prompt[: -len("Answer:")].rstrip()
        + "\n"
        + row["generation_instruction"]
    )
    return hashlib.sha256(generation_prompt.encode()).hexdigest()


def rebind(
    score_rows: list[dict[str, str]],
    generation_rows: list[dict[str, str]],
    score_sha256: str,
    generation_sha256: str,
) -> list[dict[str, str]]:
    generations = {row["stimulus_id"]: row for row in generation_rows}
    score_ids = {row["stimulus_id"] for row in score_rows}
    if score_ids != set(generations):
        raise ValueError("score and generation stimulus IDs differ")

    output: list[dict[str, str]] = []
    for score in score_rows:
        generated = generations[score["stimulus_id"]]
        for field in IDENTITY_FIELDS:
            if score.get(field) != generated.get(field):
                raise ValueError(f"{score['stimulus_id']}: mismatch in {field}")
        expected_hash = expected_generation_prompt_hash(generated)
        if generated.get("generation_prompt_sha256") != expected_hash:
            raise ValueError(
                f"{score['stimulus_id']}: generation prompt hash mismatch"
            )

        row = dict(score)
        row.update(
            {
                key: value
                for key, value in generated.items()
                if key.startswith("generation_")
            }
        )
        row["generation_original_source_sha256"] = generated.get(
            "generation_source_sha256", ""
        )
        row["generation_original_csv_sha256"] = generation_sha256
        row["generation_source_sha256"] = score_sha256
        row["generation_rebind_contract"] = CONTRACT
        output.append(row)
    return output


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--generations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    score_path = Path(args.scores)
    generation_path = Path(args.generations)
    output_path = Path(args.output)
    if output_path in {score_path, generation_path}:
        raise ValueError("output must not overwrite an input artifact")
    score_sha = sha256(score_path)
    generation_sha = sha256(generation_path)
    rows = rebind(
        read_rows(score_path),
        read_rows(generation_path),
        score_sha,
        generation_sha,
    )
    write_rows(output_path, rows)
    print(
        f"rows={len(rows)} output={output_path} sha256={sha256(output_path)} "
        f"contract={CONTRACT}"
    )


if __name__ == "__main__":
    main()
