#!/usr/bin/env python3
"""Audit a frozen Stage-58 manifest under a new tokenizer before GPU scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.scoring import answer_token_ids
from tom_experiment.stimuli import read_jsonl


ANSWER_FIELDS = (
    "belief_answer",
    "reality_answer",
    "foil_answer",
    "other_agent_answer",
    "distractor_answer",
    "instruction_target_answer",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(values: list[int]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-rows", type=int, default=2640)
    args = parser.parse_args()

    model = Path(args.model)
    manifest = Path(args.manifest)
    output = Path(args.output)
    rows = read_jsonl(manifest)
    tokenizer = AutoTokenizer.from_pretrained(
        model, use_fast=True, local_files_only=True
    )
    config = AutoConfig.from_pretrained(model, local_files_only=True)

    answer_count_histogram: Counter[int] = Counter()
    bad_answers: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    prompt_lengths_by_nominal: defaultdict[str, list[int]] = defaultdict(list)
    for row in rows:
        prompt_length = len(
            tokenizer.encode(row["prompt"], add_special_tokens=False)
        )
        prompt_lengths.append(prompt_length)
        nominal_length = row.get("length_target") or row.get("context_target_tokens")
        if nominal_length is None:
            raise ValueError(
                f"{row['stimulus_id']} is missing a nominal context-length field"
            )
        prompt_lengths_by_nominal[str(nominal_length)].append(prompt_length)
        for field in ANSWER_FIELDS:
            answer = row.get(field) or row["foil_answer"]
            ids = answer_token_ids(tokenizer, answer)
            answer_count_histogram[len(ids)] += 1
            if len(ids) != 1:
                bad_answers.append(
                    {
                        "stimulus_id": row["stimulus_id"],
                        "field": field,
                        "answer": answer,
                        "token_ids": ids,
                    }
                )

    unique_ids = len({row["stimulus_id"] for row in rows})
    max_position_embeddings = int(
        getattr(config, "max_position_embeddings", tokenizer.model_max_length)
    )
    ready = (
        len(rows) == args.expected_rows
        and unique_ids == args.expected_rows
        and not bad_answers
        and max(prompt_lengths) < max_position_embeddings
    )
    result = {
        "decision": (
            "cross_family_tokenizer_preflight_passed"
            if ready
            else "cross_family_tokenizer_preflight_blocked"
        ),
        "complete": True,
        "ready_for_weight_download_and_scoring": ready,
        "model_id": args.model_id,
        "model_path": str(model.resolve()),
        "manifest_path": str(manifest),
        "manifest_sha256": sha256(manifest),
        "n_rows": len(rows),
        "n_unique_stimulus_ids": unique_ids,
        "answer_evaluations": len(rows) * len(ANSWER_FIELDS),
        "answer_token_count_histogram": {
            str(key): value for key, value in sorted(answer_count_histogram.items())
        },
        "bad_answer_count": len(bad_answers),
        "bad_answer_examples": bad_answers[:20],
        "prompt_token_lengths": {
            "all": summarize(prompt_lengths),
            "by_nominal_qwen_length_target": {
                key: summarize(values)
                for key, values in sorted(prompt_lengths_by_nominal.items())
            },
        },
        "max_position_embeddings": max_position_embeddings,
        "length_boundary": (
            "Stage-58 nominal length_target labels were built with the Qwen tokenizer; "
            "new-checkpoint prompt-token counts are recorded here and must not be described as "
            "cross-tokenizer exact length matching."
        ),
        "allowed_now": (
            "Download the selected checkpoint and score the unchanged Stage-58 manifest."
            if ready
            else "Repair tokenizer compatibility only; do not score or interpret."
        ),
        "forbidden_now": (
            "Do not alter candidates, prompts, linguistic axes, statistical gates, or "
            "claim cross-family support before complete scoring and audit."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
