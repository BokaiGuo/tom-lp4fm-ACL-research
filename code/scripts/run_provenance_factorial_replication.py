#!/usr/bin/env python3
"""Score the frozen new-schema provenance-factorial replication manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROLES = ("queried_belief", "reality", "focal", "neutral")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def extract_scores(
    logits: torch.Tensor, answer_ids_by_row: list[dict[str, list[int]]]
) -> list[tuple[dict[str, float], dict[str, list[float]]]]:
    expected = len(answer_ids_by_row) * len(ROLES)
    if logits.ndim != 3 or logits.shape[:2] != (expected, 3):
        raise ValueError(f"expected {(expected, 3)} logit tail, found {tuple(logits.shape)}")
    log_probs = torch.log_softmax(logits[:, :2, :].float(), dim=-1)
    output = []
    for row_index, answer_ids in enumerate(answer_ids_by_row):
        scores, pieces = {}, {}
        for role_index, role in enumerate(ROLES):
            if len(answer_ids[role]) != 2:
                raise ValueError(f"{role}: expected two tokens")
            sequence_index = row_index * len(ROLES) + role_index
            role_pieces = [
                float(log_probs[sequence_index, position, token].item())
                for position, token in enumerate(answer_ids[role])
            ]
            scores[role] = sum(role_pieces)
            pieces[role] = role_pieces
        output.append((scores, pieces))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="14GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--row-batch-size", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=64)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    source_path = Path(args.input)
    if sha256(source_path) != args.expected_input_sha256:
        raise ValueError("frozen provenance-factorial manifest hash mismatch")
    with source_path.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if len(source) != 6144 or len({row["stimulus_id"] for row in source}) != 6144:
        raise ValueError("provenance-factorial run requires 6,144 unique rows")
    if args.max_items is not None:
        source = source[: args.max_items]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "local_files_only": True,
        "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory},
        "offload_folder": args.offload_folder,
    }
    if args.load_in_8bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["dtype"] = torch.float16 if args.dtype == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    output_path = Path(args.output)
    rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output_path.is_file() and output_path.stat().st_size:
        with output_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        completed = {row["stimulus_id"] for row in rows}
    pending = [row for row in source if row["stimulus_id"] not in completed]
    started = time.monotonic()
    newly = 0
    for start in range(0, len(pending), args.row_batch_size):
        batch = pending[start : start + args.row_batch_size]
        answers_by_row, sequences, prompt_lengths = [], [], []
        for row in batch:
            candidates = json.loads(row["candidate_answers_json"])
            if set(candidates) != set(ROLES):
                raise ValueError(f"{row['stimulus_id']}: malformed roles")
            answers = {
                role: tokenizer.encode(" " + candidates[role], add_special_tokens=False)
                for role in ROLES
            }
            if {len(value) for value in answers.values()} != {2}:
                raise ValueError(f"{row['stimulus_id']}: non-two-token candidate")
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            prompt_lengths.append(len(prompt_ids))
            answers_by_row.append(answers)
            sequences.extend(prompt_ids + answers[role] for role in ROLES)
        max_len = max(map(len, sequences))
        padded = [[pad_id] * (max_len - len(seq)) + seq for seq in sequences]
        masks = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in sequences]
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attention = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention,
                logits_to_keep=3,
                use_cache=False,
            ).logits
        scored = extract_scores(logits, answers_by_row)
        for row_index, row in enumerate(batch):
            scores, pieces = scored[row_index]
            winner = max(scores, key=scores.get)
            record = dict(row)
            record.update(
                {
                    "model": str(args.model),
                    "score_evidence_tier": args.evidence_tier,
                    "prompt_token_count": prompt_lengths[row_index],
                    **{f"{role}_logprob": scores[role] for role in ROLES},
                    "candidate_sequence_logprobs_json": json.dumps(scores, sort_keys=True),
                    "candidate_token_logprobs_json": json.dumps(pieces, sort_keys=True),
                    "predicted_role": winner,
                    "binary_correct": int(scores["queried_belief"] > scores["reality"]),
                    "full_set_correct": int(winner == "queried_belief"),
                    "manifest_sha256": args.expected_input_sha256,
                    "sequence_score_type": "summed_autoregressive_logprob",
                    "score_dtype": args.dtype if not args.load_in_8bit else "8bit",
                }
            )
            rows.append(record)
            newly += 1
        if newly % args.checkpoint_every < len(batch):
            write_rows(output_path, rows)
            print(
                json.dumps(
                    {
                        "scored_rows": len(rows),
                        "target_rows": len(source),
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    write_rows(output_path, rows)
    print(
        json.dumps(
            {
                "decision": "provenance_factorial_scoring_complete",
                "n_rows": len(rows),
                "newly": newly,
                "output": str(output_path),
                "evidence_tier": args.evidence_tier,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
