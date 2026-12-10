#!/usr/bin/env python3
"""Score a frozen candidate-set rewrite-factorial manifest on one local model."""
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def extract_scores(logits: torch.Tensor, answer_ids_by_row: list[dict[str, list[int]]]) -> list[tuple[dict[str, float], dict[str, list[float]]]]:
    expected = len(answer_ids_by_row) * len(ROLES)
    if logits.ndim != 3 or logits.shape[:2] != (expected, 3):
        raise ValueError(f"expected {(expected, 3)} logit tail, found {tuple(logits.shape)}")
    log_probs = torch.log_softmax(logits[:, :2, :].float(), dim=-1)
    output = []
    for row_index, answer_ids in enumerate(answer_ids_by_row):
        scores: dict[str, float] = {}
        pieces: dict[str, list[float]] = {}
        for role_index, role in enumerate(ROLES):
            ids = answer_ids[role]
            if len(ids) != 2:
                raise ValueError(f"{role}: expected two tokens, found {len(ids)}")
            sequence_index = row_index * len(ROLES) + role_index
            values = [float(log_probs[sequence_index, position, token].item()) for position, token in enumerate(ids)]
            scores[role] = sum(values)
            pieces[role] = values
        output.append((scores, pieces))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--expected-rows", type=int, default=6912)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="14GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--row-batch-size", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=96)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    source_path = Path(args.input)
    if sha256(source_path) != args.expected_input_sha256:
        raise ValueError("frozen synthetic rewrite manifest hash mismatch")
    with source_path.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if len(source) != args.expected_rows or len({row["stimulus_id"] for row in source}) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows:,} unique rows")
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
        kwargs["dtype"] = torch.float16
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
        if {row.get("manifest_sha256") for row in rows} != {args.expected_input_sha256}:
            raise ValueError("resume file was produced from a different manifest")
        if len({row["stimulus_id"] for row in rows}) != len(rows):
            raise ValueError("resume file contains duplicate stimulus IDs")
        completed = {row["stimulus_id"] for row in rows}
        unknown = completed - {row["stimulus_id"] for row in source}
        if unknown:
            raise ValueError("resume file contains rows outside the frozen manifest")
    pending = [row for row in source if row["stimulus_id"] not in completed]
    started = time.monotonic()
    newly = 0
    print(json.dumps({
        "purpose": "Measure pairwise/full-set divergence and rewrite sensitivity on 144 independent worlds.",
        "pending_rows": len(pending),
        "row_batch_size": args.row_batch_size,
        "precision": "int8" if args.load_in_8bit else "float16",
    }), flush=True)
    for start in range(0, len(pending), args.row_batch_size):
        batch = pending[start : start + args.row_batch_size]
        answers_by_row: list[dict[str, list[int]]] = []
        sequences: list[list[int]] = []
        prompt_lengths: list[int] = []
        for row in batch:
            candidates = json.loads(row["candidate_answers_json"])
            if set(candidates) != set(ROLES):
                raise ValueError(f"{row['stimulus_id']}: malformed candidate roles")
            answers = {role: tokenizer.encode(" " + candidates[role], add_special_tokens=False) for role in ROLES}
            if {len(ids) for ids in answers.values()} != {2}:
                raise ValueError(f"{row['stimulus_id']}: candidates are not all two tokens")
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            prompt_lengths.append(len(prompt_ids))
            answers_by_row.append(answers)
            sequences.extend(prompt_ids + answers[role] for role in ROLES)
        max_len = max(map(len, sequences))
        padded = [[pad_id] * (max_len - len(sequence)) + sequence for sequence in sequences]
        attention = [[0] * (max_len - len(sequence)) + [1] * len(sequence) for sequence in sequences]
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attention, dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=3,
                use_cache=False,
            ).logits
        scored = extract_scores(logits, answers_by_row)
        for row_index, row in enumerate(batch):
            scores, pieces = scored[row_index]
            winner = max(scores, key=scores.get)
            record = dict(row)
            record.update({
                "model": str(args.model),
                "score_evidence_tier": args.evidence_tier,
                "model_precision": "int8" if args.load_in_8bit else "float16",
                "prompt_token_count": prompt_lengths[row_index],
                **{f"{role}_logprob": scores[role] for role in ROLES},
                "candidate_sequence_logprobs_json": json.dumps(scores, sort_keys=True),
                "candidate_token_logprobs_json": json.dumps(pieces, sort_keys=True),
                "predicted_role": winner,
                "binary_correct": int(scores["queried_belief"] > scores["reality"]),
                "full_set_correct": int(winner == "queried_belief"),
                "hidden_failure": int(scores["queried_belief"] > scores["reality"] and winner != "queried_belief"),
                "audit_vulnerability": max(scores[role] for role in ROLES if role != "queried_belief") - scores["queried_belief"],
                "manifest_sha256": args.expected_input_sha256,
                "sequence_score_type": "summed_autoregressive_logprob",
            })
            rows.append(record)
            newly += 1
        if newly % args.checkpoint_every < len(batch):
            write_rows(output_path, rows)
            print(json.dumps({
                "scored_rows": len(rows),
                "target_rows": len(source),
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }), flush=True)
    write_rows(output_path, rows)
    print(json.dumps({
        "decision": "synthetic_rewrite_factorial_scoring_complete",
        "n_rows": len(rows),
        "newly_scored": newly,
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "evidence_tier": args.evidence_tier,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
