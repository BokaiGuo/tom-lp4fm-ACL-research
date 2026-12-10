#!/usr/bin/env python3
"""Score the frozen prospective generic-distractor manifest."""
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


ROLES = ("queried_belief", "reality", "provenance_rival", "neutral_filler")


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


def extract_candidate_scores(
    logits: torch.Tensor,
    answer_ids_by_row: list[dict[str, list[int]]],
) -> list[tuple[dict[str, float], dict[str, list[float]]]]:
    """Extract two-token autoregressive scores from the final-logit window.

    Each manifest row contributes four prompt-plus-answer sequences. With a
    two-token answer, the first two positions of a three-logit tail predict the
    first and second answer tokens; the third predicts a token after the answer
    and must not enter the score.
    """
    expected_sequences = len(answer_ids_by_row) * len(ROLES)
    if logits.ndim != 3 or logits.shape[0] != expected_sequences:
        raise ValueError(
            f"expected {expected_sequences} sequence logits, got {tuple(logits.shape)}"
        )
    if logits.shape[1] != 3:
        raise ValueError(f"expected a three-logit tail, got {tuple(logits.shape)}")
    log_probs = torch.log_softmax(logits[:, :2, :].float(), dim=-1)
    output: list[tuple[dict[str, float], dict[str, list[float]]]] = []
    for row_index, answer_ids in enumerate(answer_ids_by_row):
        scores: dict[str, float] = {}
        pieces: dict[str, list[float]] = {}
        for role_index, role in enumerate(ROLES):
            token_ids = answer_ids[role]
            if len(token_ids) != 2:
                raise ValueError(f"{role}: expected two answer tokens, got {len(token_ids)}")
            sequence_index = row_index * len(ROLES) + role_index
            role_pieces = [
                float(log_probs[sequence_index, pos, token_id].item())
                for pos, token_id in enumerate(token_ids)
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
    parser.add_argument("--gpu-memory", default="13GiB")
    parser.add_argument("--cpu-memory", default="20GiB")
    parser.add_argument("--row-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), required=True)
    args = parser.parse_args()

    source_path = Path(args.input)
    if sha256(source_path) != args.expected_input_sha256:
        raise ValueError("frozen generic-distractor manifest hash mismatch")
    with source_path.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if len(source) != 2880 or len({row["stimulus_id"] for row in source}) != 2880:
        raise ValueError("generic-distractor run requires 2,880 unique rows")
    if args.max_items is not None:
        source = source[: args.max_items]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "local_files_only": True,
        "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory},
        "offload_folder": args.offload_folder,
    }
    if args.load_in_8bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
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
        answer_ids_by_row: list[dict[str, list[int]]] = []
        sequences: list[list[int]] = []
        prompt_lengths: list[int] = []
        for row in batch:
            candidates = json.loads(row["candidate_answers_json"])
            if set(candidates) != set(ROLES):
                raise ValueError(f"malformed candidate roles: {row['stimulus_id']}")
            answer_ids = {
                role: tokenizer.encode(" " + candidates[role], add_special_tokens=False)
                for role in ROLES
            }
            if {len(ids) for ids in answer_ids.values()} != {2}:
                raise ValueError(f"non-matched candidate lengths: {row['stimulus_id']}")
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            prompt_lengths.append(len(prompt_ids))
            answer_ids_by_row.append(answer_ids)
            sequences.extend(prompt_ids + answer_ids[role] for role in ROLES)
        max_len = max(map(len, sequences))
        padded = [[pad_id] * (max_len - len(seq)) + seq for seq in sequences]
        masks = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in sequences]
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=3,
            ).logits
            if logits.shape[1] != 3:
                raise RuntimeError(f"model did not honor logits_to_keep: {tuple(logits.shape)}")
        batch_scores = extract_candidate_scores(logits, answer_ids_by_row)
        for row_index, row in enumerate(batch):
            scores, pieces = batch_scores[row_index]
            winner = max(scores, key=scores.get)
            record = dict(row)
            record.update(
                {
                    "model": str(args.model),
                    "evidence_tier": args.evidence_tier,
                    "prompt_token_count": prompt_lengths[row_index],
                    "queried_belief_logprob": scores["queried_belief"],
                    "reality_logprob": scores["reality"],
                    "provenance_rival_logprob": scores["provenance_rival"],
                    "neutral_filler_logprob": scores["neutral_filler"],
                    "candidate_sequence_logprobs_json": json.dumps(scores, sort_keys=True),
                    "candidate_token_logprobs_json": json.dumps(pieces, sort_keys=True),
                    "predicted_role": winner,
                    "binary_correct": int(scores["queried_belief"] > scores["reality"]),
                    "four_way_correct": int(winner == "queried_belief"),
                    "sequence_score_type": "summed_autoregressive_logprob",
                    "manifest_sha256": args.expected_input_sha256,
                }
            )
            rows.append(record)
            newly += 1
        if newly % args.checkpoint_every < len(batch):
            write_rows(output_path, rows)
            print(json.dumps({"scored_rows": len(rows), "target_rows": len(source), "elapsed_seconds": time.monotonic() - started}), flush=True)
    write_rows(output_path, rows)
    print(json.dumps({"decision": "generic_distractor_scoring_complete", "n_rows": len(rows), "newly": newly, "output": str(output_path), "evidence_tier": args.evidence_tier}, indent=2))


if __name__ == "__main__":
    main()
