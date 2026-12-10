#!/usr/bin/env python3
"""Run a model-agnostic full candidate-set audit.

Unlike free generation, this scores every candidate as an autoregressive
continuation and reports both pairwise and full-set decisions.  Candidate
strings may have different token lengths; both summed and mean-token scores
are emitted, so length sensitivity is visible rather than silently discarded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tom_experiment.universal_candidate_audit import (
    KINDS,
    candidate_set_metrics,
    fixed_option_labels,
    parse_candidates,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [str(row.get("stimulus_id", "")) for row in rows]
    if not ids or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("input must contain unique non-empty stimulus_id values")
    token_lengths: dict[str, int] = {}
    for row in rows:
        candidates = parse_candidates(row)
        token_lengths[row["stimulus_id"]] = len(candidates)
        if not str(row.get("prompt", "")).strip():
            raise ValueError(f"{row['stimulus_id']}: missing prompt")
    return {"rows": len(rows), "candidate_kinds": list(KINDS), "unique_stimuli": len(ids)}


def _model_forward(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, keep: int) -> torch.Tensor:
    """Use the efficient logits_to_keep path, with a portable fallback."""
    try:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=keep,
            use_cache=False,
        )
        logits = output.logits
        if logits.shape[1] == keep:
            return logits
    except (TypeError, ValueError):
        pass
    return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -keep:, :]


def score_batch(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    rows: list[dict[str, Any]],
    terminator: str,
    label_interface: bool = False,
) -> list[dict[str, Any]]:
    sequences: list[list[int]] = []
    metadata: list[tuple[int, str, list[int]]] = []
    for row_index, row in enumerate(rows):
        prompt_ids = tokenizer.encode(str(row["prompt"]), add_special_tokens=False)
        candidates = parse_candidates(row)
        if label_interface:
            labels = fixed_option_labels()
            options = "; ".join(f"{labels[kind]}={candidates[kind]}" for kind in KINDS)
            prompt_text = str(row["prompt"])
            if prompt_text.rstrip().endswith("Answer:"):
                prompt_text = prompt_text.rstrip()[:-len("Answer:")].rstrip()
            prompt_text += (
                "\nOptions: " + options +
                ". Output only the option label (A, B, C, or D).\nAnswer:"
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        for kind in KINDS:
            continuation = labels[kind] if label_interface else candidates[kind]
            ids = tokenizer.encode(" " + continuation + terminator, add_special_tokens=False)
            if not ids:
                raise ValueError(f"{row['stimulus_id']}:{kind}: empty tokenized continuation")
            sequences.append(prompt_ids + ids)
            metadata.append((row_index, kind, ids))
    keep = max(len(ids) for _, _, ids in metadata) + 1
    max_length = max(len(sequence) for sequence in sequences)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    padded = [[pad_id] * (max_length - len(sequence)) + sequence for sequence in sequences]
    masks = [[0] * (max_length - len(sequence)) + [1] * len(sequence) for sequence in sequences]
    with torch.inference_mode():
        logits = _model_forward(
            model,
            torch.tensor(padded, dtype=torch.long, device=device),
            torch.tensor(masks, dtype=torch.long, device=device),
            keep,
        )
        log_probs = torch.log_softmax(logits.float(), dim=-1)
    output: list[dict[str, Any]] = [{"sum": {}, "mean": {}, "tokens": {}} for _ in rows]
    for sequence_index, (row_index, kind, ids) in enumerate(metadata):
        start = keep - len(ids) - 1
        pieces = [float(log_probs[sequence_index, start + offset, token].item()) for offset, token in enumerate(ids)]
        total = sum(pieces)
        output[row_index]["sum"][kind] = total
        output[row_index]["mean"][kind] = total / len(pieces)
        output[row_index]["tokens"][kind] = len(pieces)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--gpu-memory", default="8GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--row-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=16)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--terminator", default="\n")
    parser.add_argument(
        "--label-interface",
        action="store_true",
        help="Score fixed A/B/C/D option labels while preserving candidate provenance.",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    source_path = Path(args.input)
    rows = read_rows(source_path)
    if args.max_items is not None:
        rows = rows[: args.max_items]
    validation = validate_rows(rows)
    source_hash = sha256(source_path)
    if args.expected_input_sha256 and source_hash != args.expected_input_sha256:
        raise ValueError("candidate-set input hash mismatch")
    if args.validate_only:
        print(json.dumps({"decision": "universal_candidate_set_input_valid", "source_sha256": source_hash, **validation}, indent=2))
        return
    if args.row_batch_size < 1:
        raise ValueError("row-batch-size must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    load_kwargs: dict[str, Any] = {"dtype": dtype, "local_files_only": True}
    if args.cpu_only:
        load_kwargs["device_map"] = "cpu"
    else:
        load_kwargs.update({"device_map": "auto", "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory}, "offload_folder": args.offload_folder})
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    device = model.get_input_embeddings().weight.device
    output_path = Path(args.output)
    output_rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output_path.is_file() and output_path.stat().st_size:
        with output_path.open(encoding="utf-8", newline="") as handle:
            output_rows = list(csv.DictReader(handle))
        completed = {row["stimulus_id"] for row in output_rows}
    pending = [row for row in rows if row["stimulus_id"] not in completed]
    started = time.monotonic()
    newly = 0
    for start in range(0, len(pending), args.row_batch_size):
        batch = pending[start : start + args.row_batch_size]
        scored = score_batch(model, tokenizer, device, batch, args.terminator, args.label_interface)
        for row, result in zip(batch, scored, strict=True):
            metrics_sum = candidate_set_metrics(result["sum"])
            metrics_mean = candidate_set_metrics(result["mean"])
            output_rows.append({
                **row,
                "audit_model": str(args.model),
                "audit_dtype": args.dtype,
                "audit_source_sha256": source_hash,
                "audit_terminator": args.terminator,
                "audit_interface": "fixed_option_labels" if args.label_interface else "candidate_text",
                "candidate_label_map_json": json.dumps(
                    fixed_option_labels() if args.label_interface else {}, sort_keys=True
                ),
                "candidate_sum_logprobs_json": json.dumps(result["sum"], sort_keys=True),
                "candidate_mean_logprobs_json": json.dumps(result["mean"], sort_keys=True),
                "candidate_token_counts_json": json.dumps(result["tokens"], sort_keys=True),
                "sum_pairwise_pass": int(metrics_sum["pairwise_pass"]),
                "sum_full_set_pass": int(metrics_sum["full_set_pass"]),
                "sum_hidden_failure": int(metrics_sum["hidden_failure"]),
                "sum_full_set_winner": metrics_sum["full_set_winner"],
                "mean_pairwise_pass": int(metrics_mean["pairwise_pass"]),
                "mean_full_set_pass": int(metrics_mean["full_set_pass"]),
                "mean_hidden_failure": int(metrics_mean["hidden_failure"]),
                "mean_full_set_winner": metrics_mean["full_set_winner"],
            })
            newly += 1
        if newly % args.checkpoint_every < len(batch):
            write_rows(output_path, output_rows)
            print(json.dumps({"rows": len(output_rows), "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    write_rows(output_path, output_rows)
    print(json.dumps({"decision": "universal_candidate_set_audit_complete", "rows": len(output_rows), "newly": newly, "output": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()
