#!/usr/bin/env python3
"""Run strict, resumable greedy location generation on frozen Stage 77 rows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")
SOURCE_SHA256 = "79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7"
SUFFIX = "Give only the location. Do not explain.\nAnswer:"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def first_answer_segment(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def map_generation(text: str, candidates: dict[str, str]) -> tuple[str, str]:
    normalized = normalize_text(first_answer_segment(text))
    matches = []
    for kind in KINDS:
        candidate = normalize_text(candidates[kind])
        if re.search(rf"(?<!\w){re.escape(candidate)}(?!\w)", normalized):
            matches.append(kind)
    if len(matches) == 1:
        return matches[0], "mapped_unique"
    if len(matches) > 1:
        return "", "ambiguous_multiple_candidates"
    return "", "unmapped_no_complete_candidate"


def generation_prompt(prompt: str) -> str:
    stripped = prompt.rstrip()
    if not stripped.endswith("Answer:"):
        raise ValueError("frozen prompt does not end in Answer:")
    return stripped[: -len("Answer:")].rstrip() + "\n" + SUFFIX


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="14GiB")
    parser.add_argument("--cpu-memory", default="48GiB")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    source_path = Path(args.input)
    output_path = Path(args.output)
    if sha256(source_path) != SOURCE_SHA256:
        raise ValueError("frozen Stage 77 source hash mismatch")
    if "paper" in output_path.parts:
        raise ValueError("Stage 77 must remain outside manuscript directories")
    with source_path.open(encoding="utf-8", newline="") as handle:
        source = list(csv.DictReader(handle))
    if len(source) != 720 or len({row["stimulus_id"] for row in source}) != 720:
        raise ValueError("Stage 77 requires 720 unique frozen rows")
    if args.max_items is not None:
        source = source[: args.max_items]

    rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output_path.is_file() and output_path.stat().st_size:
        with output_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        completed = {str(row["stimulus_id"]) for row in rows}

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="auto",
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
        offload_folder=args.offload_folder,
    )
    model.eval()
    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    started = time.monotonic()
    newly = 0
    for row in source:
        if row["stimulus_id"] in completed:
            continue
        prompt = generation_prompt(row["prompt"])
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        suffix_ids = generated[0, input_ids.shape[1] :]
        text = tokenizer.decode(suffix_ids, skip_special_tokens=True)
        candidates = json.loads(row["candidate_answers_json"])
        if set(candidates) != set(KINDS) or len(set(candidates.values())) != 4:
            raise ValueError(f"malformed candidates: {row['stimulus_id']}")
        mapped_kind, mapping_status = map_generation(text, candidates)
        record = dict(row)
        record.update(
            {
                "generation_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "generation_instruction": SUFFIX,
                "generation_text": text,
                "generation_answer_segment": first_answer_segment(text),
                "generation_normalized": normalize_text(text),
                "generation_token_ids_json": json.dumps(suffix_ids.tolist()),
                "generation_token_count": int(len(suffix_ids)),
                "generation_mapped_source_kind": mapped_kind,
                "generation_mapping_status": mapping_status,
                "generation_do_sample": False,
                "generation_num_beams": 1,
                "generation_max_new_tokens": args.max_new_tokens,
                "generation_model": str(args.model),
            }
        )
        rows.append(record)
        newly += 1
        if newly % args.checkpoint_every == 0:
            write_rows(output_path, rows)
            elapsed = time.monotonic() - started
            print(json.dumps({"rows": len(rows), "newly": newly, "elapsed_seconds": elapsed}), flush=True)
    write_rows(output_path, rows)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "newly": newly,
                "elapsed_seconds": time.monotonic() - started,
                "output": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
