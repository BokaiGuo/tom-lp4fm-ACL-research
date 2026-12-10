#!/usr/bin/env python3
"""Run resumable greedy typed-location generation for a frozen score profile."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from scripts.run_stage77_greedy_generation import (
        KINDS,
        SUFFIX,
        first_answer_segment,
        generation_prompt,
        map_generation,
        normalize_text,
    )
except ModuleNotFoundError:
    from run_stage77_greedy_generation import (
        KINDS,
        SUFFIX,
        first_answer_segment,
        generation_prompt,
        map_generation,
        normalize_text,
    )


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="13GiB")
    parser.add_argument("--cpu-memory", default="20GiB")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument(
        "--instruction-variant",
        choices=(
            "frozen",
            "location_only",
            "query_source_explicit",
            "query_source_short",
            "query_source_named",
            "query_source_choices",
            "query_source_option_labels",
            "query_source_typed_choices",
            "query_source_typed_neutral",
            "query_source_typed_fixed",
            "query_source_typed_epistemic",
        ),
        default="frozen",
        help=(
            "Frozen primary wording, preregistered lexical-format robustness wording, "
            "or an exploratory explicit queried-belief target intervention."
        ),
    )
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run the frozen greedy bridge on CPU when CUDA is unavailable.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    if args.num_beams < 1:
        raise ValueError("num beams must be positive")

    if args.instruction_variant == "frozen":
        suffix = SUFFIX
    elif args.instruction_variant == "location_only":
        suffix = "Respond with the location only.\nAnswer:"
    elif args.instruction_variant == "query_source_explicit":
        suffix = (
            "Answer only the queried character's believed location. "
            "Do not answer the actual location or another character's belief.\nAnswer:"
        )
    elif args.instruction_variant in {"query_source_named", "query_source_choices"}:
        suffix = None
    else:
        suffix = "Queried character's believed location only.\nAnswer:"

    source_path = Path(args.input)
    output_path = Path(args.output)
    if sha256(source_path) != args.expected_input_sha256:
        raise ValueError("frozen generation-bridge source hash mismatch")
    if "paper" in output_path.parts:
        raise ValueError("generation bridge must remain outside manuscript directories")
    with source_path.open(encoding="utf-8", newline="") as handle:
        source = list(csv.DictReader(handle))
    if len(source) != 720 or len({row["stimulus_id"] for row in source}) != 720:
        raise ValueError("generation bridge requires 720 unique frozen rows")
    if args.max_items is not None:
        source = source[: args.max_items]

    rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output_path.is_file() and output_path.stat().st_size:
        with output_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        completed = {row["stimulus_id"] for row in rows}

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    load_kwargs = {
        "dtype": dtype,
        "local_files_only": True,
    }
    if args.cpu_only:
        load_kwargs["device_map"] = "cpu"
    else:
        load_kwargs.update(
            {
                "device_map": "auto",
                "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory},
                "offload_folder": args.offload_folder,
            }
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    device = model.get_input_embeddings().weight.device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    started = time.monotonic()
    newly = 0
    pending = [row for row in source if row["stimulus_id"] not in completed]
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        prompts = []
        instructions = []
        for row in batch:
            stripped = row["prompt"].rstrip()
            if not stripped.endswith("Answer:"):
                raise ValueError("frozen prompt does not end in Answer:")
            if args.instruction_variant == "query_source_named":
                queried = row["agent_queried"]
                other = row["agent_other"]
                obj = row["object_name"]
                row_suffix = (
                    f"The queried character is {queried}. Return only the location "
                    f"that {queried} believes the {obj} is in. Ignore the actual "
                    f"location and {other}'s belief. Do not explain.\nAnswer:"
                )
            elif args.instruction_variant in {
                "query_source_choices",
                "query_source_option_labels",
                "query_source_typed_choices",
                "query_source_typed_neutral",
                "query_source_typed_fixed",
                "query_source_typed_epistemic",
            }:
                candidates = json.loads(row["candidate_answers_json"])
                if args.instruction_variant == "query_source_typed_fixed":
                    choice_kinds = list(KINDS)
                else:
                    choice_kinds = sorted(
                        KINDS,
                        key=lambda kind: hashlib.sha256(
                            f"{row['stimulus_id']}::{kind}".encode()
                        ).hexdigest(),
                    )
                choices = [candidates[kind] for kind in choice_kinds]
                if args.instruction_variant == "query_source_option_labels":
                    labels = ["A", "B", "C", "D"]
                    option_text = "; ".join(
                        f"{label}={choice}" for label, choice in zip(labels, choices)
                    )
                    row_suffix = (
                        "Choose exactly one option for the queried character's "
                        "believed location: "
                        + option_text
                        + ". Output only its letter (A, B, C, or D).\nAnswer:"
                    )
                elif args.instruction_variant in {
                    "query_source_typed_choices",
                    "query_source_typed_neutral",
                    "query_source_typed_fixed",
                    "query_source_typed_epistemic",
                }:
                    typed = {
                        "queried_belief": "BELIEF",
                        "reality": "ACTUAL",
                        "other_agent": "OTHER",
                        "object_distractor": "DISTRACTOR",
                    }
                    option_text = "; ".join(
                        f"{typed[kind]}={candidates[kind]}" for kind in choice_kinds
                    )
                    if args.instruction_variant == "query_source_typed_choices":
                        prefix = (
                            "Select the BELIEF option: it is the location the queried "
                            "character believes the object is in. "
                        )
                    elif args.instruction_variant == "query_source_typed_epistemic":
                        prefix = (
                            "Answer from the queried character's information state, "
                            "not from omniscient reality. "
                        )
                    else:
                        prefix = "Choose exactly one option to answer the question. "
                    row_suffix = prefix + "Options: " + option_text + ". Output only the selected location.\nAnswer:"
                else:
                    row_suffix = (
                        "Choose exactly one location from these four candidates: "
                        + "; ".join(choices)
                        + ". Return the location believed by the queried character, "
                        "not the actual location or another character's belief. "
                        "Output only the location.\nAnswer:"
                    )
            else:
                row_suffix = suffix
            instructions.append(row_suffix)
            prompts.append(
                stripped[: -len("Answer:")].rstrip() + "\n" + row_suffix
            )
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for index, row in enumerate(batch):
            suffix_ids = generated[index, input_ids.shape[1] :]
            text = tokenizer.decode(suffix_ids, skip_special_tokens=True)
            candidates = json.loads(row["candidate_answers_json"])
            if set(candidates) != set(KINDS) or len(set(candidates.values())) != 4:
                raise ValueError(f"malformed candidates: {row['stimulus_id']}")
            mapped_kind, mapping_status = map_generation(text, candidates)
            if args.instruction_variant == "query_source_option_labels":
                label = first_answer_segment(text).strip().upper().rstrip(".:)")
                choice_kinds = sorted(
                    KINDS,
                    key=lambda kind: hashlib.sha256(
                        f"{row['stimulus_id']}::{kind}".encode()
                    ).hexdigest(),
                )
                if label in {"A", "B", "C", "D"}:
                    mapped_kind = choice_kinds[ord(label) - ord("A")]
                    mapping_status = "mapped_option_label"
            elif args.instruction_variant in {
                "query_source_typed_choices",
                "query_source_typed_neutral",
                "query_source_typed_fixed",
                "query_source_typed_epistemic",
            }:
                normalized = normalize_text(first_answer_segment(text))
                candidates = json.loads(row["candidate_answers_json"])
                typed_labels = {
                    "belief": "queried_belief",
                    "actual": "reality",
                    "other": "other_agent",
                    "distractor": "object_distractor",
                }
                if normalized in typed_labels:
                    mapped_kind = typed_labels[normalized]
                    mapping_status = "mapped_typed_label"
                matched = [
                    kind
                    for kind in KINDS
                    if re.search(
                        rf"(?<!\w){re.escape(normalize_text(candidates[kind]))}(?!\w)",
                        normalized,
                    )
                ]
                if mapping_status != "mapped_typed_label" and len(matched) == 1:
                    mapped_kind = matched[0]
                    mapping_status = "mapped_typed_choice"
            record = dict(row)
            record.update(
                {
                    "generation_prompt_sha256": hashlib.sha256(prompts[index].encode()).hexdigest(),
                    "generation_instruction": instructions[index],
                    "generation_instruction_variant": args.instruction_variant,
                    "generation_text": text,
                    "generation_answer_segment": first_answer_segment(text),
                    "generation_normalized": normalize_text(text),
                    "generation_token_ids_json": json.dumps(suffix_ids.tolist()),
                    "generation_token_count": len(suffix_ids),
                    "generation_mapped_source_kind": mapped_kind,
                    "generation_mapping_status": mapping_status,
                    "generation_do_sample": False,
                    "generation_num_beams": args.num_beams,
                    "generation_max_new_tokens": args.max_new_tokens,
                    "generation_model": str(args.model),
                    "generation_source_sha256": args.expected_input_sha256,
                    "generation_dtype": args.dtype,
                    "generation_batch_size": args.batch_size,
                }
            )
            rows.append(record)
            newly += 1
        if newly % args.checkpoint_every == 0 or start + len(batch) == len(pending):
            write_rows(output_path, rows)
            print(
                json.dumps(
                    {
                        "rows": len(rows),
                        "newly": newly,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    write_rows(output_path, rows)
    print(
        json.dumps(
            {
                "decision": "typed_generation_bridge_scoring_complete",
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
