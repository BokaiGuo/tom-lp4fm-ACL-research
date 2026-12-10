#!/usr/bin/env python3
"""Score FANToM belief choices and per-character source accessibility.

Each semantic decision is presented twice with the A/B positions swapped.  The
primary semantic margin is the mean correct-minus-incorrect label logprob over
the two rotations, preventing a fixed A/B preference from deciding the result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM = "Select the better answer using only the conversation. Reply with A or B only."


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def task_rows(
    row: dict[str, Any], context_type: str, task_families: set[str]
) -> Iterable[dict[str, Any]]:
    context = row[f"{context_type}_context"].strip()
    if "belief" in task_families:
        belief = row["belief"]
        yield {
            "task_family": "belief",
            "person": "",
            "question": belief["question"],
            "correct_semantic_value": belief["correct_answer"],
            "wrong_semantic_value": belief["wrong_answer"],
            "prompt_preamble": f"Conversation:\n{context}\n\nQuestion: {belief['question']}",
        }
    if "accessibility" in task_families:
        fact = row["fact"]
        information = f"{fact['question']} {fact['correct_answer']}"
        for qa in row["info_accessibility"]:
            if context_type == "short" and qa["label_raw"] == "no:long":
                continue
            yield {
                "task_family": "accessibility",
                "person": qa["person"],
                "question": qa["question"],
                "correct_semantic_value": qa["label"].title(),
                "wrong_semantic_value": "No" if qa["label"] == "yes" else "Yes",
                "prompt_preamble": (
                    f"Conversation:\n{context}\n\nInformation: {information}\n"
                    f"Question: {qa['question']}"
                ),
            }
    if "answerability" in task_families:
        fact = row["fact"]
        for qa in row["answerability"]:
            if context_type == "short" and qa["label_raw"] == "no:long":
                continue
            yield {
                "task_family": "answerability",
                "person": qa["person"],
                "question": qa["question"],
                "correct_semantic_value": qa["label"].title(),
                "wrong_semantic_value": "No" if qa["label"] == "yes" else "Yes",
                "prompt_preamble": (
                    f"Conversation:\n{context}\n\nTarget question: {fact['question']}\n"
                    f"Question: {qa['question']}"
                ),
            }


def rotated_prompt(task: dict[str, Any], correct_is_a: bool) -> tuple[str, str, str]:
    correct = task["correct_semantic_value"]
    wrong = task["wrong_semantic_value"]
    option_a, option_b = (correct, wrong) if correct_is_a else (wrong, correct)
    text = (
        f"{task['prompt_preamble']}\n\n"
        f"A. {option_a}\nB. {option_b}\n\nAnswer:"
    )
    return text, ("A" if correct_is_a else "B"), ("B" if correct_is_a else "A")


def continuation_ids(tokenizer: Any, prompt: str, candidate: str) -> tuple[list[int], list[int]]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    joint = tokenizer.encode(prompt + candidate, add_special_tokens=False)
    if joint[: len(prompt_ids)] != prompt_ids:
        raise ValueError("candidate changes prompt tokenization; add an explicit separator")
    candidate_ids = joint[len(prompt_ids) :]
    if not candidate_ids:
        raise ValueError(f"empty candidate tokenization for {candidate!r}")
    return prompt_ids, candidate_ids


def sequence_logprobs(
    model: Any,
    tokenizer: Any,
    prompts_and_candidates: list[tuple[str, str]],
    batch_size: int,
) -> list[tuple[float, list[float], int]]:
    encoded = [continuation_ids(tokenizer, prompt, candidate) for prompt, candidate in prompts_and_candidates]
    results: list[tuple[float, list[float], int]] = []
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        sequences = [prompt_ids + candidate_ids for prompt_ids, candidate_ids in batch]
        max_len = max(len(sequence) for sequence in sequences)
        max_candidate_len = max(len(candidate_ids) for _, candidate_ids in batch)
        input_ids = torch.full(
            (len(sequences), max_len), pad_id, dtype=torch.long, device=device
        )
        attention = torch.zeros_like(input_ids)
        for index, sequence in enumerate(sequences):
            # Left padding keeps every candidate at the end, allowing the model
            # to return only the logits that can score a continuation.  This is
            # essential for long FANToM conversations: materializing logits for
            # every prompt token wastes several GiB without changing the score.
            offset = max_len - len(sequence)
            input_ids[index, offset:] = torch.tensor(sequence, device=device)
            attention[index, offset:] = 1
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention,
                logits_to_keep=max_candidate_len + 1,
                use_cache=False,
            ).logits.float()
            log_probs = torch.log_softmax(logits, dim=-1)
        for index, (prompt_ids, candidate_ids) in enumerate(batch):
            pieces = [
                float(
                    log_probs[
                        index,
                        max_candidate_len - len(candidate_ids) + candidate_offset,
                        token_id,
                    ].item()
                )
                for candidate_offset, token_id in enumerate(candidate_ids)
            ]
            results.append((sum(pieces), pieces, len(candidate_ids)))
    return results


def binary_label_logprobs(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
) -> list[tuple[float, float]]:
    """Read A and B from the same next-token distribution for each prompt."""
    prompt_ids: list[list[int]] = []
    label_ids: list[tuple[int, int]] = []
    for prompt in prompts:
        ids_a, candidate_a = continuation_ids(tokenizer, prompt, "A")
        ids_b, candidate_b = continuation_ids(tokenizer, prompt, "B")
        if ids_a != ids_b:
            raise ValueError("A/B candidates produced different prompt tokenization")
        if len(candidate_a) != 1 or len(candidate_b) != 1:
            raise ValueError(
                f"A/B must each be one token, got {candidate_a!r} and {candidate_b!r}"
            )
        prompt_ids.append(ids_a)
        label_ids.append((candidate_a[0], candidate_b[0]))

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    max_len = max(map(len, prompt_ids))
    input_ids = torch.full(
        (len(prompt_ids), max_len), pad_id, dtype=torch.long, device=device
    )
    attention = torch.zeros_like(input_ids)
    for index, ids in enumerate(prompt_ids):
        input_ids[index, -len(ids) :] = torch.tensor(ids, device=device)
        attention[index, -len(ids) :] = 1
    with torch.inference_mode():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention,
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, 0, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)
    return [
        (float(log_probs[index, token_a]), float(log_probs[index, token_b]))
        for index, (token_a, token_b) in enumerate(label_ids)
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", choices=("short", "full"), default="short")
    parser.add_argument(
        "--tasks", default="belief,accessibility", help="belief,accessibility,answerability"
    )
    parser.add_argument("--max-sets", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--gpu-memory", default="13GiB")
    parser.add_argument("--cpu-memory", default="20GiB")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument(
        "--evidence-tier", choices=("smoke", "partial", "final"), default="partial"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    task_families = {value.strip() for value in args.tasks.split(",") if value.strip()}
    if not task_families or not task_families.issubset(
        {"belief", "accessibility", "answerability"}
    ):
        raise ValueError(f"invalid task families: {sorted(task_families)}")
    with Path(args.manifest).open(encoding="utf-8") as handle:
        manifest = [json.loads(line) for line in handle if line.strip()]
    if args.max_sets is not None:
        manifest = manifest[: args.max_sets]

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "local_files_only": True,
        "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory},
    }
    if args.load_in_8bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    output = Path(args.output)
    rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output.is_file() and output.stat().st_size:
        with output.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        completed = {row["score_id"] for row in rows}

    pending: list[tuple[dict[str, Any], dict[str, Any], bool, str, str, str]] = []
    for source in manifest:
        for task_index, task in enumerate(task_rows(source, args.context, task_families)):
            for correct_is_a in (True, False):
                rotation = "correct_is_A" if correct_is_a else "correct_is_B"
                score_id = (
                    f"{source['set_id']}::{task['task_family']}::{task['person']}::"
                    f"{args.context}::{rotation}"
                )
                if score_id in completed:
                    continue
                plain_prompt, correct_label, wrong_label = rotated_prompt(task, correct_is_a)
                chat_prompt = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": plain_prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                pending.append(
                    (source, task, correct_is_a, score_id, chat_prompt, correct_label)
                )

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        scores = binary_label_logprobs(
            model, tokenizer, [prompt for _, _, _, _, prompt, _ in batch]
        )
        for index, (source, task, correct_is_a, score_id, prompt, correct_label) in enumerate(batch):
            a_score, b_score = scores[index]
            a_tokens, b_tokens = [a_score], [b_score]
            a_n = b_n = 1
            wrong_label = "B" if correct_label == "A" else "A"
            by_label = {"A": a_score, "B": b_score}
            row = {
                "score_id": score_id,
                "set_id": source["set_id"],
                "part_id": source["part_id"],
                "conv_id": source["conv_id"],
                "first_order_accessibility": source["first_order_accessibility"],
                "context_type": args.context,
                "task_family": task["task_family"],
                "person": task["person"],
                "question": task["question"],
                "correct_semantic_value": task["correct_semantic_value"],
                "wrong_semantic_value": task["wrong_semantic_value"],
                "rotation_id": "correct_is_A" if correct_is_a else "correct_is_B",
                "correct_label": correct_label,
                "wrong_label": wrong_label,
                "a_logprob": a_score,
                "b_logprob": b_score,
                "correct_logprob": by_label[correct_label],
                "wrong_logprob": by_label[wrong_label],
                "semantic_margin": by_label[correct_label] - by_label[wrong_label],
                "rotation_correct": int(by_label[correct_label] > by_label[wrong_label]),
                "a_token_logprobs_json": json.dumps(a_tokens),
                "b_token_logprobs_json": json.dumps(b_tokens),
                "a_token_count": a_n,
                "b_token_count": b_n,
                "prompt_sha256": prompt_hash(prompt),
                "model": args.model,
                "precision": "8bit" if args.load_in_8bit else "float16_with_auto_offload",
                "score_type": "summed_autoregressive_logprob",
            }
            rows.append(row)
        if len(rows) % args.checkpoint_every < 2 * len(batch):
            write_csv(output, rows)
            print(json.dumps({"scored_rows": len(rows), "pending_rows": len(pending)}), flush=True)
    write_csv(output, rows)
    print(
        json.dumps(
            {
                "decision": "fantom_scoring_complete",
                "n_sets_requested": len(manifest),
                "n_score_rows": len(rows),
                "output": str(output),
                "evidence_tier": (
                    "smoke" if args.max_sets is not None else args.evidence_tier
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
