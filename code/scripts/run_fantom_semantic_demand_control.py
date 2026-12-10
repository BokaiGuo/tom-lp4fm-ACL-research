#!/usr/bin/env python3
"""Score matched FANToM fact, access, and answerability verification claims."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from scripts.run_fantom_source_consistency import (
        binary_label_logprobs,
        prompt_hash,
        rotated_prompt,
        write_csv,
    )
except ModuleNotFoundError:
    from run_fantom_source_consistency import (
        binary_label_logprobs,
        prompt_hash,
        rotated_prompt,
        write_csv,
    )


SYSTEM = "Judge the claim using only the conversation. Reply with A or B only."


def target_label(row: dict[str, Any], field: str) -> str:
    matches = [qa for qa in row[field] if qa["person"] == row["joining_speaker"]]
    if len(matches) != 1:
        raise ValueError(f"{row['set_id']}: expected one {field} target label")
    return matches[0]["label"]


def polarity_task(
    *, family: str, person: str, context: str, statement: str, truth: bool
) -> dict[str, Any]:
    return {
        "task_family": family,
        "person": person,
        "claim_truth": truth,
        "claim": statement,
        "correct_semantic_value": "Yes" if truth else "No",
        "wrong_semantic_value": "No" if truth else "Yes",
        "prompt_preamble": (
            f"Conversation:\n{context}\n\nTarget character: {person}\n"
            f"Claim: {statement}\n"
            "Question: Is the claim consistent with the conversation?"
        ),
    }


def semantic_claim_rows(row: dict[str, Any], context_type: str) -> Iterable[dict[str, Any]]:
    context = row[f"{context_type}_context"].strip()
    person = row["joining_speaker"]
    question = row["fact"]["question"]

    fact = row["fact"]
    for truth, answer in ((True, fact["correct_answer"]), (False, fact["wrong_answer"])):
        yield polarity_task(
            family="fact_claim",
            person=person,
            context=context,
            statement=f"The correct answer to {question!r} is {answer!r}",
            truth=truth,
        )

    access_gold = target_label(row, "info_accessibility") == "yes"
    for truth, has_access in ((True, access_gold), (False, not access_gold)):
        polarity = "had" if has_access else "did not have"
        yield polarity_task(
            family="access_claim",
            person=person,
            context=context,
            statement=(
                f"{person} {polarity} access to the information needed to answer "
                f"the question {question!r}"
            ),
            truth=truth,
        )

    answer_gold = target_label(row, "answerability") == "yes"
    for truth, knows in ((True, answer_gold), (False, not answer_gold)):
        polarity = "knew" if knows else "did not know"
        yield polarity_task(
            family="answerability_claim",
            person=person,
            context=context,
            statement=(
                f"{person} {polarity} the precise correct answer to the question "
                f"{question!r}"
            ),
            truth=truth,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", choices=("short", "full"), default="full")
    parser.add_argument("--max-sets", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=60)
    parser.add_argument("--gpu-memory", default="13GiB")
    parser.add_argument("--cpu-memory", default="20GiB")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--evidence-tier", choices=("smoke", "partial", "final"), default="partial")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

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
        for task in semantic_claim_rows(source, args.context):
            truth_label = "true" if task["claim_truth"] else "false"
            for correct_is_a in (True, False):
                rotation = "correct_is_A" if correct_is_a else "correct_is_B"
                score_id = f"{source['set_id']}::{task['task_family']}::{truth_label}::{args.context}::{rotation}"
                if score_id in completed:
                    continue
                plain_prompt, correct_label, _ = rotated_prompt(task, correct_is_a)
                chat_prompt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": plain_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                pending.append((source, task, correct_is_a, score_id, chat_prompt, correct_label))

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        scores = binary_label_logprobs(model, tokenizer, [x[4] for x in batch])
        for index, (source, task, correct_is_a, score_id, prompt, correct_label) in enumerate(batch):
            a_score, b_score = scores[index]
            wrong_label = "B" if correct_label == "A" else "A"
            by_label = {"A": a_score, "B": b_score}
            rows.append({
                "score_id": score_id,
                "set_id": source["set_id"],
                "part_id": source["part_id"],
                "conv_id": source["conv_id"],
                "first_order_accessibility": source["first_order_accessibility"],
                "context_type": args.context,
                "task_family": task["task_family"],
                "person": task["person"],
                "claim_truth": "true" if task["claim_truth"] else "false",
                "claim": task["claim"],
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
                "prompt_sha256": prompt_hash(prompt),
                "model": args.model,
                "precision": "8bit" if args.load_in_8bit else "float16_with_auto_offload",
                "score_type": "same_distribution_next_token_logprob",
            })
        if len(rows) % args.checkpoint_every < len(batch):
            write_csv(output, rows)
            print(json.dumps({"scored_rows": len(rows), "pending_rows": len(pending)}), flush=True)

    write_csv(output, rows)
    print(json.dumps({
        "decision": "fantom_semantic_demand_scoring_complete",
        "n_sets_requested": len(manifest),
        "n_score_rows": len(rows),
        "expected_complete_rows": 12 * len(manifest),
        "output": str(output),
        "evidence_tier": "smoke" if args.max_sets is not None else args.evidence_tier,
    }, indent=2))


if __name__ == "__main__":
    main()

