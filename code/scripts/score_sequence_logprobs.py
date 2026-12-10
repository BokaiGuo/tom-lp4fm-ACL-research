#!/usr/bin/env python3
"""Score complete equal-length answer sequences for multi-token robustness."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


KINDS = ("queried_belief", "reality", "other_agent", "object_distractor")
TOKENIZATION_CONTRACT = "joint_prompt_space_candidate_suffix_v2"
ANSWER_COUNT_FIELDS = (
    ("belief_answer", "belief_answer_token_count"),
    ("reality_answer", "reality_answer_token_count"),
    ("foil_answer", "foil_answer_token_count"),
    ("other_agent_answer", "other_agent_answer_token_count"),
    ("distractor_answer", "distractor_answer_token_count"),
    ("instruction_target_answer", "instruction_target_answer_token_count"),
)


def joint_candidate_ids(tokenizer, prompt: str, candidate: str) -> tuple[list[int], list[int]]:
    """Tokenize the actual prompt+continuation boundary.

    Encoding ``prompt`` and ``" " + candidate`` separately is not equivalent
    for every tokenizer (notably Phi SentencePiece, which emits a standalone
    whitespace token for the isolated suffix).  The prompt tokenization must be
    an exact prefix of the joint string; otherwise the continuation likelihood
    is not well-defined under this simple suffix contract and we fail closed.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    joint_ids = tokenizer.encode(prompt + " " + candidate, add_special_tokens=False)
    if joint_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("candidate boundary retokenizes the frozen prompt")
    answer_ids = joint_ids[len(prompt_ids) :]
    if not answer_ids:
        raise ValueError("joint candidate continuation is empty")
    return prompt_ids, answer_ids


def reconciled_token_count_metadata(
    row: dict,
    candidates: dict[str, str],
    answer_ids: dict[str, list[int]],
) -> dict:
    """Return actual joint-boundary counts while preserving manifest metadata.

    Older manifests counted isolated suffixes.  For SentencePiece tokenizers
    this can include a whitespace token that does not occur after the prompt.
    Score outputs therefore expose actual continuation counts under the active
    contract and retain the input counts under explicit ``source_*`` fields.
    """
    actual_counts = {kind: len(ids) for kind, ids in answer_ids.items()}
    if set(actual_counts) != set(candidates):
        raise ValueError("candidate texts and token ids have different source kinds")
    unique_counts = set(actual_counts.values())
    if len(unique_counts) != 1:
        raise ValueError("candidate token counts must be matched within a row")
    update: dict = {
        "candidate_sequence_token_counts_json": json.dumps(
            actual_counts, sort_keys=True
        ),
        "scored_candidate_token_count": next(iter(unique_counts)),
    }
    if "candidate_sequence_token_counts_json" in row:
        update["source_candidate_sequence_token_counts_json"] = row[
            "candidate_sequence_token_counts_json"
        ]

    source_counts = {
        count_field: row[count_field]
        for _, count_field in ANSWER_COUNT_FIELDS
        if count_field in row
    }
    if source_counts:
        update["source_answer_token_counts_json"] = json.dumps(
            source_counts, sort_keys=True
        )

    counts_by_text: dict[str, set[int]] = {}
    for kind, text in candidates.items():
        counts_by_text.setdefault(str(text), set()).add(actual_counts[kind])
    for answer_field, count_field in ANSWER_COUNT_FIELDS:
        answer = str(row.get(answer_field, ""))
        possible = counts_by_text.get(answer, set())
        if len(possible) == 1:
            update[count_field] = next(iter(possible))
    return update


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def validate_resume_rows(
    rows: list[dict[str, str]],
    source_by_id: dict[str, dict],
    args: argparse.Namespace,
) -> None:
    if not args.expected_input_sha256:
        raise ValueError("resume requires --expected-input-sha256")
    seen: set[str] = set()
    for row in rows:
        stimulus_id = row.get("stimulus_id", "")
        if not stimulus_id or stimulus_id in seen:
            raise ValueError(f"duplicate/blank resume stimulus_id: {stimulus_id!r}")
        seen.add(stimulus_id)
        if stimulus_id not in source_by_id:
            raise ValueError(f"resume row absent from frozen source: {stimulus_id}")
        source = source_by_id[stimulus_id]
        required = {
            "scoring_tokenization_contract": TOKENIZATION_CONTRACT,
            "scoring_dtype": args.dtype,
            "scoring_manifest_sha256": args.expected_input_sha256,
            "model": str(args.model),
            "evaluation_prompt_sha256": hashlib.sha256(
                source["prompt"].encode("utf-8")
            ).hexdigest(),
            "candidate_answers_json": source["candidate_answers_json"],
        }
        for field, expected in required.items():
            if row.get(field) != expected:
                raise ValueError(
                    f"resume contract mismatch for {stimulus_id}: "
                    f"{field}={row.get(field)!r}, expected {expected!r}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expected-input-sha256")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--gpu-memory", default="6GiB")
    parser.add_argument("--cpu-memory", default="48GiB")
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--row-batch-size", type=int, default=1)
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    input_path = Path(args.input)
    if args.expected_input_sha256:
        actual = hashlib.sha256(input_path.read_bytes()).hexdigest()
        if actual != args.expected_input_sha256:
            raise ValueError("frozen sequence-scoring manifest hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, use_fast=True, local_files_only=True
    )
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map="auto", local_files_only=True,
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
        offload_folder=args.offload_folder)
    model.eval()
    device = next(model.parameters()).device
    with input_path.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if args.max_items is not None:
        source = source[:args.max_items]
    output = Path(args.output)
    rows: list[dict] = []
    completed = set()
    if args.resume and output.is_file() and output.stat().st_size:
        with output.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        source_by_id = {row["stimulus_id"]: row for row in source}
        if len(source_by_id) != len(source):
            raise ValueError("frozen source has duplicate stimulus IDs")
        validate_resume_rows(rows, source_by_id, args)
        completed = {row["stimulus_id"] for row in rows}

    pending = [row for row in source if row["stimulus_id"] not in completed]
    newly = 0
    for start in range(0, len(pending), args.row_batch_size):
        batch = pending[start:start + args.row_batch_size]
        batch_answer_ids = []
        batch_candidates = []
        sequences = []
        candidate_token_count = None
        for row in batch:
            candidates = json.loads(row["candidate_answers_json"])
            prompt_ids = None
            answer_ids = {}
            for kind in KINDS:
                row_prompt_ids, row_answer_ids = joint_candidate_ids(
                    tokenizer, row["prompt"], candidates[kind]
                )
                if prompt_ids is None:
                    prompt_ids = row_prompt_ids
                elif prompt_ids != row_prompt_ids:
                    raise AssertionError("prompt encoding changed across candidates")
                answer_ids[kind] = row_answer_ids
            row_counts = {len(ids) for ids in answer_ids.values()}
            if len(row_counts) != 1:
                raise ValueError(f"non-matched candidate lengths: {row['stimulus_id']} {answer_ids}")
            row_candidate_token_count = next(iter(row_counts))
            if candidate_token_count is None:
                candidate_token_count = row_candidate_token_count
            elif candidate_token_count != row_candidate_token_count:
                raise ValueError("candidate length differs within scoring batch")
            assert prompt_ids is not None
            batch_answer_ids.append(answer_ids)
            batch_candidates.append(candidates)
            sequences.extend(prompt_ids + answer_ids[kind] for kind in KINDS)
        max_len = max(map(len, sequences))
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        padded = [[pad_id] * (max_len - len(sequence)) + sequence for sequence in sequences]
        masks = [[0] * (max_len - len(sequence)) + [1] * len(sequence) for sequence in sequences]
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.no_grad():
            logits_to_keep = candidate_token_count + 1
            logits = model(input_ids=input_ids, attention_mask=attention_mask,
                           logits_to_keep=logits_to_keep).logits
            if logits.shape[1] != logits_to_keep:
                raise RuntimeError(f"model did not honor logits_to_keep: {tuple(logits.shape)}")
            log_probs = torch.log_softmax(
                logits[:, :candidate_token_count, :].float(), dim=-1
            )
        for row_index, row in enumerate(batch):
            scores = {}; token_scores = {}
            answer_ids = batch_answer_ids[row_index]
            candidates = batch_candidates[row_index]
            for kind_index, kind in enumerate(KINDS):
                sequence_index = row_index * len(KINDS) + kind_index
                pieces = [float(log_probs[sequence_index, pos, token_id].item())
                          for pos, token_id in enumerate(answer_ids[kind])]
                scores[kind] = sum(pieces); token_scores[kind] = pieces
            competitors = {kind: scores[kind] for kind in KINDS if kind != "queried_belief"}
            winner = max(scores, key=scores.get)
            record = dict(row)
            record.update({
                "model": args.model, "belief_logprob": scores["queried_belief"],
                "evaluation_prompt_sha256": hashlib.sha256(
                    row["prompt"].encode("utf-8")
                ).hexdigest(),
                "actual_prompt_token_count": len(
                    tokenizer.encode(row["prompt"], add_special_tokens=False)
                ),
                "reality_logprob": scores["reality"], "other_agent_logprob": scores["other_agent"],
                "object_distractor_logprob": scores["object_distractor"],
                "candidate_sequence_logprobs_json": json.dumps(scores, sort_keys=True),
                "candidate_token_logprobs_json": json.dumps(token_scores, sort_keys=True),
                "candidate_token_ids_json": json.dumps(answer_ids, sort_keys=True),
                "binding_margin": scores["queried_belief"] - max(competitors.values()),
                "predicted_source_kind": winner, "correct_binding_argmax": int(winner == "queried_belief"),
                "sequence_score_type": "summed_autoregressive_logprob",
                "scoring_tokenization_contract": TOKENIZATION_CONTRACT,
                "scoring_dtype": args.dtype,
                "scoring_manifest_sha256": args.expected_input_sha256 or "unlocked_legacy_run",
            })
            record.update(
                reconciled_token_count_metadata(row, candidates, answer_ids)
            )
            rows.append(record); newly += 1
        if newly % args.checkpoint_every < len(batch):
            write_rows(output, rows)
    write_rows(output, rows)
    print(json.dumps({"n_rows": len(rows), "newly_scored": newly, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
