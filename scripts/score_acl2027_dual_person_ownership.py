#!/usr/bin/env python3
"""Greedy free-response scoring for the dual-person ownership experiment.

This runner never loads gold labels and never supplies a candidate menu. It
generates one answer per prompt, maps only the first nonempty line, preserves
unmapped/ambiguous/empty/truncated states, and checkpoints resumable JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import torch


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def model_prefix(tokenizer, prompt: str, disable_thinking: bool = False) -> str:
    if tokenizer.chat_template:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if disable_thinking:
            kwargs["enable_thinking"] = False
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            **kwargs)
        if disable_thinking and not rendered.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("thinking-off template did not render an empty think block")
        return rendered
    if disable_thinking:
        raise ValueError("disable-thinking requested for a tokenizer without a chat template")
    return prompt.rstrip() + "\n"


def validate_generation_policy(model_id: str, tokenizer, disable_thinking: bool) -> None:
    """Require Qwen3's answer-position setting before any expensive scoring."""
    if (model_id.lower().startswith("qwen3") and tokenizer.chat_template
            and not disable_thinking):
        raise ValueError("Qwen3 native chat-template scoring requires --disable-thinking; "
                         "default decoding can spend the generation budget inside <think>")


def validate_scored_generation_policy(scores: list[dict[str, Any]]) -> None:
    for row in scores:
        identity = row.get("run_identity", {})
        model_id = str(identity.get("model_id", "")).lower()
        if (model_id.startswith("qwen3") and identity.get("chat_template_sha256")
                and not identity.get("disable_thinking", False)):
            raise ValueError(f"unsafe Qwen3 score file: thinking-off template required ({row.get('row_id')})")



def audit_tokenizer(tokenizer, prompts: list[dict[str, Any]], max_new_tokens: int,
                    disable_thinking: bool = False) -> dict[str, Any]:
    prompt_lengths: list[int] = []
    alias_token_lengths: dict[str, int] = {}
    lengths_by_id: dict[str, int] = {}
    prompts_by_id = {row["row_id"]: row for row in prompts}
    for row in prompts:
        prefix = model_prefix(tokenizer, row["prompt"], disable_thinking)
        ids = tokenizer(prefix, add_special_tokens=False).input_ids
        prompt_lengths.append(len(ids))
        lengths_by_id[row["row_id"]] = len(ids)
        aliases = row.get("answer_aliases")
        if not aliases or len(set(aliases)) != len(aliases):
            raise ValueError(f"answer mapping aliases missing or duplicated: {row['row_id']}")
        if "Answer with exactly one state label from" in row["prompt"]:
            raise ValueError(f"visible candidate menu found: {row['row_id']}")
        for alias in aliases:
            alias_token_lengths[alias] = len(tokenizer(alias, add_special_tokens=False).input_ids)
    if not prompt_lengths:
        raise ValueError("empty prompt set")
    record_token_lengths = {
        record: len(tokenizer(record, add_special_tokens=False).input_ids)
        for record in ("r1", "r2")
    }
    if record_token_lengths["r1"] != record_token_lengths["r2"]:
        raise ValueError(f"stale record identifiers have unequal token widths: {record_token_lengths}")
    paired_rows = 0
    for row in prompts:
        if row["world"] != "X":
            continue
        y_id = row["row_id"].replace("|X|", "|Y|")
        if y_id not in prompts_by_id:
            raise ValueError(f"missing Y partner for {row['row_id']}")
        y_row = prompts_by_id[y_id]
        normalize = lambda value: re.sub(r"\br[12]\b", "rSTALE", value)
        tracking_stages = {
            "information_tracking", "tracking_label_order", "source_selection",
            "source_selection_correct_ledger", "source_selection_irrelevant_groups",
            "record_to_location", "joint_answer",
        }
        if row.get("stage") in tracking_stages:
            raise ValueError("retired tracking v1: use acl2027_perspective_cross.py")
        elif normalize(row["prompt"]) != normalize(y_row["prompt"]):
            raise ValueError(f"non-ownership text differs across X/Y: {row['row_id']}")
        if lengths_by_id[row["row_id"]] != lengths_by_id[y_id]:
            raise ValueError(f"tokenized X/Y prompts have unequal length: {row['row_id']}")
        paired_rows += 1
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return {
        "rows_checked": len(prompts),
        "visible_answer_menu": False,
        "prompt_token_range": [min(prompt_lengths), max(prompt_lengths)],
        "answer_alias_token_lengths": alias_token_lengths,
        "stale_record_token_lengths": record_token_lengths,
        "xy_pairs_checked": paired_rows,
        "xy_nonownership_layout_equal": True,
        "xy_token_lengths_equal": True,
        "max_new_tokens": max_new_tokens,
        "chat_template_used": bool(tokenizer.chat_template),
        "thinking_disabled": disable_thinking,
        "chat_template_sha256": (hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
                                  if tokenizer.chat_template else None),
    }


def map_first_line(text: str, aliases: list[str], truncated: bool) -> dict[str, Any]:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        status, prediction = "empty", None
    else:
        found = []
        for alias in aliases:
            pattern = rf"(?<!\w){re.escape(alias)}(?!\w)"
            if re.search(pattern, first_line, flags=re.IGNORECASE):
                found.append(alias)
        if len(found) == 1:
            status, prediction = "mapped", found[0]
        elif len(found) > 1:
            status, prediction = "ambiguous", None
        else:
            status, prediction = "unmapped", None
    return {"first_nonempty_line": first_line, "prediction": prediction,
            "mapping_status": status, "truncated": truncated,
            "answer_complete_on_first_line": status == "mapped"}


def score_batch(model, tokenizer, device, rows: list[dict[str, Any]],
                max_new_tokens: int, disable_thinking: bool = False) -> list[dict[str, Any]]:
    prefixes = [model_prefix(tokenizer, row["prompt"], disable_thinking) for row in rows]
    encoded = tokenizer(prefixes, return_tensors="pt", padding=True,
                        add_special_tokens=False)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded, do_sample=False, num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    results = []
    for row, sequence in zip(rows, generated, strict=True):
        continuation = sequence[prompt_width:]
        token_ids = continuation.tolist()
        ended = bool(token_ids and tokenizer.eos_token_id is not None
                     and token_ids[-1] == tokenizer.eos_token_id)
        # A sequence that consumes the full budget without EOS is marked
        # truncated; this prevents a partially generated answer from scoring.
        truncated = len(token_ids) >= max_new_tokens and not ended
        text = tokenizer.decode(continuation, skip_special_tokens=True)
        mapped = map_first_line(text, row["answer_aliases"], truncated)
        results.append({"row_id": row["row_id"], "generated_text": text,
                        "generated_tokens": len(token_ids), **mapped})
    del generated, encoded
    return results


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                      for row in rows), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-prompts", type=int, default=0,
                        help="score only the first N rows after auditing the complete prompt set")
    parser.add_argument("--exclude-stages", nargs="*", default=[],
                        help="exclude diagnostic stage names after the complete tokenizer audit")
    parser.add_argument("--disable-thinking", action="store_true",
                        help="render the native empty-think Qwen chat-template prefix")
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    model_dir = args.model.expanduser().resolve()
    prompt_path = args.run_dir / "prompts.jsonl"
    if not model_dir.is_dir() or not prompt_path.is_file():
        parser.error("model directory and prompts.jsonl must exist")
    prompts = read_jsonl(prompt_path)
    prompt_ids = [row["row_id"] for row in prompts]
    if not prompts or len(set(prompt_ids)) != len(prompts):
        raise ValueError("prompt set is empty or has duplicate IDs")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch-size and max-new-tokens must be positive")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    validate_generation_policy(args.model_id, tokenizer, args.disable_thinking)
    audit = audit_tokenizer(tokenizer, prompts, args.max_new_tokens, args.disable_thinking)
    audit_path = args.output.with_suffix(args.output.suffix + ".tokenizer_audit.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    if args.audit_only:
        print(json.dumps({"status": "tokenizer_audit_pass_no_weights_loaded",
                          "audit": str(audit_path), **audit}, indent=2))
        return

    if args.exclude_stages:
        prompts = [row for row in prompts if row.get("stage") not in set(args.exclude_stages)]
        if not prompts:
            raise ValueError("stage filter removed every scoring prompt")
    if args.max_prompts < 0:
        parser.error("max-prompts must be nonnegative")
    if args.max_prompts:
        prompts = prompts[:args.max_prompts]

    model_files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    if not any(path.suffix in {".safetensors", ".bin"} for path in model_files):
        raise ValueError("no local model weights found")
    identity = {
        "model_id": args.model_id, "prompt_sha256": digest(prompt_path),
        "scored_row_ids_sha256": hashlib.sha256("\n".join(
            row["row_id"] for row in prompts).encode()).hexdigest(),
        "row_count": len(prompts), "method": "greedy_free_response_first_line_mapping",
        "excluded_stages": sorted(set(args.exclude_stages)),
        "dtype": "bfloat16", "max_new_tokens": args.max_new_tokens,
        "chat_template_sha256": audit["chat_template_sha256"],
        "disable_thinking": args.disable_thinking,
        "model_file_sha256": {str(path.relative_to(model_dir)): digest(path)
                              for path in model_files},
    }
    output = args.output
    results: list[dict[str, Any]] = []
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"{output} exists; use --resume or choose a new path")
        results = read_jsonl(output)
        if any(row.get("run_identity") != identity for row in results):
            raise ValueError("resume output has a different run identity")
    done = {row["row_id"] for row in results}
    if len(done) != len(results) or not done.issubset(set(prompt_ids)):
        raise ValueError("resume rows contain duplicate or unknown IDs")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")

    torch.set_num_threads(4)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: args.gpu_memory, "cpu": args.cpu_memory},
        offload_folder=str(output.parent / (output.stem + "_offload")),
        low_cpu_mem_usage=True,
    ).eval()
    device = model.get_input_embeddings().weight.device
    if device.type == "meta":
        device = torch.device("cuda:0")
    started = time.monotonic()
    remaining = [row for row in prompts if row["row_id"] not in done]
    order = {row_id: i for i, row_id in enumerate(prompt_ids)}
    for start in range(0, len(remaining), args.batch_size):
        batch = remaining[start:start + args.batch_size]
        batch_results = score_batch(model, tokenizer, device, batch, args.max_new_tokens,
                                    args.disable_thinking)
        for result in batch_results:
            result["run_identity"] = identity
        results.extend(batch_results)
        if (start // args.batch_size + 1) % 6 == 0 or start + args.batch_size >= len(remaining):
            results.sort(key=lambda row: order[row["row_id"]])
            atomic_jsonl(output, results)
            print(f"scored {len(results)}/{len(prompts)} prompts", flush=True)
    print(json.dumps({"status": "exploratory_free_response_scoring_complete",
                      "model_id": args.model_id, "rows": len(results),
                      "elapsed_seconds": round(time.monotonic() - started, 1),
                      "scores_sha256": digest(output), "tokenizer_audit": str(audit_path)}, indent=2))


if __name__ == "__main__":
    main()
