#!/usr/bin/env python3
"""Generate option-free short answers from a frozen human-validated candidate key."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def user_prompt(row: dict[str, str]) -> str:
    return (
        row["context"].rstrip()
        + "\n\nQuestion: " + row["question"].strip()
        + "\nGive only a short answer. Do not explain and do not list alternatives."
    )


def render_prompt(tokenizer: Any, row: dict[str, str]) -> str:
    messages = [
        {"role": "system", "content": "Answer the user's question using only the supplied context."},
        {"role": "user", "content": user_prompt(row)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-key", required=True)
    parser.add_argument("--human-gate", required=True)
    parser.add_argument("--adjudication-decision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--panel-registry", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="14GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--dtype", choices=("bfloat16",), default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--secondary-samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    panel_path = Path(args.panel_registry)
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    if panel.get("decision") != "candidate_set_model_panel_frozen" or panel.get("scoring_authorized") is not True:
        raise PermissionError("frozen four-model panel is not scoring-authorized")
    entries = {entry["analysis_id"]: entry for entry in panel["models"]}
    if args.model_id not in entries:
        raise ValueError("model ID is absent from frozen panel")
    if Path(args.model).resolve() != Path(entries[args.model_id]["local_path"]).resolve():
        raise ValueError("model path differs from frozen panel")
    gate_path = Path(args.human_gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("decision") != "natural_candidate_human_validity_gate_pass" or not all(gate.get("gates", {}).values()):
        raise PermissionError("human candidate-validity gate has not passed")
    candidate_path = Path(args.candidate_key)
    adjudication_path = Path(args.adjudication_decision)
    adjudication = json.loads(adjudication_path.read_text(encoding="utf-8"))
    if (
        adjudication.get("decision") != "natural_candidate_adjudication_pass"
        or adjudication.get("model_scoring_authorized") is not True
        or adjudication.get("adjudicated_candidates_sha256") != sha256(candidate_path)
    ):
        raise PermissionError("third-human candidate adjudication has not passed for this candidate key")
    source = read_csv(candidate_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    kwargs: dict[str, Any] = {
        "device_map": "auto", "local_files_only": True,
        "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory},
        "offload_folder": args.offload_folder,
    }
    kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()
    device = model.get_input_embeddings().weight.device
    output_path = Path(args.output)
    output_rows: list[dict[str, Any]] = []
    completed: set[str] = set()
    if args.resume and output_path.is_file() and output_path.stat().st_size:
        output_rows = read_csv(output_path)
        completed = {row["generation_id"] for row in output_rows}
    started = time.monotonic()
    for item_index, row in enumerate(source):
        rendered = render_prompt(tokenizer, row)
        encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        decodings = [("greedy", False, 0.0, args.seed)] + [
            (f"sample_{index}", True, args.temperature, args.seed + item_index * 100 + index + 1)
            for index in range(args.secondary_samples)
        ]
        for decoding_id, do_sample, temperature, seed in decodings:
            generation_id = f"{args.model_id}::{row['dataset']}::{row['item_id']}::{decoding_id}"
            if generation_id in completed:
                continue
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            generate_kwargs: dict[str, Any] = {
                "input_ids": input_ids, "attention_mask": attention,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if do_sample:
                generate_kwargs["temperature"] = temperature
            with torch.inference_mode():
                generated = model.generate(**generate_kwargs)
            new_ids = generated[0, input_ids.shape[1] :]
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            output_rows.append({
                "generation_id": generation_id,
                "item_id": row["item_id"], "dataset": row["dataset"], "cluster_id": row["cluster_id"],
                "model_id": args.model_id, "decoding_id": decoding_id,
                "generation_text": text,
                "generation_token_ids_json": json.dumps(new_ids.tolist()),
                "do_sample": do_sample, "temperature": temperature, "seed": seed,
                "max_new_tokens": args.max_new_tokens,
                "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "candidate_key_sha256": sha256(candidate_path),
                "human_gate_sha256": sha256(gate_path),
                "adjudication_decision_sha256": sha256(adjudication_path),
                "panel_registry_sha256": sha256(panel_path),
                "model_precision": args.dtype,
            })
        if (item_index + 1) % args.checkpoint_every == 0:
            write_csv(output_path, output_rows)
            print(json.dumps({"completed_items": item_index + 1, "total_items": len(source), "rows": len(output_rows), "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    write_csv(output_path, output_rows)
    print(json.dumps({"decision": "option_free_generation_complete", "n_rows": len(output_rows), "output_sha256": sha256(output_path)}, indent=2))


if __name__ == "__main__":
    main()
