#!/usr/bin/env python3
"""Score variable-length natural candidates, including a newline terminator."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def answer_ids(tokenizer: Any, answer: str) -> list[int]:
    ids = tokenizer.encode(" " + answer + "\n", add_special_tokens=False)
    if not ids:
        raise ValueError("empty tokenized answer")
    return ids


def resume_rows(path, source, identity, resume):
    if not path.is_file() or not path.stat().st_size:
        return []
    if not resume:
        raise FileExistsError(f"{path} already contains scores; use --resume or a new output")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {row["score_id"]: row for row in source}
    if len(expected) != len(source) or len({row["score_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate score IDs in manifest or resume output")
    for row in rows:
        item = expected.get(row["score_id"])
        if item is None or any(row.get(key) != str(value)
                               for key, value in {**item, **identity}.items()):
            raise ValueError(f"Resume row differs from the current run: {row['score_id']}")
        roles = set(json.loads(item["candidate_roles_json"]))
        for field in ("primary_sequence_logprobs_json", "mean_token_logprobs_json",
                      "contextual_calibrated_logprobs_json"):
            scores = json.loads(row[field])
            if set(scores) != roles or not all(math.isfinite(value) for value in scores.values()):
                raise ValueError(f"Invalid resumed scores: {row['score_id']}/{field}")
    return rows


def score_batch(model: Any, tokenizer: Any, device: torch.device, rows: list[dict[str, Any]], prompt_field: str) -> list[dict[str, Any]]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    sequences: list[list[int]] = []
    metadata: list[tuple[int, str, list[int]]] = []
    for row_index, row in enumerate(rows):
        prompt_ids = tokenizer.encode(row[prompt_field], add_special_tokens=False)
        candidates = json.loads(row["candidate_answers_json"])
        for role, answer in candidates.items():
            ids = answer_ids(tokenizer, answer)
            sequences.append(prompt_ids + ids)
            metadata.append((row_index, role, ids))
    max_answer = max(len(ids) for _, _, ids in metadata)
    keep = max_answer + 1
    max_length = max(map(len, sequences))
    padded = [[pad_id] * (max_length - len(sequence)) + sequence for sequence in sequences]
    masks = [[0] * (max_length - len(sequence)) + [1] * len(sequence) for sequence in sequences]
    with torch.inference_mode():
        logits = model(
            input_ids=torch.tensor(padded, dtype=torch.long, device=device),
            attention_mask=torch.tensor(masks, dtype=torch.long, device=device),
            logits_to_keep=keep,
            use_cache=False,
        ).logits
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    output = [dict() for _ in rows]
    for sequence_index, (row_index, role, ids) in enumerate(metadata):
        start = keep - len(ids) - 1
        pieces = [float(log_probs[sequence_index, start + offset, token].item()) for offset, token in enumerate(ids)]
        output[row_index][role] = {
            "sum_with_terminator": sum(pieces),
            "mean_with_terminator": sum(pieces) / len(pieces),
            "token_logprobs": pieces,
            "token_count_with_terminator": len(pieces),
        }
    return output


def main() -> None:
    if __package__:
        from .build_natural_candidate_scoring_manifest import (
            adjudication_passed, build_rows, human_gate_passed, read_csv,
        )
    else:
        from build_natural_candidate_scoring_manifest import (
            adjudication_passed, build_rows, human_gate_passed, read_csv,
        )
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--manifest-decision", required=True, type=Path)
    parser.add_argument("--human-gate", required=True, type=Path)
    parser.add_argument("--adjudication-decision", required=True, type=Path)
    parser.add_argument("--adjudicated-candidates", required=True, type=Path)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True, help="Frozen panel analysis_id")
    parser.add_argument("--panel-registry", required=True)
    parser.add_argument("--offload-folder", required=True)
    parser.add_argument("--gpu-memory", default="14GiB")
    parser.add_argument("--cpu-memory", default="24GiB")
    parser.add_argument("--row-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dtype", choices=("bfloat16",), default="bfloat16")
    parser.add_argument("--evidence-tier", choices=("final",), default="final")
    args = parser.parse_args()
    panel_path = Path(args.panel_registry)
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    if panel.get("decision") != "candidate_set_model_panel_frozen" or panel.get("scoring_authorized") is not True:
        raise PermissionError("frozen four-model panel is not scoring-authorized")
    entries = {entry["analysis_id"]: entry for entry in panel["models"]}
    if args.model_id not in entries:
        raise ValueError("model ID is absent from frozen panel")
    expected_path = Path(entries[args.model_id]["local_path"]).resolve()
    if Path(args.model).resolve() != expected_path:
        raise ValueError("model path differs from frozen panel")
    source_path = Path(args.input)
    if sha256(source_path) != args.expected_input_sha256:
        raise ValueError("frozen natural candidate manifest hash mismatch")
    with source_path.open(encoding="utf-8") as handle:
        source = [json.loads(line) for line in handle if line.strip()]
    if not human_gate_passed(args.human_gate) or not adjudication_passed(
        args.adjudication_decision, args.adjudicated_candidates, args.human_gate
    ):
        raise PermissionError("Scoring requires the passed human audit and matching adjudication")
    expected_hashes = {
        "human_gate_sha256": sha256(args.human_gate),
        "adjudication_decision_sha256": sha256(args.adjudication_decision),
        "candidate_key_sha256": sha256(args.adjudicated_candidates),
    }
    decision = json.loads(args.manifest_decision.read_text(encoding="utf-8"))
    if (decision.get("decision") != "natural_candidate_scoring_manifest_frozen"
        or decision.get("manifest_sha256") != args.expected_input_sha256
        or decision.get("n_rows") != len(source)
        or any(decision.get(key) != value for key, value in expected_hashes.items())):
        raise ValueError("Scoring manifest decision differs from the supplied gate artifacts")
    if source != [
        {**row, **expected_hashes} for row in build_rows(read_csv(args.adjudicated_candidates))
    ]:
        raise ValueError("Scoring rows differ from the adjudicated candidate table")
    output_path = Path(args.output)
    identity = {
        "model": str(args.model),
        "model_id": args.model_id,
        "model_precision": args.dtype,
        "score_evidence_tier": args.evidence_tier,
        "panel_registry_sha256": sha256(panel_path),
        "manifest_sha256": args.expected_input_sha256,
        "scorer_sha256": sha256(Path(__file__)),
        "row_batch_size": args.row_batch_size,
    }
    if len({row["score_id"] for row in source}) != len(source):
        raise ValueError("Duplicate score IDs in manifest")
    output_rows = resume_rows(output_path, source, identity, args.resume)
    completed = {row["score_id"] for row in output_rows}
    pending = [row for row in source if row["score_id"] not in completed]
    if not pending:
        print(json.dumps({"decision": "natural_candidate_scoring_complete", "n_rows": len(output_rows),
                          "output_sha256": sha256(output_path)}, indent=2))
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
    started = time.monotonic()
    for start in range(0, len(pending), args.row_batch_size):
        batch = pending[start : start + args.row_batch_size]
        contextual = score_batch(model, tokenizer, device, batch, "prompt")
        priors = score_batch(model, tokenizer, device, batch, "calibration_prompt")
        for row, scored, prior in zip(batch, contextual, priors, strict=True):
            primary = {role: value["sum_with_terminator"] for role, value in scored.items()}
            mean_scores = {role: value["mean_with_terminator"] for role, value in scored.items()}
            calibrated = {role: primary[role] - prior[role]["sum_with_terminator"] for role in primary}
            output_rows.append({
                **row,
                **identity,
                "primary_sequence_logprobs_json": json.dumps(primary, sort_keys=True),
                "mean_token_logprobs_json": json.dumps(mean_scores, sort_keys=True),
                "contextual_calibrated_logprobs_json": json.dumps(calibrated, sort_keys=True),
                "raw_candidate_token_details_json": json.dumps(scored, sort_keys=True),
                "primary_predicted_role": max(primary, key=primary.get),
                "mean_token_predicted_role": max(mean_scores, key=mean_scores.get),
                "calibrated_predicted_role": max(calibrated, key=calibrated.get),
            })
        if len(output_rows) % args.checkpoint_every < len(batch):
            write_csv(output_path, output_rows)
            print(json.dumps({"scored_rows": len(output_rows), "target_rows": len(source), "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
    write_csv(output_path, output_rows)
    print(json.dumps({"decision": "natural_candidate_scoring_complete", "n_rows": len(output_rows), "output_sha256": sha256(output_path)}, indent=2))


if __name__ == "__main__":
    main()
