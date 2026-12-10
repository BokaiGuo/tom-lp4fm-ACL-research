#!/usr/bin/env python3
"""Freeze the bounded four-model panel and refuse unresolved substitutions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


MODEL_SPECS = (
    {
        "analysis_id": "qwen25_7b_instruct",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "architecture_family": "qwen2",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "local_path": "runs/stage44_linguistic_smoke_20260801/model_slot/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28",
        "panel_role": "primary_comparison",
    },
    {
        "analysis_id": "llama32_3b_instruct",
        "model_id": "LLM-Research/Llama-3.2-3B-Instruct",
        "architecture_family": "llama",
        "revision": "e443548a5da3c59ed14484f4bf4a3c61cccd7cab",
        "local_path": "runs/stage65_llama32_3b_cross_family_20260930/model",
        "panel_role": "primary_comparison",
    },
    {
        "analysis_id": "mistral7b_instruct_v03",
        "model_id": "LLM-Research/Mistral-7B-Instruct-v0.3",
        "architecture_family": "mistral",
        "revision": "weights:1636781052754611a9d5d96c5b8684dbcef260a2;config:f2dab2b66b262f0fdf9f5001fe4072ac3960ba69",
        "local_path": "runs/stage64_mistral7b_independent_topology_20260930/model",
        "panel_role": "cross_architecture_scope",
    },
    {
        "analysis_id": "phi35_mini_instruct",
        "model_id": "microsoft/Phi-3.5-mini-instruct",
        "architecture_family": "phi3",
        "revision": "2fe192450127e6a83f7441aef6e3ca586c338b77",
        "local_path": "runs/coling2027_frozen_model_panel_20261008/phi35_model",
        "panel_role": "fourth_architecture_scope",
        "download_source": {
            "provider": "ModelScope",
            "model_id": "LLM-Research/Phi-3.5-mini-instruct",
            "requested_revision": "master",
            "identity_anchor": "Hugging Face upstream immutable commit and LFS SHA-256",
        },
        "expected_files": {
            "config.json": {
                "bytes": 3451,
                "sha256": "224de4f6a15b9d2a89695ec04b7f7ab2dd93a008a506979925e5a88cb5804974",
            },
            "model-00001-of-00002.safetensors": {
                "bytes": 4972489328,
                "sha256": "c5214cdb995ed3dd716add8d9efbfe016b76bb2f1c4c1e6c1c6a95497d7a8837",
            },
            "model-00002-of-00002.safetensors": {
                "bytes": 2669692552,
                "sha256": "41246eed2b75b66526339c5d32d6f7acdefe0bd24180f97c74303f4656877344",
            },
            "tokenizer.model": {
                "bytes": 499723,
                "sha256": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
            },
        },
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_fingerprint(
    path: Path, expected_files: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    files = ("config.json", "tokenizer_config.json", "model.safetensors.index.json")
    present = {name: sha256(path / name) for name in files if (path / name).is_file()}
    shards = sorted(path.glob("*.safetensors")) if path.is_dir() else []
    exact_file_audit: dict[str, dict[str, Any]] = {}
    for name, expected in (expected_files or {}).items():
        candidate = path / name
        exists = candidate.is_file()
        actual_bytes = candidate.stat().st_size if exists else None
        actual_sha256 = sha256(candidate) if exists else None
        exact_file_audit[name] = {
            "exists": exists,
            "bytes": actual_bytes,
            "expected_bytes": expected["bytes"],
            "sha256": actual_sha256,
            "expected_sha256": expected["sha256"],
            "matches": (
                exists
                and actual_bytes == expected["bytes"]
                and actual_sha256 == expected["sha256"]
            ),
        }
    exact_snapshot_verified = (
        all(item["matches"] for item in exact_file_audit.values())
        if exact_file_audit else None
    )
    # Keep a complete, immutable local identity for every top-level regular
    # file.  For models without an independently retrieved upstream manifest,
    # this is deliberately called a local snapshot audit rather than an
    # upstream verification claim.
    local_files_sha256 = {
        candidate.name: sha256(candidate)
        for candidate in sorted(path.iterdir())
        if candidate.is_file()
    } if path.is_dir() else {}
    return {
        "path_exists": path.is_dir(),
        "metadata_sha256": present,
        "weight_shards": [{"name": shard.name, "bytes": shard.stat().st_size} for shard in shards],
        "weight_bytes": sum(shard.stat().st_size for shard in shards),
        "exact_file_audit": exact_file_audit,
        "exact_snapshot_verified": exact_snapshot_verified,
        "local_files_sha256": local_files_sha256,
        "local_snapshot_hash_complete": bool(path.is_dir() and local_files_sha256),
        "minimum_runtime_files_present": (
            path.is_dir() and (path / "config.json").is_file()
            and bool(shards) and ((path / "tokenizer.json").is_file() or (path / "tokenizer.model").is_file())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--phi-revision")
    args = parser.parse_args()
    models: list[dict[str, Any]] = []
    for frozen in MODEL_SPECS:
        model = dict(frozen)
        if model["analysis_id"] == "phi35_mini_instruct" and args.phi_revision:
            model["revision"] = args.phi_revision
        local = Path(model["local_path"])
        model["precision"] = "bfloat16"
        model["quantization_allowed"] = False
        model["local_fingerprint"] = local_fingerprint(local, model.get("expected_files"))
        model["source_anchor"] = {
            "model_id": model["model_id"],
            "revision": model["revision"],
            "upstream_resolution": (
                "immutable upstream commit with independently matched file hashes"
                if model.get("expected_files") else
                "declared immutable revision; local complete-file hashes recorded, upstream file manifest not independently retrieved"
            ),
            "local_path": str(local),
        }
        model["revision_resolved"] = bool(model["revision"])
        exact_verified = model["local_fingerprint"]["exact_snapshot_verified"]
        model["runtime_ready"] = bool(
            model["local_fingerprint"]["minimum_runtime_files_present"]
            and exact_verified is not False
        )
        model["substitution_allowed"] = False
        models.append(model)
    scoring_authorized = all(
        model["revision_resolved"] and model["runtime_ready"] for model in models
    )
    record = {
        "decision": "candidate_set_model_panel_frozen",
        "freeze_date": "2026-10-08",
        "models": models,
        "primary_model_comparison": ["qwen25_7b_instruct", "llama32_3b_instruct"],
        "precision": "bfloat16 for every model; quantized evidence cannot enter P6/P7 primary results",
        "candidate_scoring": {
            "prompt": "context + newline + Question: question + newline + Give only a short answer. + newline + Answer:",
            "score": "summed autoregressive log probability of complete answer plus newline terminator",
            "robustness": ["mean_token_logprob", "contextual_calibration"],
            "candidate_visibility": "not shown; each candidate is an independently scored continuation",
        },
        "option_free_generation": {
            "system_payload": "Answer the user's question using only the supplied context.",
            "user_payload": "context + question + fixed short-answer instruction",
            "template": "each frozen model's native chat template, recorded before generation",
            "primary_decoding": "greedy, max_new_tokens=12",
            "secondary_sampling": "exploratory only and cannot rescue the primary gate",
        },
        "randomization": {
            "candidate_scoring_order": "structurally irrelevant because candidates are independent continuations",
            "human_choice_order_seed": 20261008,
            "human_choice_order": "independently shuffled by item and respondent",
        },
        "selection_rule": "No model may be added, removed, or substituted after natural scores or generations are inspected.",
        "fourth_model_resolution_rule": (
            "Phi-3.5 is anchored to immutable upstream commit "
            "2fe192450127e6a83f7441aef6e3ca586c338b77. A ModelScope mirror download is accepted only "
            "after its config, tokenizer model, and both weight shards match the upstream byte sizes and SHA-256 values. "
            "A replacement is not selected after outcomes are visible."
        ),
        "scoring_authorized": scoring_authorized,
        "status": "ready_for_human_gate_then_scoring" if scoring_authorized else "frozen_but_blocked_by_unresolved_model_artifact",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": record["decision"],
        "scoring_authorized": scoring_authorized,
        "status": record["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
