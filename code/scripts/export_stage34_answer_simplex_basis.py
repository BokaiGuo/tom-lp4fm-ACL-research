#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_same_length_patching import _answer_token_ids, _load_model, _module_weight  # noqa: E402
from run_stage14_flip_budget_interventions import _read_csv, _read_stimuli  # noqa: E402


EXTERNAL_PATCH_TYPES = {
    "external_answer_simplex_subspace",
    "external_orthogonal_answer_simplex_residual",
    "external_wrong_channel_answer_simplex_subspace",
}


def _basis_channel(row: dict[str, str]) -> str:
    if row["stage20_subspace_patch_type"] == "external_wrong_channel_answer_simplex_subspace":
        channel = row.get("control_source_channel", "")
        if not channel:
            raise ValueError(f"Missing control_source_channel for {row['execution_id']}")
        return channel
    return row["target_channel"]


def _tensor_digest(tensor: Any) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Stage-34 answer-simplex bases.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default="auto", choices=["single", "auto", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    rows = [
        row
        for row in _read_csv(args.plan)
        if row.get("stage20_subspace_patch_type", "") in EXTERNAL_PATCH_TYPES
    ]
    if not rows:
        raise SystemExit("No external Stage-34 basis rows found in plan.")
    stimuli = _read_stimuli(args.stimuli_jsonl)
    model_args = SimpleNamespace(
        model=args.model,
        device=args.device,
        device_map=args.device_map,
        dtype=args.dtype,
        max_memory=args.max_memory,
        offload_folder=args.offload_folder,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        no_direct_device_load=args.no_direct_device_load,
    )
    model, tokenizer, _device = _load_model(model_args)
    weight = _module_weight(model.lm_head)
    bases: dict[str, Any] = {}
    manifest: list[dict[str, Any]] = []
    cache: dict[tuple[str, str], Any] = {}
    for row in rows:
        target = stimuli[row["target_stimulus_id"]]
        channel = _basis_channel(row)
        cache_key = (row["target_stimulus_id"], channel)
        basis = cache.get(cache_key)
        if basis is None:
            token_ids = _answer_token_ids(tokenizer, target)
            target_vec = weight[token_ids[channel]].to(dtype=torch.float32)
            vectors = []
            for candidate, token_id in token_ids.items():
                if candidate != channel:
                    vectors.append(target_vec - weight[token_id].to(dtype=torch.float32))
            matrix = torch.stack(vectors, dim=1)
            basis, _ = torch.linalg.qr(matrix, mode="reduced")
            basis = basis.T.contiguous().cpu().to(dtype=torch.float16)
            cache[cache_key] = basis
        bases[row["execution_id"]] = basis
        manifest.append(
            {
                "execution_id": row["execution_id"],
                "candidate_cell_id": row["candidate_cell_id"],
                "item_id": row["item_id"],
                "layer": row["layer"],
                "patch_type": row["stage20_subspace_patch_type"],
                "basis_channel": channel,
                "basis_rank": int(basis.shape[0]),
                "hidden_size": int(basis.shape[1]),
                "basis_sha256": _tensor_digest(basis),
            }
        )
    artifact = {
        "format_version": 1,
        "source_model": args.model,
        "plan": args.plan,
        "stimuli_jsonl": args.stimuli_jsonl,
        "bases": bases,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output_path)
    manifest_path = output_path.with_suffix(".manifest.csv")
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    decision = {
        "decision": "stage34_external_basis_export_complete",
        "source_model": args.model,
        "n_execution_bases": len(bases),
        "n_unique_bases": len(cache),
        "artifact": str(output_path),
        "manifest": str(manifest_path),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(bases)} external bases to {output_path}")


if __name__ == "__main__":
    main()
