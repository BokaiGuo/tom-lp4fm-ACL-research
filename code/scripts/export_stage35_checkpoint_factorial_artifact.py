#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_same_length_patching import (  # noqa: E402
    CANDIDATE_KEYS,
    _answer_token_ids,
    _backbone_model,
    _decoder_layers,
    _encode,
    _layer_index,
    _load_model,
    _module_weight,
    _refresh_row_token_positions,
    _surface_positions,
)
from run_stage14_flip_budget_interventions import _read_csv, _read_stimuli, _surfaces  # noqa: E402


def _capture_positions(
    model: Any,
    tokenizer: Any,
    device: str,
    stimulus: dict[str, Any],
    layer: int,
    surfaces: list[str],
    seed: int,
) -> Any:
    import torch

    encoded = _encode(tokenizer, stimulus["prompt"], device)
    sequence_length = int(encoded["input_ids"].shape[1])
    positions = sorted(
        {
            position
            for surface in surfaces
            for position in _surface_positions(stimulus, surface, sequence_length, seed)
        }
    )
    layers = _decoder_layers(model)
    module = layers[_layer_index(layer, len(layers))]
    captured: dict[str, Any] = {}

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["activation"] = hidden[0, positions, :].detach().cpu()

    handle = module.register_forward_hook(hook)
    with torch.inference_mode():
        _backbone_model(model)(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    if "activation" not in captured:
        raise RuntimeError(f"Failed to capture activation for layer={layer}")
    return captured["activation"], positions


def _answer_simplex_basis(model: Any, tokenizer: Any, stimulus: dict[str, Any], channel: str) -> Any:
    import torch

    token_ids = _answer_token_ids(tokenizer, stimulus)
    weight = _module_weight(model.lm_head)
    target_vec = weight[token_ids[channel]].to(dtype=torch.float32)
    vectors = [
        target_vec - weight[token_ids[key]].to(dtype=torch.float32)
        for key in CANDIDATE_KEYS
        if key != channel
    ]
    basis, _ = torch.linalg.qr(torch.stack(vectors, dim=1), mode="reduced")
    return basis.T.contiguous().cpu().to(dtype=torch.float16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Stage-35 activation deltas and bases.")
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
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--progress-every", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    plan_rows = _read_csv(args.plan)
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
    model, tokenizer, device = _load_model(model_args)
    deltas: dict[str, Any] = {}
    bases: dict[str, Any] = {}
    delta_cache: dict[tuple[Any, ...], Any] = {}
    basis_cache: dict[tuple[str, str], Any] = {}
    manifest: list[dict[str, Any]] = []
    for index, row in enumerate(plan_rows, start=1):
        source = _refresh_row_token_positions(dict(stimuli[row["source_stimulus_id"]]), tokenizer)
        target = _refresh_row_token_positions(dict(stimuli[row["target_stimulus_id"]]), tokenizer)
        layer = int(row["layer"])
        surfaces = _surfaces(row["surfaces"])
        has_delta = row.get("stage35_requires_external_delta") == "1"
        has_basis = row.get("stage35_requires_external_basis") == "1"
        if has_delta:
            delta_key = (
                row["source_stimulus_id"],
                row["target_stimulus_id"],
                layer,
                tuple(surfaces),
            )
            delta = delta_cache.get(delta_key)
            if delta is None:
                source_activation, source_positions = _capture_positions(
                    model, tokenizer, device, source, layer, surfaces, args.seed
                )
                target_activation, target_positions = _capture_positions(
                    model, tokenizer, device, target, layer, surfaces, args.seed
                )
                if source_positions != target_positions:
                    raise ValueError(f"Stage-35 position mismatch for {row['execution_id']}")
                delta = (source_activation.float() - target_activation.float()).to(dtype=torch.float16)
                delta_cache[delta_key] = delta
            deltas[row["execution_id"]] = delta
        if has_basis and row["stage35_basis_source"] != "random":
            channel = (
                row.get("control_source_channel", "")
                if row["stage35_basis_source"] == "wrong_channel"
                else row["target_channel"]
            )
            if not channel:
                raise ValueError(f"Missing Stage-35 basis channel for {row['execution_id']}")
            basis_key = (row["target_stimulus_id"], channel)
            basis = basis_cache.get(basis_key)
            if basis is None:
                basis = _answer_simplex_basis(model, tokenizer, target, channel)
                basis_cache[basis_key] = basis
            bases[row["execution_id"]] = basis
        if has_delta or has_basis:
            manifest.append(
                {
                    "execution_id": row["execution_id"],
                    "candidate_cell_id": row["candidate_cell_id"],
                    "item_id": row["item_id"],
                    "layer": row["layer"],
                    "factorial_cell": row["stage35_factorial_cell"],
                    "has_external_delta": int(has_delta),
                    "has_external_basis": int(has_basis and row["stage35_basis_source"] != "random"),
                }
            )
        if args.progress_every > 0 and (index == len(plan_rows) or index % args.progress_every == 0):
            print(f"stage35 artifact exported {index}/{len(plan_rows)} plan rows", flush=True)
    artifact = {
        "format_version": 1,
        "source_model": args.model,
        "plan": args.plan,
        "stimuli_jsonl": args.stimuli_jsonl,
        "deltas": deltas,
        "bases": bases,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output_path)
    with output_path.with_suffix(".manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    decision = {
        "decision": "stage35_checkpoint_factorial_artifact_exported",
        "source_model": args.model,
        "n_delta_rows": len(deltas),
        "n_basis_rows": len(bases),
        "n_unique_deltas": len(delta_cache),
        "n_unique_bases": len(basis_cache),
        "artifact": str(output_path),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
