#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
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
)
from run_stage14_flip_budget_interventions import (  # noqa: E402
    _read_csv,
    _read_stimuli,
    _write_csv,
    _write_csv_atomic,
    _write_json,
)
from run_stage20_readout_subspace_interventions import _stable_seed  # noqa: E402
from run_stage36_typed_contrast_factorial import _contrast_from_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract real downstream functional covectors.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--raw-deltas", required=True)
    parser.add_argument("--aligned-deltas", required=True)
    parser.add_argument("--shuffled-deltas", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--transport-direction", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", choices=("single", "auto", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--seed", type=int, default=3901)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--progress-every", type=int, default=5)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    return parser.parse_args()


def _delta_key(row: dict[str, str]) -> str:
    return (
        f"{row['candidate_cell_id']}__{row['item_id']}__"
        f"stage35_external_delta_native_basis__layer{row['layer']}__"
        f"{row['transport_direction']}"
    )


def _as_vector(value: Any) -> Any:
    return value.float().reshape(-1)


def _random_covector(target: Any, execution_id: str, seed: int) -> Any:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed(execution_id, seed))
    value = torch.randn(target.numel(), generator=generator, dtype=torch.float32)
    value = value / value.norm().clamp_min(1e-12)
    return value * target.norm().cpu()


def _capture_activation(model: Any, tokenizer: Any, device: str, prompt: str, layer: int) -> Any:
    import torch

    encoded = _encode(tokenizer, prompt, device)
    module = _decoder_layers(model)[_layer_index(layer, len(_decoder_layers(model)))]
    captured: dict[str, Any] = {}

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["value"] = hidden[0, -1, :].detach().cpu().float()

    handle = module.register_forward_hook(hook)
    with torch.inference_mode():
        _backbone_model(model)(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    return captured["value"]


def _functional_covectors(
    model: Any,
    tokenizer: Any,
    device: str,
    stimulus: dict[str, Any],
    layer: int,
    target_channel: str,
    wrong_channel: str,
) -> tuple[dict[str, Any], Any]:
    import torch

    encoded = _encode(tokenizer, stimulus["prompt"], device)
    layers = _decoder_layers(model)
    module = layers[_layer_index(layer, len(layers))]
    captured: dict[str, Any] = {}

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        detached = hidden.detach().requires_grad_(True)
        captured["hidden"] = detached
        if isinstance(output, tuple):
            return (detached, *output[1:])
        return detached

    handle = module.register_forward_hook(hook)
    outputs = _backbone_model(model)(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    final_hidden = outputs.last_hidden_state[0, -1, :]
    lm_head = model.lm_head
    head_device = next((p.device for p in lm_head.parameters() if str(p.device) != "meta"), final_hidden.device)
    logits = lm_head(final_hidden.to(head_device).unsqueeze(0))[0].float()
    token_ids = _answer_token_ids(tokenizer, stimulus)
    covectors: dict[str, Any] = {}
    for index, channel in enumerate((target_channel, wrong_channel)):
        others = [token_ids[key] for key in CANDIDATE_KEYS if key != channel]
        scalar = logits[token_ids[channel]] - logits[others].mean()
        grad = torch.autograd.grad(
            scalar,
            captured["hidden"],
            retain_graph=index == 0,
            create_graph=False,
        )[0][0, -1, :]
        covectors[channel] = grad.detach().cpu().float()
    return covectors, captured["hidden"][0, -1, :].detach().cpu().float()


def _group_rows(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
        grouped.setdefault(key, []).append(row)
    return [grouped[key] for key in sorted(grouped)]


def main() -> None:
    import torch

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = [row for row in _read_csv(args.plan) if row["transport_direction"] == args.transport_direction]
    groups = _group_rows(plan)
    if args.max_groups is not None:
        groups = groups[: args.max_groups]
    checkpoint = output_dir / "stage39_functional_covectors.partial.csv"
    final_path = output_dir / "stage39_functional_covectors.csv"
    output_rows: list[dict[str, Any]] = []
    completed: set[tuple[str, str, str, str]] = set()
    if args.resume_from_checkpoint:
        for candidate in (final_path, checkpoint):
            if candidate.exists():
                output_rows = [dict(row) for row in _read_csv(candidate)]
                completed = {
                    (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
                    for row in output_rows
                }
                groups = [g for g in groups if (g[0]["transport_direction"], g[0]["candidate_cell_id"], g[0]["layer"], g[0]["item_id"]) not in completed]
                break

    artifacts = {
        "raw": torch.load(args.raw_deltas, map_location="cpu", weights_only=True)["deltas"],
        "aligned": torch.load(args.aligned_deltas, map_location="cpu", weights_only=True)["deltas"],
        "shuffled": torch.load(args.shuffled_deltas, map_location="cpu", weights_only=True)["deltas"],
    }
    stimuli = _read_stimuli(args.stimuli_jsonl)
    model_args = SimpleNamespace(**vars(args))
    model, tokenizer, device = _load_model(model_args)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for index, group in enumerate(groups, start=1):
        roles = {row["covector_role"]: row for row in group}
        target_row = roles["target"]
        target_stimulus = dict(stimuli[target_row["target_stimulus_id"]])
        source_id = target_row["target_stimulus_id"].replace("__L3__", "__L3-mis-other-agent__")
        if source_id not in stimuli:
            candidates = [key for key, value in stimuli.items() if value.get("item_id") == target_row["item_id"] and value.get("info_level") != "L3"]
            if len(candidates) != 1:
                raise KeyError(f"Could not identify source stimulus for {target_row['execution_id']}")
            source_id = candidates[0]
        source_stimulus = stimuli[source_id]
        layer = int(target_row["layer"])
        wrong_channel = roles["wrong"]["covector_channel"]
        covectors, target_activation = _functional_covectors(
            model, tokenizer, device, target_stimulus, layer, target_row["target_channel"], wrong_channel
        )
        source_activation = _capture_activation(model, tokenizer, device, source_stimulus["prompt"], layer)
        native_delta = source_activation - target_activation
        key = _delta_key(target_row)
        target_covector = covectors[target_row["target_channel"]]
        token_ids = _answer_token_ids(tokenizer, target_stimulus)
        contrast = _contrast_from_model(
            model,
            token_ids,
            target_row["target_channel"],
            target_covector.device,
        ).cpu().float()
        alpha = float(target_row["alpha"])

        def applied(vector: Any) -> Any:
            flat = _as_vector(vector)
            return alpha * torch.dot(flat, contrast) * contrast

        native_applied = applied(native_delta)
        full_residuals = {
            label: _as_vector(values[key]) - native_delta
            for label, values in artifacts.items()
        }
        residuals = {
            label: applied(values[key]) - native_applied
            for label, values in artifacts.items()
        }
        role_covectors = {
            "target": target_covector,
            "wrong": covectors[wrong_channel],
            "random": _random_covector(target_covector, roles["random"]["execution_id"], args.seed),
        }
        for role, row in roles.items():
            covector = role_covectors[role]
            record: dict[str, Any] = dict(row)
            record.update(
                {
                    "mode": "real_vjp",
                    "residual_space": "applied_typed_projection",
                    "covector_norm": float(covector.norm().item()),
                    "native_delta_norm": float(native_delta.norm().item()),
                    "native_applied_norm": float(native_applied.norm().item()),
                }
            )
            for label, residual in residuals.items():
                projection = float(torch.dot(covector, residual).item())
                record[f"{label}_functional_residual"] = projection
                record[f"{label}_absolute_functional_residual"] = abs(projection)
                record[f"{label}_euclidean_residual"] = float(residual.norm().item())
                record[f"{label}_full_delta_euclidean_residual"] = float(
                    full_residuals[label].norm().item()
                )
            output_rows.append(record)
        if args.checkpoint_every and index % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint, output_rows)
        if args.progress_every and (index % args.progress_every == 0 or index == len(groups)):
            print(f"stage39 extracted {index}/{len(groups)} groups", flush=True)
    _write_csv(final_path, output_rows)
    _write_json(
        output_dir / "stage39_functional_covector_runner_decision.json",
        {
            "decision": "stage39_real_functional_covectors_complete",
            "mode": "real_vjp",
            "residual_space": "applied_typed_projection",
            "transport_direction": args.transport_direction,
            "n_rows": len(output_rows),
            "n_groups": len(output_rows) // 3,
            "allowed_now": "Pass these covectors to the Stage-39 predictive audit.",
            "forbidden_now": "Runner completion alone does not validate the functional metric.",
        },
    )
    print(json.dumps({"n_rows": len(output_rows), "n_groups": len(output_rows) // 3}, indent=2))


if __name__ == "__main__":
    main()
