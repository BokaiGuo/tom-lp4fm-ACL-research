#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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
    _score_final_hidden,
)
from run_stage14_flip_budget_interventions import (  # noqa: E402
    _read_csv,
    _read_stimuli,
    _write_csv,
    _write_csv_atomic,
    _write_json,
)
from run_stage20_readout_subspace_interventions import _stable_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the real Stage-40 typed response operator audit.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stage39-covectors", default="")
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--transport-direction", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", choices=("single", "auto", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--seed", type=int, default=4001)
    parser.add_argument("--checkpoint-every", type=int, default=2)
    parser.add_argument("--progress-every", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    return parser.parse_args()


def _group_rows(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
        grouped[key].append(row)
    return [sorted(grouped[key], key=lambda row: row["execution_id"]) for key in sorted(grouped)]


def _native_norm_index(path: str | Path) -> dict[tuple[str, str, str, str], float]:
    out = {}
    for row in _read_csv(path):
        if row["covector_role"] != "target":
            continue
        key = (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
        if row.get("residual_space") != "applied_typed_projection":
            raise ValueError(f"Stage-40 requires corrected Stage-39 applied-space rows: {key}")
        out[key] = float(row["native_applied_norm"])
    return out


def _axis_from_row(
    row: dict[str, str], model: Any, token_ids: dict[str, int], group_id: str, seed: int
) -> Any:
    import torch

    weight = _module_weight(model.lm_head)
    if row["axis_role"] == "random_control":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_stable_seed(group_id + "__random_axis", seed))
        axis = torch.randn(weight.shape[1], generator=generator, dtype=torch.float32)
    else:
        coefficients = json.loads(row["axis_coefficients_json"])
        axis = sum(
            float(coefficient) * weight[token_ids[channel]].detach().float().cpu()
            for coefficient, channel in zip(coefficients, CANDIDATE_KEYS)
        )
    return axis / axis.norm().clamp_min(1e-12)


def _run_group(
    rows: list[dict[str, str]],
    native_norm: float,
    stimulus: dict[str, Any],
    model: Any,
    tokenizer: Any,
    device: str,
    seed: int,
) -> list[dict[str, Any]]:
    import torch

    first = rows[0]
    layer = int(first["layer"])
    encoded = _encode(tokenizer, stimulus["prompt"], device)
    backbone = _backbone_model(model)
    layers = _decoder_layers(model)
    module = layers[_layer_index(layer, len(layers))]
    token_ids = _answer_token_ids(tokenizer, stimulus)
    with torch.inference_mode():
        baseline_outputs = backbone(**encoded, output_hidden_states=False, use_cache=False)
    baseline = _score_final_hidden(model, baseline_outputs.last_hidden_state[0, -1, :], token_ids)
    group_id = "__".join(
        [first["transport_direction"], first["candidate_cell_id"], first["layer"], first["item_id"]]
    )
    axis_cache: dict[str, Any] = {}
    output_rows = []
    for row in rows:
        if row["axis_name"] not in axis_cache:
            axis_cache[row["axis_name"]] = _axis_from_row(
                row, model, token_ids, group_id, seed
            )
        axis = axis_cache[row["axis_name"]]
        dose = float(row["dose_fraction_of_native_applied_norm"]) * native_norm

        def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            patched = hidden.clone()
            patched[:, -1, :] = patched[:, -1, :] + dose * axis.to(
                device=patched.device, dtype=patched.dtype
            )
            if isinstance(output, tuple):
                return (patched, *output[1:])
            return patched

        handle = module.register_forward_hook(patch_hook)
        with torch.inference_mode():
            patched_outputs = backbone(**encoded, output_hidden_states=False, use_cache=False)
        handle.remove()
        post = _score_final_hidden(model, patched_outputs.last_hidden_state[0, -1, :], token_ids)
        deltas = {channel: post[channel] - baseline[channel] for channel in CANDIDATE_KEYS}
        mean_delta = sum(deltas.values()) / len(deltas)
        record: dict[str, Any] = dict(row)
        record.update(
            {
                "mode": "real_symmetric_intervention",
                "native_applied_norm": native_norm,
                "absolute_dose": dose,
                "axis_norm": float(axis.norm().item()),
            }
        )
        for channel in CANDIDATE_KEYS:
            record[f"pre_{channel}_logprob"] = baseline[channel]
            record[f"post_{channel}_logprob"] = post[channel]
            record[f"delta_{channel}_logprob"] = deltas[channel]
            record[f"centered_delta_{channel}"] = deltas[channel] - mean_delta
        output_rows.append(record)
    return output_rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = [row for row in _read_csv(args.plan) if row["transport_direction"] == args.transport_direction]
    groups = _group_rows(plan)
    if args.max_groups is not None:
        groups = groups[: args.max_groups]
    checkpoint = output_dir / "stage40_typed_response_operator.partial.csv"
    final_path = output_dir / "stage40_typed_response_operator.csv"
    output_rows: list[dict[str, Any]] = []
    if args.resume_from_checkpoint:
        for candidate in (final_path, checkpoint):
            if candidate.exists():
                output_rows = [dict(row) for row in _read_csv(candidate)]
                completed = {
                    (row["transport_direction"], row["candidate_cell_id"], row["layer"], row["item_id"])
                    for row in output_rows
                }
                groups = [
                    group
                    for group in groups
                    if (group[0]["transport_direction"], group[0]["candidate_cell_id"], group[0]["layer"], group[0]["item_id"])
                    not in completed
                ]
                break
    native_norms = _native_norm_index(args.stage39_covectors) if args.stage39_covectors else {}
    stimuli = _read_stimuli(args.stimuli_jsonl)
    model, tokenizer, device = _load_model(SimpleNamespace(**vars(args)))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for index, group in enumerate(groups, start=1):
        first = group[0]
        key = (first["transport_direction"], first["candidate_cell_id"], first["layer"], first["item_id"])
        output_rows.extend(
            _run_group(
                group,
                float(first["frozen_native_applied_norm"]) if first.get("frozen_native_applied_norm") else native_norms[key],
                stimuli[first["target_stimulus_id"]],
                model,
                tokenizer,
                device,
                args.seed,
            )
        )
        if args.checkpoint_every and index % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint, output_rows)
        if args.progress_every and (index % args.progress_every == 0 or index == len(groups)):
            print(f"stage40 scored {index}/{len(groups)} groups", flush=True)
    _write_csv(final_path, output_rows)
    decision = {
        "decision": "stage40_real_typed_response_operator_runner_complete",
        "transport_direction": args.transport_direction,
        "n_groups": len(output_rows) // 16,
        "n_rows": len(output_rows),
        "allowed_now": "Pass real symmetric response rows to the Stage-40 operator audit.",
        "forbidden_now": "Runner completion does not identify a stable typed response operator.",
    }
    _write_json(output_dir / "stage40_typed_response_operator_runner_decision.json", decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
