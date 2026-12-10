#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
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
    _refresh_row_token_positions,
    _score_final_hidden,
    _surface_positions,
)
from run_stage14_flip_budget_interventions import (  # noqa: E402
    _base_logprobs_from_plan,
    _effect_metrics,
    _mock_post_logprobs,
    _read_csv,
    _read_stimuli,
    _surfaces,
    _write_csv,
    _write_csv_atomic,
    _write_json,
    _write_text,
)
from run_stage20_readout_subspace_interventions import _project_delta, _stable_seed  # noqa: E402


def _basis_from_model(model: Any, token_ids: dict[str, int], channel: str, device: Any) -> Any:
    import torch

    weight = _module_weight(model.lm_head)
    target_vec = weight[token_ids[channel]].to(device=device, dtype=torch.float32)
    vectors = [
        target_vec - weight[token_ids[key]].to(device=device, dtype=torch.float32)
        for key in CANDIDATE_KEYS
        if key != channel
    ]
    basis, _ = torch.linalg.qr(torch.stack(vectors, dim=1), mode="reduced")
    return basis.T.contiguous()


def _random_basis(hidden: Any, execution_id: str, seed: int) -> Any:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed(execution_id, seed))
    matrix = torch.randn(hidden.shape[-1], len(CANDIDATE_KEYS) - 1, generator=generator)
    basis, _ = torch.linalg.qr(matrix.to(device=hidden.device, dtype=torch.float32), mode="reduced")
    return basis.T.contiguous()


def _mock_post(row: dict[str, str], pre: dict[str, float], seed: int) -> dict[str, float]:
    factor = {
        "native_delta_native_basis": 0.38,
        "native_delta_external_basis": 0.56,
        "external_delta_native_basis": 0.62,
        # Extrapolate slightly past the full mock intervention so the mock suite
        # exercises argmax, leak, specificity, and mechanism-classification gates.
        "external_delta_external_basis": 1.25,
        "external_delta_wrong_channel_basis": 0.16,
        "external_delta_random_basis": 0.06,
    }[row["stage35_factorial_cell"]]
    full = _mock_post_logprobs(row, pre, seed)
    rng = random.Random(f"{seed}:{row['execution_id']}")
    return {
        key: pre[key] + factor * (full[key] - pre[key]) + rng.uniform(-0.01, 0.01)
        for key in pre
    }


def _add_fields(effect: dict[str, Any], row: dict[str, str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(effect)
    for key in (
        "stage34_transport_direction",
        "stage35_factorial_cell",
        "stage35_delta_source",
        "stage35_basis_source",
        "stage35_requires_external_delta",
        "stage35_requires_external_basis",
        "stage35_delta_source_model",
        "stage35_basis_source_model",
    ):
        out[key] = row.get(key, "")
    if extra:
        out.update(extra)
    return out


def _capture_source_activation(
    model: Any,
    tokenizer: Any,
    device: str,
    stimulus: dict[str, Any],
    layer: int,
    positions: list[int],
) -> Any:
    import torch

    encoded = _encode(tokenizer, stimulus["prompt"], device)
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
    return captured["activation"]


def _score_real_row(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    artifact: dict[str, Any],
    model: Any,
    tokenizer: Any,
    device: str,
    seed: int,
    native_delta_cache: dict[tuple[Any, ...], Any],
) -> dict[str, Any]:
    import torch

    source = _refresh_row_token_positions(dict(stimuli[row["source_stimulus_id"]]), tokenizer)
    target = _refresh_row_token_positions(dict(stimuli[row["target_stimulus_id"]]), tokenizer)
    layer = int(row["layer"])
    surfaces = _surfaces(row["surfaces"])
    layers = _decoder_layers(model)
    module = layers[_layer_index(layer, len(layers))]
    backbone = _backbone_model(model)
    target_encoded = _encode(tokenizer, target["prompt"], device)
    target_length = int(target_encoded["input_ids"].shape[1])
    target_positions = sorted(
        {
            position
            for surface in surfaces
            for position in _surface_positions(target, surface, target_length, seed)
        }
    )
    captured: dict[str, Any] = {}

    def target_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["target_activation"] = hidden[0, target_positions, :].detach().cpu()

    handle = module.register_forward_hook(target_hook)
    with torch.inference_mode():
        target_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    token_ids = _answer_token_ids(tokenizer, target)
    pre = _score_final_hidden(model, target_outputs.last_hidden_state[0, -1, :], token_ids)
    if row["stage35_requires_external_delta"] == "1":
        delta = artifact["deltas"][row["execution_id"]].float()
    else:
        delta_key = (
            row["source_stimulus_id"],
            row["target_stimulus_id"],
            layer,
            tuple(surfaces),
        )
        delta = native_delta_cache.get(delta_key)
        if delta is None:
            source_encoded = _encode(tokenizer, source["prompt"], device)
            source_length = int(source_encoded["input_ids"].shape[1])
            source_positions = sorted(
                {
                    position
                    for surface in surfaces
                    for position in _surface_positions(source, surface, source_length, seed)
                }
            )
            if len(source_positions) != len(target_positions):
                raise ValueError(f"Stage-35 position mismatch for {row['execution_id']}")
            source_activation = _capture_source_activation(
                model, tokenizer, device, source, layer, source_positions
            )
            delta = source_activation.float() - captured["target_activation"].float()
            native_delta_cache[delta_key] = delta
    projection_norms: list[float] = []
    delta_norms: list[float] = []

    def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        for offset, target_position in enumerate(target_positions):
            target_hidden = patched[:, target_position, :]
            if row["stage35_basis_source"] == "target_checkpoint":
                basis = _basis_from_model(model, token_ids, row["target_channel"], target_hidden.device)
            elif row["stage35_basis_source"] == "random":
                basis = _random_basis(target_hidden, row["execution_id"], seed)
            else:
                basis = artifact["bases"][row["execution_id"]].to(
                    device=target_hidden.device, dtype=torch.float32
                )
            projected, projection_norm, delta_norm = _project_delta(
                delta[offset].to(device=target_hidden.device).unsqueeze(0),
                basis,
                "target_answer_simplex_subspace",
            )
            patched[:, target_position, :] = target_hidden + projected.to(dtype=target_hidden.dtype)
            projection_norms.append(projection_norm)
            delta_norms.append(delta_norm)
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = module.register_forward_hook(patch_hook)
    with torch.inference_mode():
        patched_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    post = _score_final_hidden(model, patched_outputs.last_hidden_state[0, -1, :], token_ids)
    extra = {
        "mean_applied_projection_norm": sum(projection_norms) / len(projection_norms),
        "mean_delta_norm": sum(delta_norms) / len(delta_norms),
    }
    return _add_fields(_effect_metrics(row, pre, post, mode="real"), row, extra)


def _filter_plan(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = {part.strip() for part in args.candidate_cells.split(",") if part.strip()}
    layers = {part.strip() for part in args.layers.split(",") if part.strip()}
    factorial = {part.strip() for part in args.factorial_cells.split(",") if part.strip()}
    out = []
    for row in rows:
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        if factorial and row["stage35_factorial_cell"] not in factorial:
            continue
        out.append(row)
        if args.max_rows is not None and len(out) >= args.max_rows:
            break
    return out


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                row["stage34_transport_direction"],
                row["candidate_cell_id"],
                str(row["layer"]),
                row["stage35_factorial_cell"],
            )
        ].append(row)
    out = []
    for (direction, cell, layer, factorial_cell), group in sorted(groups.items()):
        out.append(
            {
                "transport_direction": direction,
                "candidate_cell_id": cell,
                "layer": layer,
                "factorial_cell": factorial_cell,
                "n": len(group),
                "mean_signed_budget_effect": sum(float(row["signed_budget_effect"]) for row in group)
                / len(group),
                "expected_argmax_success_rate": sum(float(row["expected_argmax_success"]) for row in group)
                / len(group),
                "off_policy_leak_rate": sum(float(row["post_off_policy_leak"]) for row in group)
                / len(group),
                "evidence_tier": group[0]["evidence_tier"],
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-35 checkpoint factorial transport.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--stimuli-jsonl", required=True)
    parser.add_argument("--artifact", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--device-map", default="auto", choices=["single", "auto", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--layers", default="")
    parser.add_argument("--factorial-cells", default="")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = _filter_plan(_read_csv(args.plan), args)
    checkpoint = output_dir / "stage35_factorial_checkpoint_effects.partial.csv"
    final_path = output_dir / "stage35_factorial_checkpoint_effects.csv"
    rows: list[dict[str, Any]] = []
    if args.resume_from_checkpoint:
        for candidate in (final_path, checkpoint):
            if candidate.exists():
                rows = [dict(row) for row in _read_csv(candidate)]
                seen = {row["execution_id"] for row in rows}
                plan_rows = [row for row in plan_rows if row["execution_id"] not in seen]
                print(f"stage35 resume loaded {len(rows)} rows; {len(plan_rows)} remain", flush=True)
                break
    if args.mock:
        for row in plan_rows:
            pre = _base_logprobs_from_plan(row)
            rows.append(_add_fields(_effect_metrics(row, pre, _mock_post(row, pre, args.seed), mode="mock"), row))
        mode = "mock"
    else:
        if not args.artifact:
            raise SystemExit("--artifact is required for a real Stage-35 run.")
        artifact = torch.load(args.artifact, map_location="cpu", weights_only=True)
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
        native_delta_cache: dict[tuple[Any, ...], Any] = {}
        for index, row in enumerate(plan_rows, start=1):
            rows.append(
                _score_real_row(
                    row,
                    stimuli,
                    artifact,
                    model,
                    tokenizer,
                    device,
                    args.seed,
                    native_delta_cache,
                )
            )
            if args.checkpoint_every > 0 and index % args.checkpoint_every == 0:
                _write_csv_atomic(checkpoint, rows)
            if args.progress_every > 0 and (index == len(plan_rows) or index % args.progress_every == 0):
                print(f"stage35 scored {index}/{len(plan_rows)}", flush=True)
        if args.checkpoint_every > 0:
            _write_csv_atomic(checkpoint, rows)
        mode = "real"
    summary = _summary(rows)
    decision = {
        "decision": (
            "stage35_mock_factorial_runner_wiring_only"
            if mode == "mock"
            else "stage35_real_factorial_runner_complete"
        ),
        "mode": mode,
        "n_effect_rows": len(rows),
        "n_summary_rows": len(summary),
        "allowed_now": (
            "Use mock output only for wiring validation."
            if mode == "mock"
            else "Pass real effects to the Stage-35 factorial audit before mechanism claims."
        ),
        "forbidden_now": "Runner completion alone does not identify representation or interface rewiring.",
    }
    _write_csv(final_path, rows)
    _write_csv(output_dir / "stage35_factorial_checkpoint_summary.csv", summary)
    _write_json(output_dir / "stage35_factorial_checkpoint_runner_decision.json", decision)
    _write_text(
        output_dir / "stage35_factorial_checkpoint_runner_report.md",
        "# Stage-35 Factorial Runner\n\n"
        f"- Decision: `{decision['decision']}`\n"
        f"- Effect rows: `{decision['n_effect_rows']}`\n\n"
        f"{decision['allowed_now']}\n\n{decision['forbidden_now']}\n",
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
