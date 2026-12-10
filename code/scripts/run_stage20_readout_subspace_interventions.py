#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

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
    _budget,
    _effect_metrics,
    _mock_post_logprobs,
    _p95,
    _read_csv,
    _read_stimuli,
    _surfaces,
    _write_csv,
    _write_csv_atomic,
    _write_json,
    _write_text,
)


PATCH_TYPES = {
    "target_readout_subspace",
    "orthogonal_residual",
    "random_readout_direction",
    "wrong_channel_readout_subspace",
    "target_answer_simplex_subspace",
    "orthogonal_answer_simplex_residual",
    "random_answer_simplex_subspace",
    "wrong_channel_answer_simplex_subspace",
    "external_answer_simplex_subspace",
    "external_orthogonal_answer_simplex_residual",
    "external_wrong_channel_answer_simplex_subspace",
}


def _read_effects(path: str | Path) -> list[dict[str, Any]]:
    return [dict(row) for row in _read_csv(path)]


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _patch_type(row: dict[str, str]) -> str:
    value = row.get("stage20_subspace_patch_type", "")
    if value:
        return value
    arm = row.get("arm", "")
    if arm == "target_readout_subspace_patch":
        return "target_readout_subspace"
    if arm == "orthogonal_residual_patch":
        return "orthogonal_residual"
    if arm == "random_readout_direction_control":
        return "random_readout_direction"
    if arm == "wrong_channel_readout_subspace_control":
        return "wrong_channel_readout_subspace"
    raise ValueError(f"Unsupported Stage-20 patch type for arm={arm!r}")


def _stable_seed(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**31)


def _projection_channel(row: dict[str, str], patch_type: str) -> str:
    if patch_type in {
        "wrong_channel_readout_subspace",
        "wrong_channel_answer_simplex_subspace",
    }:
        channel = row.get("control_source_channel", "")
        if not channel:
            raise ValueError(
                f"Wrong-channel control lacks control_source_channel for {row['execution_id']}"
            )
        return channel
    return row["target_channel"]


def _mock_post(row: dict[str, str], pre: dict[str, float], seed: int) -> dict[str, float]:
    """Mock-only behavior. It validates wiring and audit gates, never evidence."""
    patch_type = _patch_type(row)
    full = _mock_post_logprobs(row, pre, seed)
    out = dict(pre)
    if patch_type in {
        "target_readout_subspace",
        "wrong_channel_readout_subspace",
        "target_answer_simplex_subspace",
        "wrong_channel_answer_simplex_subspace",
        "external_answer_simplex_subspace",
        "external_wrong_channel_answer_simplex_subspace",
    }:
        factor = 0.72 if patch_type == "target_readout_subspace" else 0.18
        if patch_type == "target_answer_simplex_subspace":
            factor = 0.76
        elif patch_type == "wrong_channel_answer_simplex_subspace":
            factor = 0.20
        elif patch_type == "external_answer_simplex_subspace":
            factor = 0.74
        elif patch_type == "external_wrong_channel_answer_simplex_subspace":
            factor = 0.18
    elif patch_type in {
        "orthogonal_residual",
        "orthogonal_answer_simplex_residual",
        "external_orthogonal_answer_simplex_residual",
    }:
        factor = 0.12
    else:
        factor = 0.06
    rng = random.Random(f"{seed}:{row['execution_id']}:{patch_type}")
    for key in pre:
        out[key] = pre[key] + factor * (full[key] - pre[key]) + rng.uniform(-0.01, 0.01)
    return out


def _add_stage20_fields(effect: dict[str, Any], row: dict[str, str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = dict(effect)
    out["stage20_subspace_patch_type"] = _patch_type(row)
    out["source_arm"] = row.get("arm", "")
    for key in (
        "stage25_reference_candidate_cell_id",
        "stage25_reference_layer",
        "stage25_reference_stage24_target_budget",
        "stage25_reference_stage24_target_argmax",
        "stage25_reference_stage24_control_gap",
        "stage25_functional_layer_sweep",
        "stage25_replication_model",
        "stage25_replication_label",
        "stage27_reference_candidate_cell_id",
        "stage27_reference_layer",
        "stage27_reference_stage24_target_budget",
        "stage27_reference_stage24_target_argmax",
        "stage27_reference_stage24_control_gap",
        "stage27_functional_layer_sweep",
        "stage27_scale_model",
        "stage27_scale_label",
        "stage27_threshold_hypothesis",
        "stage34_basis_source_model",
        "stage34_basis_source_label",
        "stage34_target_model",
        "stage34_target_label",
        "stage34_transport_direction",
        "stage34_basis_role",
    ):
        if key in row:
            out[key] = row.get(key, "")
    if extra:
        out.update(extra)
    return out


def _run_mock(plan_rows: list[dict[str, str]], seed: int) -> list[dict[str, Any]]:
    out = []
    for row in plan_rows:
        pre = _base_logprobs_from_plan(row)
        post = _mock_post(row, pre, seed)
        out.append(_add_stage20_fields(_effect_metrics(row, pre, post, mode="mock"), row))
    return out


def _projection_unit(
    model: Any,
    token_ids: dict[str, int],
    pre: dict[str, float],
    target_channel: str,
    hidden: Any,
    patch_type: str,
    execution_id: str,
    seed: int,
    external_bases: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    import torch

    if patch_type in {"random_readout_direction", "random_answer_simplex_subspace"}:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_stable_seed(execution_id, seed))
        if patch_type == "random_readout_direction":
            unit = torch.randn(hidden.shape[-1], generator=generator, dtype=torch.float32)
            unit = unit.to(device=hidden.device)
            unit = unit / torch.clamp(torch.linalg.vector_norm(unit), min=1e-6)
            return unit, "random_direction"
        matrix = torch.randn(
            hidden.shape[-1],
            len(CANDIDATE_KEYS) - 1,
            generator=generator,
            dtype=torch.float32,
        )
        matrix = matrix.to(device=hidden.device)
        basis, _ = torch.linalg.qr(matrix, mode="reduced")
        return basis.T.contiguous(), "random_answer_simplex"

    if patch_type in {
        "external_answer_simplex_subspace",
        "external_orthogonal_answer_simplex_residual",
        "external_wrong_channel_answer_simplex_subspace",
    }:
        if external_bases is None or execution_id not in external_bases:
            raise KeyError(f"Missing external readout basis for execution_id={execution_id}")
        basis = external_bases[execution_id]
        if int(basis.shape[-1]) != int(hidden.shape[-1]):
            raise ValueError(
                f"External basis hidden size {basis.shape[-1]} does not match target hidden size "
                f"{hidden.shape[-1]} for {execution_id}"
            )
        return basis.to(device=hidden.device, dtype=torch.float32), "external_answer_simplex"

    competitor = max(
        (key for key in CANDIDATE_KEYS if key != target_channel),
        key=lambda key: pre[key],
    )
    weight = _module_weight(model.lm_head)
    target_vec = weight[token_ids[target_channel]].to(device=hidden.device, dtype=torch.float32)
    if patch_type in {
        "target_answer_simplex_subspace",
        "orthogonal_answer_simplex_residual",
        "wrong_channel_answer_simplex_subspace",
    }:
        vectors = []
        for key in CANDIDATE_KEYS:
            if key == target_channel:
                continue
            other_vec = weight[token_ids[key]].to(device=hidden.device, dtype=torch.float32)
            vectors.append(target_vec - other_vec)
        matrix = torch.stack(vectors, dim=1)
        basis, _ = torch.linalg.qr(matrix, mode="reduced")
        return basis.T.contiguous(), "answer_simplex"
    competitor_vec = weight[token_ids[competitor]].to(device=hidden.device, dtype=torch.float32)
    direction = target_vec - competitor_vec
    direction = direction / torch.clamp(torch.linalg.vector_norm(direction), min=1e-6)
    return direction, competitor


def _project_delta(delta: Any, unit: Any, patch_type: str) -> tuple[Any, float, float]:
    import torch

    delta_f = delta.to(dtype=torch.float32)
    if getattr(unit, "ndim", 1) == 1:
        coeff = (delta_f * unit).sum(dim=-1, keepdim=True)
        projected = coeff * unit
    else:
        basis = unit.to(device=delta_f.device, dtype=torch.float32)
        coeff = delta_f @ basis.T
        projected = coeff @ basis
    if patch_type in {
        "orthogonal_residual",
        "orthogonal_answer_simplex_residual",
        "external_orthogonal_answer_simplex_residual",
    }:
        applied = delta_f - projected
    else:
        applied = projected
    applied_norm = float(torch.linalg.vector_norm(applied).detach().cpu().item())
    delta_norm = float(torch.linalg.vector_norm(delta_f).detach().cpu().item())
    return applied.to(dtype=delta.dtype), applied_norm, delta_norm


def _score_real_row(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
    external_bases: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    source = dict(stimuli[row["source_stimulus_id"]])
    target = dict(stimuli[row["target_stimulus_id"]])
    if refresh_token_positions:
        source = _refresh_row_token_positions(source, tokenizer)
        target = _refresh_row_token_positions(target, tokenizer)

    layer = int(row["layer"])
    patch_type = _patch_type(row)
    surfaces = _surfaces(row["surfaces"])
    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(decoder_layers))
    module = decoder_layers[layer_idx]

    source_encoded = _encode(tokenizer, source["prompt"], device)
    target_encoded = _encode(tokenizer, target["prompt"], device)
    source_len = int(source_encoded["input_ids"].shape[1])
    target_len = int(target_encoded["input_ids"].shape[1])
    source_positions_by_surface = {
        surface: _surface_positions(source, surface, source_len, seed) for surface in surfaces
    }
    target_positions_by_surface = {
        surface: _surface_positions(target, surface, target_len, seed) for surface in surfaces
    }
    for surface in surfaces:
        if len(source_positions_by_surface[surface]) != len(target_positions_by_surface[surface]):
            raise ValueError(f"Position count mismatch for {row['execution_id']} surface={surface}")

    source_union = sorted(
        {position for positions in source_positions_by_surface.values() for position in positions}
    )
    source_offset = {position: offset for offset, position in enumerate(source_union)}
    target_token_ids = _answer_token_ids(tokenizer, target)
    captured: dict[str, Any] = {}

    def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["activation"] = hidden[:, source_union, :].detach()

    handle = module.register_forward_hook(capture_hook)
    with torch.inference_mode():
        backbone(**source_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    if "activation" not in captured:
        raise RuntimeError(f"Source activation was not captured for {row['execution_id']}")

    with torch.inference_mode():
        target_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    pre = _score_final_hidden(model, target_outputs.last_hidden_state[0, -1, :], target_token_ids)

    extra: dict[str, Any] = {"readout_competitor_channel": "", "mean_applied_projection_norm": "", "mean_delta_norm": ""}
    projection_norms: list[float] = []
    delta_norms: list[float] = []
    competitors: list[str] = []

    def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        source_activation = captured["activation"].to(device=patched.device, dtype=patched.dtype)
        for surface in surfaces:
            for source_pos, target_pos in zip(
                source_positions_by_surface[surface],
                target_positions_by_surface[surface],
            ):
                target_hidden = patched[:, target_pos, :]
                delta = source_activation[:, source_offset[source_pos], :] - target_hidden
                projection_channel = _projection_channel(row, patch_type)
                unit, competitor = _projection_unit(
                    model,
                    target_token_ids,
                    pre,
                    projection_channel,
                    target_hidden,
                    patch_type,
                    row["execution_id"],
                    seed,
                    external_bases,
                )
                applied, applied_norm, delta_norm = _project_delta(delta, unit, patch_type)
                patched[:, target_pos, :] = target_hidden + applied
                projection_norms.append(applied_norm)
                delta_norms.append(delta_norm)
                competitors.append(competitor)
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = module.register_forward_hook(patch_hook)
    with torch.inference_mode():
        patched_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    post = _score_final_hidden(model, patched_outputs.last_hidden_state[0, -1, :], target_token_ids)

    if projection_norms:
        extra["mean_applied_projection_norm"] = sum(projection_norms) / len(projection_norms)
        extra["mean_delta_norm"] = sum(delta_norms) / len(delta_norms)
        extra["readout_competitor_channel"] = ",".join(sorted(set(competitors)))

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return _add_stage20_fields(_effect_metrics(row, pre, post, mode="real"), row, extra)


def _filter_plan(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = {part.strip() for part in args.candidate_cells.split(",") if part.strip()}
    layers = {part.strip() for part in args.layers.split(",") if part.strip()}
    patch_types = {part.strip() for part in args.patch_types.split(",") if part.strip()}
    out = []
    for row in rows:
        patch_type = _patch_type(row)
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        if patch_types and patch_type not in patch_types:
            continue
        if patch_type not in PATCH_TYPES:
            continue
        out.append(row)
        if args.max_rows is not None and len(out) >= args.max_rows:
            break
    return out


def _run_real(
    plan_rows: list[dict[str, str]],
    stimuli: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "stage20_readout_subspace_effects.partial.csv"
    final_effects_path = output_dir / "stage20_readout_subspace_effects.csv"
    rows: list[dict[str, Any]] = []
    if args.resume_from_checkpoint:
        resume_path = None
        for candidate in (final_effects_path, checkpoint_path):
            if candidate.exists():
                resume_path = candidate
                break
        if resume_path is not None:
            rows = _read_effects(resume_path)
            seen = {str(row["execution_id"]) for row in rows}
            plan_rows = [row for row in plan_rows if row["execution_id"] not in seen]
            print(
                f"stage20 resume loaded {len(rows)} existing rows from {resume_path}; "
                f"{len(plan_rows)} rows remain",
                flush=True,
            )
            if not plan_rows:
                return rows

    external_bases = None
    if args.external_readout_basis:
        import torch

        artifact = torch.load(args.external_readout_basis, map_location="cpu", weights_only=True)
        external_bases = artifact.get("bases", artifact)
        if not isinstance(external_bases, dict):
            raise ValueError("External readout basis artifact must contain a dict named 'bases'.")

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
    for idx, plan_row in enumerate(plan_rows, start=1):
        rows.append(
            _score_real_row(
                plan_row,
                stimuli=stimuli,
                model=model,
                tokenizer=tokenizer,
                device=device,
                refresh_token_positions=args.refresh_token_positions,
                seed=args.seed,
                external_bases=external_bases,
            )
        )
        if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint_path, rows)
        if args.progress_every > 0 and (idx == len(plan_rows) or idx % args.progress_every == 0):
            print(f"stage20 scored {idx}/{len(plan_rows)}", flush=True)
    if args.checkpoint_every > 0:
        _write_csv_atomic(checkpoint_path, rows)
    return rows


def _summary(effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in effect_rows:
        groups[
            (
                row["candidate_cell_id"],
                row["arm"],
                row["control_role"],
                row["target_channel"],
                str(row["layer"]),
                row["budget_direction"],
                row["stage20_subspace_patch_type"],
            )
        ].append(row)
    out = []
    for (cell, arm, control_role, target, layer, direction, patch_type), group in sorted(groups.items()):
        signed = [float(row["signed_budget_effect"]) for row in group]
        raw = [float(row["raw_budget_delta"]) for row in group]
        projection_norms = [
            float(row["mean_applied_projection_norm"])
            for row in group
            if row.get("mean_applied_projection_norm") not in ("", None)
        ]
        delta_norms = [
            float(row["mean_delta_norm"])
            for row in group
            if row.get("mean_delta_norm") not in ("", None)
        ]
        out.append(
            {
                "candidate_cell_id": cell,
                "arm": arm,
                "control_role": control_role,
                "target_channel": target,
                "layer": layer,
                "budget_direction": direction,
                "stage20_subspace_patch_type": patch_type,
                "n": len(group),
                "mean_signed_budget_effect": _mean(signed),
                "p95_signed_budget_effect": _p95(signed),
                "mean_raw_budget_delta": _mean(raw),
                "target_argmax_crossing_rate": _mean(
                    [float(row["target_argmax_crossed"]) for row in group]
                ),
                "target_argmax_suppression_rate": _mean(
                    [float(row["target_argmax_suppressed"]) for row in group]
                ),
                "expected_argmax_success_rate": _mean(
                    [float(row["expected_argmax_success"]) for row in group]
                ),
                "off_policy_leak_rate": _mean(
                    [float(row["post_off_policy_leak"]) for row in group]
                ),
                "mean_pre_target_budget": _mean(
                    [float(row["pre_target_budget"]) for row in group]
                ),
                "mean_post_target_budget": _mean(
                    [float(row["post_target_budget"]) for row in group]
                ),
                "mean_applied_projection_norm": _mean(projection_norms),
                "mean_delta_norm": _mean(delta_norms),
                "readout_competitor_channels": ",".join(
                    sorted({row.get("readout_competitor_channel", "") for row in group if row.get("readout_competitor_channel", "")})
                ),
                "evidence_tier": effect_rows[0]["evidence_tier"],
            }
        )
    return out


def _decision(effect_rows: list[dict[str, Any]], summary: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    candidate_rows = [
        row for row in summary if row["control_role"] == "readout_subspace_candidate"
    ]
    best = max(
        candidate_rows,
        key=lambda row: (
            float(row["mean_signed_budget_effect"] or 0),
            float(row["expected_argmax_success_rate"] or 0),
        ),
        default={},
    )
    return {
        "decision": (
            "stage20_mock_readout_subspace_runner_passed_not_evidence"
            if mode == "mock"
            else "stage20_readout_subspace_outputs_ready"
        ),
        "readiness": "mock_smoke_only" if mode == "mock" else "real_readout_subspace_outputs",
        "mode": mode,
        "n_effect_rows": len(effect_rows),
        "n_summary_rows": len(summary),
        "candidate_cells": sorted({row["candidate_cell_id"] for row in summary}),
        "layers": sorted({row["layer"] for row in summary}, key=lambda value: int(value)),
        "patch_types": sorted({row["stage20_subspace_patch_type"] for row in summary}),
        "best_candidate_row": best,
        "allowed_now": (
            "This validates Stage-20 runner wiring only; mock subspace effects are not evidence."
            if mode == "mock"
            else "Use these outputs only through the Stage-20 audit against Stage-19 whole-hidden effects and orthogonal/random/wrong-channel controls."
        ),
        "forbidden_now": (
            "Do not claim readout-subspace mediation from mock output."
            if mode == "mock"
            else "Do not claim readout-subspace mediation before full audit coverage and controls pass."
        ),
    }


def _markdown(decision: dict[str, Any], summary: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-20 Readout-Subspace Runner Report",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Mode: `{decision['mode']}`",
        f"- Effect rows: `{decision['n_effect_rows']}`",
        f"- Summary rows: `{decision['n_summary_rows']}`",
        f"- Cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        f"- Patch types: `{', '.join(decision['patch_types'])}`",
        "",
        "## Summary",
        "",
        "| cell | layer | patch type | n | budget | argmax | leak | projection norm | delta norm |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {candidate_cell_id} | {layer} | {stage20_subspace_patch_type} | {n} | "
            "{mean_signed_budget_effect} | {expected_argmax_success_rate} | "
            "{off_policy_leak_rate} | {mean_applied_projection_norm} | {mean_delta_norm} |".format(**row)
        )
    lines.extend(["", "## Claim Boundary", "", decision["allowed_now"], "", decision["forbidden_now"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-20 readout-subspace interventions.")
    parser.add_argument(
        "--plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_plan.csv"
        ),
    )
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl",
    )
    parser.add_argument("--output-dir", default="runs/stage20_readout_subspace_full_20260710")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--device-map",
        default="single",
        choices=["single", "auto", "cpu"],
        help="Use 'auto' for Transformers/Accelerate layer dispatch and offload.",
    )
    parser.add_argument("--dtype", default="float16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-memory", default="", help="Optional Accelerate memory map, e.g. 0=14GiB,cpu=48GiB.")
    parser.add_argument("--offload-folder", default="", help="Optional Accelerate offload folder.")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--external-readout-basis",
        default="",
        help="Optional torch artifact produced by export_stage34_answer_simplex_basis.py.",
    )
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--refresh-token-positions", action="store_true")
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--layers", default="")
    parser.add_argument("--patch-types", default="")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = _filter_plan(_read_csv(args.plan), args)
    if not plan_rows:
        raise SystemExit("No Stage-20 plan rows selected.")
    if args.mock:
        effect_rows = _run_mock(plan_rows, args.seed)
        mode = "mock"
    else:
        stimuli = _read_stimuli(args.stimuli_jsonl)
        effect_rows = _run_real(plan_rows, stimuli, args)
        mode = "real"
    summary = _summary(effect_rows)
    decision = _decision(effect_rows, summary, mode)
    _write_csv(output_dir / "stage20_readout_subspace_effects.csv", effect_rows)
    _write_csv(output_dir / "stage20_readout_subspace_summary.csv", summary)
    _write_json(output_dir / "stage20_readout_subspace_decision.json", decision)
    _write_text(output_dir / "stage20_readout_subspace_report.md", _markdown(decision, summary, args))
    print(f"wrote Stage-20 readout-subspace run to {output_dir}")


if __name__ == "__main__":
    main()
