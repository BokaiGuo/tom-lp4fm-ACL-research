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
    _refresh_row_token_positions,
    _score_final_hidden,
    _surface_positions,
)
from run_stage14_flip_budget_interventions import (  # noqa: E402
    _base_logprobs_from_plan,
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
from run_stage20_readout_subspace_interventions import (  # noqa: E402
    _project_delta,
    _projection_unit,
)


PATCH_TYPES = {
    "target_shared_answer_simplex_basis",
    "orthogonal_shared_answer_simplex_residual",
    "random_shared_answer_simplex_basis",
    "wrong_channel_shared_answer_simplex_basis",
}

TARGET_PATCH = "target_shared_answer_simplex_basis"
ORTHOGONAL_PATCH = "orthogonal_shared_answer_simplex_residual"
RANDOM_PATCH = "random_shared_answer_simplex_basis"
WRONG_PATCH = "wrong_channel_shared_answer_simplex_basis"


def _patch_type(row: dict[str, str]) -> str:
    value = row.get("stage20_subspace_patch_type", "")
    if value in PATCH_TYPES:
        return value
    raise ValueError(
        f"Unsupported Stage-32 patch type for execution_id={row.get('execution_id', '')}: {value!r}"
    )


def _stable_seed(text: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**31)


def _read_effects(path: str | Path) -> list[dict[str, Any]]:
    return [dict(row) for row in _read_csv(path)]


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _stage32_fields(row: dict[str, str]) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "stage20_subspace_patch_type": _patch_type(row),
        "stage32_split": row.get("stage32_split", ""),
        "stage32_basis_group_id": row.get("stage32_basis_group_id", ""),
        "stage32_basis_rank": row.get("stage32_basis_rank", ""),
        "stage32_basis_fit_source": row.get("stage32_basis_fit_source", ""),
        "stage32_shared_scope": row.get("stage32_shared_scope", ""),
        "stage32_reference_candidate_cell_id": row.get(
            "stage32_reference_candidate_cell_id", row.get("candidate_cell_id", "")
        ),
        "stage32_reference_layer": row.get("stage32_reference_layer", row.get("layer", "")),
        "stage32_reference_stage24_target_budget": row.get(
            "stage32_reference_stage24_target_budget", ""
        ),
        "stage32_reference_stage24_target_argmax": row.get(
            "stage32_reference_stage24_target_argmax", ""
        ),
        "stage32_reference_stage24_control_gap": row.get(
            "stage32_reference_stage24_control_gap", ""
        ),
    }
    return fields


def _add_stage32_fields(
    effect: dict[str, Any],
    row: dict[str, str],
    basis_summary: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(effect)
    out.update(_stage32_fields(row))
    out["stage32_basis_rank_effective"] = basis_summary.get("effective_rank", "")
    out["stage32_basis_energy_captured"] = basis_summary.get("energy_captured", "")
    out["stage32_selection_rows_used"] = basis_summary.get("selection_rows_used", "")
    out["stage32_selection_vectors_used"] = basis_summary.get("selection_vectors_used", "")
    if extra:
        out.update(extra)
    return out


def _partition_rows(
    rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    selected = []
    evaluated = []
    for row in rows:
        patch_type = _patch_type(row)
        split = row.get("stage32_split", "")
        if split == "selection":
            if patch_type != TARGET_PATCH:
                continue
            selected.append(row)
        elif split == "evaluation":
            evaluated.append(row)
    if args.max_selection_rows is not None:
        selected = selected[: args.max_selection_rows]
    if args.max_evaluation_rows is not None:
        evaluated = evaluated[: args.max_evaluation_rows]
    return selected, evaluated


def _mock_post(row: dict[str, str], pre: dict[str, float], seed: int) -> dict[str, float]:
    full = _mock_post_logprobs(row, pre, seed)
    out = dict(pre)
    patch_type = _patch_type(row)
    if patch_type == TARGET_PATCH:
        factor = 0.70
    elif patch_type == ORTHOGONAL_PATCH:
        factor = 0.12
    elif patch_type == RANDOM_PATCH:
        factor = 0.06
    else:
        factor = 0.14
    rng = random.Random(f"{seed}:{row['execution_id']}:{patch_type}")
    for key in pre:
        out[key] = pre[key] + factor * (full[key] - pre[key]) + rng.uniform(-0.01, 0.01)
    return out


def _run_mock(
    selection_rows: list[dict[str, str]],
    evaluation_rows: list[dict[str, str]],
    seed: int,
    basis_rank: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    basis_summary = {
        "mode": "mock",
        "basis_group_id": selection_rows[0].get("stage32_basis_group_id", "") if selection_rows else "",
        "requested_rank": basis_rank,
        "effective_rank": basis_rank if selection_rows else 0,
        "selection_rows_used": len(selection_rows),
        "selection_vectors_used": len(selection_rows),
        "energy_captured": 1.0 if selection_rows else 0.0,
        "singular_values": [],
        "allowed_now": "Mock output validates Stage-32 wiring only.",
        "forbidden_now": "Do not claim shared answer-interface basis evidence from mock rows.",
    }
    fit_rows = [
        {
            "execution_id": row["execution_id"],
            "candidate_cell_id": row["candidate_cell_id"],
            "item_id": row["item_id"],
            "layer": row["layer"],
            "stage32_split": row.get("stage32_split", ""),
            "stage32_basis_group_id": row.get("stage32_basis_group_id", ""),
            "stage32_basis_rank": row.get("stage32_basis_rank", ""),
            "n_delta_vectors": 1,
            "mean_answer_projected_delta_norm": 1.0,
            "mean_raw_delta_norm": 1.0,
            "evidence_tier": "mock_smoke_only",
        }
        for row in selection_rows
    ]
    effect_rows = []
    for row in evaluation_rows:
        pre = _base_logprobs_from_plan(row)
        post = _mock_post(row, pre, seed)
        extra = {
            "mean_applied_projection_norm": "",
            "mean_delta_norm": "",
            "readout_competitor_channel": "mock_shared_basis",
        }
        effect_rows.append(
            _add_stage32_fields(
                _effect_metrics(row, pre, post, mode="mock"),
                row,
                basis_summary,
                extra,
            )
        )
    return effect_rows, fit_rows, basis_summary


def _row_context(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
) -> dict[str, Any]:
    source = dict(stimuli[row["source_stimulus_id"]])
    target = dict(stimuli[row["target_stimulus_id"]])
    if refresh_token_positions:
        source = _refresh_row_token_positions(source, tokenizer)
        target = _refresh_row_token_positions(target, tokenizer)

    layer = int(row["layer"])
    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(decoder_layers))
    module = decoder_layers[layer_idx]
    source_encoded = _encode(tokenizer, source["prompt"], device)
    target_encoded = _encode(tokenizer, target["prompt"], device)
    source_len = int(source_encoded["input_ids"].shape[1])
    target_len = int(target_encoded["input_ids"].shape[1])
    surfaces = _surfaces(row["surfaces"])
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
    target_union = sorted(
        {position for positions in target_positions_by_surface.values() for position in positions}
    )
    return {
        "source": source,
        "target": target,
        "backbone": backbone,
        "module": module,
        "source_encoded": source_encoded,
        "target_encoded": target_encoded,
        "surfaces": surfaces,
        "source_positions_by_surface": source_positions_by_surface,
        "target_positions_by_surface": target_positions_by_surface,
        "source_union": source_union,
        "target_union": target_union,
        "source_offset": {position: offset for offset, position in enumerate(source_union)},
        "target_offset": {position: offset for offset, position in enumerate(target_union)},
        "target_token_ids": _answer_token_ids(tokenizer, target),
    }


def _capture_activation(backbone: Any, module: Any, encoded: dict[str, Any], positions: list[int]) -> tuple[Any, Any]:
    captured: dict[str, Any] = {}

    def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["activation"] = hidden[:, positions, :].detach()

    handle = module.register_forward_hook(capture_hook)
    import torch

    with torch.inference_mode():
        outputs = backbone(**encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    if "activation" not in captured:
        raise RuntimeError("Activation was not captured.")
    return captured["activation"], outputs


def _selection_vectors_for_row(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
) -> tuple[list[Any], dict[str, Any]]:
    import torch

    context = _row_context(
        row,
        stimuli=stimuli,
        model=model,
        tokenizer=tokenizer,
        device=device,
        refresh_token_positions=refresh_token_positions,
        seed=seed,
    )
    source_activation, _ = _capture_activation(
        context["backbone"], context["module"], context["source_encoded"], context["source_union"]
    )
    target_activation, target_outputs = _capture_activation(
        context["backbone"], context["module"], context["target_encoded"], context["target_union"]
    )
    pre = _score_final_hidden(
        model,
        target_outputs.last_hidden_state[0, -1, :],
        context["target_token_ids"],
    )

    vectors: list[Any] = []
    answer_norms: list[float] = []
    raw_norms: list[float] = []
    for surface in context["surfaces"]:
        for source_pos, target_pos in zip(
            context["source_positions_by_surface"][surface],
            context["target_positions_by_surface"][surface],
        ):
            source_hidden = source_activation[:, context["source_offset"][source_pos], :]
            target_hidden = target_activation[:, context["target_offset"][target_pos], :]
            delta = source_hidden - target_hidden
            unit, _ = _projection_unit(
                model,
                context["target_token_ids"],
                pre,
                row["target_channel"],
                target_hidden,
                "target_answer_simplex_subspace",
                row["execution_id"],
                seed,
            )
            projected, answer_norm, raw_norm = _project_delta(
                delta,
                unit,
                "target_answer_simplex_subspace",
            )
            vector = projected.detach().to(dtype=torch.float32).cpu().reshape(-1)
            if float(torch.linalg.vector_norm(vector).item()) > 1e-6:
                vectors.append(vector)
            answer_norms.append(answer_norm)
            raw_norms.append(raw_norm)

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    fit_row = {
        "execution_id": row["execution_id"],
        "candidate_cell_id": row["candidate_cell_id"],
        "item_id": row["item_id"],
        "layer": row["layer"],
        "stage32_split": row.get("stage32_split", ""),
        "stage32_basis_group_id": row.get("stage32_basis_group_id", ""),
        "stage32_basis_rank": row.get("stage32_basis_rank", ""),
        "n_delta_vectors": len(vectors),
        "mean_answer_projected_delta_norm": _mean(answer_norms),
        "mean_raw_delta_norm": _mean(raw_norms),
        "evidence_tier": "real_selection_basis_fit_only",
    }
    return vectors, fit_row


def _fit_shared_basis(
    selection_rows: list[dict[str, str]],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
    basis_rank: int,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    import torch

    vectors: list[Any] = []
    fit_rows: list[dict[str, Any]] = []
    for row in selection_rows:
        row_vectors, fit_row = _selection_vectors_for_row(
            row,
            stimuli=stimuli,
            model=model,
            tokenizer=tokenizer,
            device=device,
            refresh_token_positions=refresh_token_positions,
            seed=seed,
        )
        vectors.extend(row_vectors)
        fit_rows.append(fit_row)
    if not vectors:
        raise RuntimeError("No Stage-32 selection vectors were available for basis fitting.")
    matrix = torch.stack(vectors, dim=0).to(dtype=torch.float32)
    norms = torch.linalg.vector_norm(matrix, dim=1, keepdim=True).clamp_min(1e-6)
    matrix = matrix / norms
    _, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
    effective_rank = min(int(basis_rank), int(vh.shape[0]))
    basis = vh[:effective_rank, :].contiguous()
    energy_total = float(torch.sum(singular_values**2).item())
    energy_captured = (
        float(torch.sum(singular_values[:effective_rank] ** 2).item()) / energy_total
        if energy_total > 0
        else 0.0
    )
    summary = {
        "mode": "real",
        "basis_group_id": selection_rows[0].get("stage32_basis_group_id", "") if selection_rows else "",
        "requested_rank": int(basis_rank),
        "effective_rank": effective_rank,
        "selection_rows_used": len(selection_rows),
        "selection_vectors_used": len(vectors),
        "energy_captured": energy_captured,
        "singular_values": [float(value) for value in singular_values[: min(10, len(singular_values))]],
        "allowed_now": (
            "The basis is fit only from selection target-arm answer-simplex-projected "
            "hidden deltas. Promotion depends on held-out evaluation rows."
        ),
        "forbidden_now": (
            "Selection-fit statistics alone are not mechanism evidence and cannot "
            "be used as the Stage-32 promotion result."
        ),
    }
    return basis, fit_rows, summary


def _random_basis_like(reference_basis: Any, execution_id: str, seed: int, device: str) -> Any:
    import torch

    rank, hidden_dim = int(reference_basis.shape[0]), int(reference_basis.shape[1])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_seed(execution_id, seed))
    matrix = torch.randn(hidden_dim, rank, generator=generator, dtype=torch.float32)
    basis, _ = torch.linalg.qr(matrix, mode="reduced")
    return basis.T.contiguous().to(device=device, dtype=torch.float32)


def _apply_shared_basis(delta: Any, basis: Any, residual: bool) -> tuple[Any, float, float]:
    import torch

    delta_f = delta.to(dtype=torch.float32)
    basis_f = basis.to(device=delta_f.device, dtype=torch.float32)
    coeff = delta_f @ basis_f.T
    projected = coeff @ basis_f
    applied = delta_f - projected if residual else projected
    applied_norm = float(torch.linalg.vector_norm(applied).detach().cpu().item())
    delta_norm = float(torch.linalg.vector_norm(delta_f).detach().cpu().item())
    return applied.to(dtype=delta.dtype), applied_norm, delta_norm


def _score_real_evaluation_row(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
    learned_basis: Any,
    basis_summary: dict[str, Any],
) -> dict[str, Any]:
    import torch

    context = _row_context(
        row,
        stimuli=stimuli,
        model=model,
        tokenizer=tokenizer,
        device=device,
        refresh_token_positions=refresh_token_positions,
        seed=seed,
    )
    source_activation, _ = _capture_activation(
        context["backbone"], context["module"], context["source_encoded"], context["source_union"]
    )
    with torch.inference_mode():
        target_outputs = context["backbone"](
            **context["target_encoded"],
            output_hidden_states=False,
            use_cache=False,
        )
    pre = _score_final_hidden(
        model,
        target_outputs.last_hidden_state[0, -1, :],
        context["target_token_ids"],
    )

    patch_type = _patch_type(row)
    row_basis = (
        _random_basis_like(learned_basis, row["execution_id"], seed, device)
        if patch_type == RANDOM_PATCH
        else learned_basis.to(device=device, dtype=torch.float32)
    )
    residual = patch_type == ORTHOGONAL_PATCH
    projection_norms: list[float] = []
    delta_norms: list[float] = []

    def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        source_on_device = source_activation.to(device=patched.device, dtype=patched.dtype)
        for surface in context["surfaces"]:
            for source_pos, target_pos in zip(
                context["source_positions_by_surface"][surface],
                context["target_positions_by_surface"][surface],
            ):
                target_hidden = patched[:, target_pos, :]
                delta = source_on_device[:, context["source_offset"][source_pos], :] - target_hidden
                applied, applied_norm, delta_norm = _apply_shared_basis(
                    delta,
                    row_basis,
                    residual=residual,
                )
                patched[:, target_pos, :] = target_hidden + applied
                projection_norms.append(applied_norm)
                delta_norms.append(delta_norm)
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = context["module"].register_forward_hook(patch_hook)
    with torch.inference_mode():
        patched_outputs = context["backbone"](
            **context["target_encoded"],
            output_hidden_states=False,
            use_cache=False,
        )
    handle.remove()
    post = _score_final_hidden(
        model,
        patched_outputs.last_hidden_state[0, -1, :],
        context["target_token_ids"],
    )
    extra = {
        "mean_applied_projection_norm": _mean(projection_norms),
        "mean_delta_norm": _mean(delta_norms),
        "readout_competitor_channel": "shared_answer_basis",
    }
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return _add_stage32_fields(
        _effect_metrics(row, pre, post, mode="real"),
        row,
        basis_summary,
        extra,
    )


def _run_real(
    selection_rows: list[dict[str, str]],
    evaluation_rows: list[dict[str, str]],
    stimuli: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], Any]:
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "stage32_shared_answer_interface_effects.partial.csv"
    final_effects_path = output_dir / "stage32_shared_answer_interface_effects.csv"

    model_args = SimpleNamespace(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
        max_memory=args.max_memory,
        offload_folder=args.offload_folder,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        no_direct_device_load=args.no_direct_device_load,
    )
    model, tokenizer, device = _load_model(model_args)
    learned_basis, fit_rows, basis_summary = _fit_shared_basis(
        selection_rows,
        stimuli=stimuli,
        model=model,
        tokenizer=tokenizer,
        device=device,
        refresh_token_positions=args.refresh_token_positions,
        seed=args.seed,
        basis_rank=args.basis_rank,
    )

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
            evaluation_rows = [row for row in evaluation_rows if row["execution_id"] not in seen]
            print(
                f"stage32 resume loaded {len(rows)} existing rows from {resume_path}; "
                f"{len(evaluation_rows)} evaluation rows remain",
                flush=True,
            )
            if not evaluation_rows:
                return rows, fit_rows, basis_summary, learned_basis

    for idx, plan_row in enumerate(evaluation_rows, start=1):
        rows.append(
            _score_real_evaluation_row(
                plan_row,
                stimuli=stimuli,
                model=model,
                tokenizer=tokenizer,
                device=device,
                refresh_token_positions=args.refresh_token_positions,
                seed=args.seed,
                learned_basis=learned_basis,
                basis_summary=basis_summary,
            )
        )
        if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint_path, rows)
        if args.progress_every > 0 and (idx == len(evaluation_rows) or idx % args.progress_every == 0):
            print(f"stage32 scored {idx}/{len(evaluation_rows)} evaluation rows", flush=True)
    if args.checkpoint_every > 0:
        _write_csv_atomic(checkpoint_path, rows)
    return rows, fit_rows, basis_summary, learned_basis


def _summary(effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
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
                row.get("stage32_split", ""),
            )
        ].append(row)
    out = []
    for (
        cell,
        arm,
        control_role,
        target,
        layer,
        direction,
        patch_type,
        split,
    ), group in sorted(groups.items()):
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
                "stage32_split": split,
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
                "stage32_basis_rank_effective": group[0].get("stage32_basis_rank_effective", ""),
                "stage32_basis_energy_captured": group[0].get("stage32_basis_energy_captured", ""),
                "stage32_selection_rows_used": group[0].get("stage32_selection_rows_used", ""),
                "stage32_selection_vectors_used": group[0].get("stage32_selection_vectors_used", ""),
                "evidence_tier": group[0]["evidence_tier"],
            }
        )
    return out


def _decision(
    effect_rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    fit_rows: list[dict[str, Any]],
    basis_summary: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    candidate_rows = [
        row for row in summary if row["stage20_subspace_patch_type"] == TARGET_PATCH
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
            "stage32_mock_shared_answer_interface_runner_passed_not_evidence"
            if mode == "mock"
            else "stage32_shared_answer_interface_outputs_ready"
        ),
        "readiness": "mock_smoke_only" if mode == "mock" else "real_shared_basis_outputs",
        "mode": mode,
        "n_selection_fit_rows": len(fit_rows),
        "n_effect_rows": len(effect_rows),
        "n_summary_rows": len(summary),
        "basis_summary": basis_summary,
        "candidate_cells": sorted({row["candidate_cell_id"] for row in summary}),
        "layers": sorted({row["layer"] for row in summary}, key=lambda value: int(value)),
        "patch_types": sorted({row["stage20_subspace_patch_type"] for row in summary}),
        "best_candidate_row": best,
        "allowed_now": (
            "This validates Stage-32 runner wiring only; mock shared-basis effects are not evidence."
            if mode == "mock"
            else "Use these outputs only through the Stage-32 audit: the selection split fits the shared basis, and held-out evaluation rows decide promotion."
        ),
        "forbidden_now": (
            "Do not claim shared answer-interface mediation from mock output."
            if mode == "mock"
            else "Do not claim shared answer-interface mediation before the full Stage-32 audit passes coverage and controls."
        ),
    }


def _markdown(
    decision: dict[str, Any],
    summary: list[dict[str, Any]],
    basis_summary: dict[str, Any],
) -> str:
    lines = [
        "# Stage-32 Shared Answer-Interface Basis Runner Report",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Mode: `{decision['mode']}`",
        f"- Selection fit rows: `{decision['n_selection_fit_rows']}`",
        f"- Effect rows: `{decision['n_effect_rows']}`",
        f"- Summary rows: `{decision['n_summary_rows']}`",
        f"- Basis rank: `{basis_summary.get('effective_rank', '')}`",
        f"- Basis energy captured: `{basis_summary.get('energy_captured', '')}`",
        "",
        "## Summary",
        "",
        "| cell | layer | split | patch type | n | budget | argmax | leak | projection norm | delta norm |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {candidate_cell_id} | {layer} | {stage32_split} | {stage20_subspace_patch_type} | {n} | "
            "{mean_signed_budget_effect} | {expected_argmax_success_rate} | "
            "{off_policy_leak_rate} | {mean_applied_projection_norm} | {mean_delta_norm} |".format(**row)
        )
    lines.extend(["", "## Claim Boundary", "", decision["allowed_now"], "", decision["forbidden_now"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-32 shared answer-interface basis interventions.")
    parser.add_argument(
        "--plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage32_shared_answer_interface_basis_plan.csv"
        ),
    )
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/stage23_heldout_items_qwen25_7b_20260710/stimuli_heldout_40items.jsonl",
    )
    parser.add_argument("--output-dir", default="runs/stage32_shared_answer_interface_basis_qwen25_7b_20260711")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--device-map", default="single", choices=["single", "auto", "cpu"])
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--offload-folder", default="")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--no-direct-device-load", action="store_true")
    parser.add_argument("--refresh-token-positions", action="store_true")
    parser.add_argument("--basis-rank", type=int, default=3)
    parser.add_argument("--max-selection-rows", type=int, default=None)
    parser.add_argument("--max-evaluation-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_rows = _read_csv(args.plan)
    selection_rows, evaluation_rows = _partition_rows(plan_rows, args)
    if not selection_rows:
        raise SystemExit("No Stage-32 selection rows selected.")
    if not evaluation_rows:
        raise SystemExit("No Stage-32 evaluation rows selected.")

    learned_basis = None
    if args.mock:
        effect_rows, fit_rows, basis_summary = _run_mock(
            selection_rows,
            evaluation_rows,
            seed=args.seed,
            basis_rank=args.basis_rank,
        )
        mode = "mock"
    else:
        stimuli = _read_stimuli(args.stimuli_jsonl)
        effect_rows, fit_rows, basis_summary, learned_basis = _run_real(
            selection_rows,
            evaluation_rows,
            stimuli=stimuli,
            args=args,
        )
        mode = "real"

    summary = _summary(effect_rows)
    decision = _decision(effect_rows, summary, fit_rows, basis_summary, mode)
    _write_csv(output_dir / "stage32_shared_basis_fit.csv", fit_rows)
    _write_csv(output_dir / "stage32_shared_answer_interface_effects.csv", effect_rows)
    _write_csv(output_dir / "stage32_shared_answer_interface_summary.csv", summary)
    _write_json(output_dir / "stage32_shared_basis_summary.json", basis_summary)
    _write_json(output_dir / "stage32_shared_answer_interface_decision.json", decision)
    _write_text(
        output_dir / "stage32_shared_answer_interface_report.md",
        _markdown(decision, summary, basis_summary),
    )
    if learned_basis is not None:
        import torch

        torch.save(
            {
                "basis": learned_basis.cpu(),
                "basis_summary": basis_summary,
            },
            output_dir / "stage32_shared_answer_interface_basis.pt",
        )
    print(f"wrote Stage-32 shared answer-interface run to {output_dir}")


if __name__ == "__main__":
    main()
