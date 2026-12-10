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
    NEGATIVE_CONTROL_ARMS,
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
from run_stage17_component_writer_interventions import _component_module  # noqa: E402


def _read_effects(path: str | Path) -> list[dict[str, Any]]:
    return [dict(row) for row in _read_csv(path)]


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _patch_sites(row: dict[str, str]) -> list[dict[str, str]]:
    raw = row.get("patch_sites_json", "")
    if not raw:
        component = row.get("component", "block_output")
        layer = row.get("source_plan_layer", row.get("layer", ""))
        return [{"layer": layer, "component": component}]
    sites = json.loads(raw)
    return [
        {"layer": str(site["layer"]), "component": str(site["component"])}
        for site in sites
    ]


def _bundle_name(row: dict[str, Any]) -> str:
    return str(row.get("component_bundle", "") or row.get("arm", ""))


def _component_mock_post(row: dict[str, str], pre: dict[str, float], seed: int) -> dict[str, float]:
    """Mock-only bundled behavior: validates wiring, never evidence."""
    if row["arm"] in NEGATIVE_CONTROL_ARMS:
        rng = random.Random(f"{seed}:{row['execution_id']}:{row.get('component_bundle','')}:control")
        out = dict(pre)
        out[row["target_channel"]] += rng.uniform(-0.02, 0.05)
        return out
    full = _mock_post_logprobs(row, pre, seed)
    n_sites = max(1, len(_patch_sites(row)))
    factor = min(1.05, 0.38 + 0.22 * n_sites)
    return {key: pre[key] + factor * (full[key] - pre[key]) for key in pre}


def _add_bundle_fields(effect: dict[str, Any], row: dict[str, str]) -> dict[str, Any]:
    out = dict(effect)
    out["component_bundle"] = row.get("component_bundle", "")
    out["patch_sites_json"] = row.get("patch_sites_json", "")
    out["reference_layer"] = row.get("reference_layer", "")
    out["source_plan_layer"] = row.get("source_plan_layer", "")
    return out


def _run_mock(plan_rows: list[dict[str, str]], seed: int) -> list[dict[str, Any]]:
    out = []
    for row in plan_rows:
        pre = _base_logprobs_from_plan(row)
        post = _component_mock_post(row, pre, seed)
        out.append(_add_bundle_fields(_effect_metrics(row, pre, post, mode="mock"), row))
    return out


def _score_real_row(
    row: dict[str, str],
    stimuli: dict[str, dict[str, Any]],
    model: Any,
    tokenizer: Any,
    device: str,
    refresh_token_positions: bool,
    seed: int,
) -> dict[str, Any]:
    import torch

    source = dict(stimuli[row["source_stimulus_id"]])
    target = dict(stimuli[row["target_stimulus_id"]])
    if refresh_token_positions:
        source = _refresh_row_token_positions(source, tokenizer)
        target = _refresh_row_token_positions(target, tokenizer)

    surfaces = _surfaces(row["surfaces"])
    sites = _patch_sites(row)
    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    site_modules: list[tuple[str, Any]] = []
    for idx, site in enumerate(sites):
        layer_idx = _layer_index(int(site["layer"]), len(decoder_layers))
        module = _component_module(decoder_layers[layer_idx], site["component"])
        site_key = f"{idx}:{site['layer']}:{site['component']}"
        site_modules.append((site_key, module))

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

    def make_capture(site_key: str):
        def capture_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured[site_key] = hidden[:, source_union, :].detach()

        return capture_hook

    handles = [
        module.register_forward_hook(make_capture(site_key))
        for site_key, module in site_modules
    ]
    with torch.inference_mode():
        backbone(**source_encoded, output_hidden_states=False, use_cache=False)
    for handle in handles:
        handle.remove()
    missing = [site_key for site_key, _module in site_modules if site_key not in captured]
    if missing:
        raise RuntimeError(f"Source bundled activations were not captured for {row['execution_id']}: {missing}")

    with torch.inference_mode():
        target_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    pre = _score_final_hidden(model, target_outputs.last_hidden_state[0, -1, :], target_token_ids)

    def make_patch(site_key: str):
        def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            patched = hidden.clone()
            source_activation = captured[site_key].to(device=patched.device, dtype=patched.dtype)
            for surface in surfaces:
                for source_pos, target_pos in zip(
                    source_positions_by_surface[surface],
                    target_positions_by_surface[surface],
                ):
                    patched[:, target_pos, :] = source_activation[:, source_offset[source_pos], :]
            if isinstance(output, tuple):
                return (patched, *output[1:])
            return patched

        return patch_hook

    handles = [
        module.register_forward_hook(make_patch(site_key))
        for site_key, module in site_modules
    ]
    with torch.inference_mode():
        patched_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    for handle in handles:
        handle.remove()
    post = _score_final_hidden(model, patched_outputs.last_hidden_state[0, -1, :], target_token_ids)

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return _add_bundle_fields(_effect_metrics(row, pre, post, mode="real"), row)


def _filter_plan(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = {part.strip() for part in args.candidate_cells.split(",") if part.strip()}
    bundles = {part.strip() for part in args.bundles.split(",") if part.strip()}
    arms = {part.strip() for part in args.arms.split(",") if part.strip()}
    out = []
    for row in rows:
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if bundles and row.get("component_bundle", "") not in bundles:
            continue
        if arms and row["arm"] not in arms:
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
    checkpoint_path = output_dir / "stage18_distributed_effects.partial.csv"
    final_effects_path = output_dir / "stage18_distributed_effects.csv"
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
                f"stage18 resume loaded {len(rows)} existing rows from {resume_path}; "
                f"{len(plan_rows)} rows remain",
                flush=True,
            )
            if not plan_rows:
                return rows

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
            )
        )
        if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint_path, rows)
        if args.progress_every > 0 and (idx == len(plan_rows) or idx % args.progress_every == 0):
            print(f"stage18 scored {idx}/{len(plan_rows)}", flush=True)
    if args.checkpoint_every > 0:
        _write_csv_atomic(checkpoint_path, rows)
    return rows


def _summary(effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in effect_rows:
        groups[
            (
                row["candidate_cell_id"],
                row["arm"],
                row["control_role"],
                row["target_channel"],
                row["budget_direction"],
                _bundle_name(row),
            )
        ].append(row)
    out = []
    for (cell, arm, control_role, target, direction, bundle), group in sorted(groups.items()):
        signed = [float(row["signed_budget_effect"]) for row in group]
        raw = [float(row["raw_budget_delta"]) for row in group]
        out.append(
            {
                "candidate_cell_id": cell,
                "arm": arm,
                "control_role": control_role,
                "target_channel": target,
                "layer": "bundle",
                "budget_direction": direction,
                "component_bundle": bundle,
                "patch_sites_json": group[0].get("patch_sites_json", ""),
                "reference_layer": group[0].get("reference_layer", ""),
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
                "evidence_tier": effect_rows[0]["evidence_tier"],
            }
        )
    return out


def _decision(effect_rows: list[dict[str, Any]], summary: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    candidate_rows = [
        row for row in summary if row["control_role"] == "distributed_writer_candidate"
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
            "stage18_mock_distributed_runner_passed_not_evidence"
            if mode == "mock"
            else "stage18_distributed_writer_outputs_ready"
        ),
        "readiness": "mock_smoke_only" if mode == "mock" else "real_distributed_writer_outputs",
        "mode": mode,
        "n_effect_rows": len(effect_rows),
        "n_summary_rows": len(summary),
        "candidate_cells": sorted({row["candidate_cell_id"] for row in summary}),
        "component_bundles": sorted({_bundle_name(row) for row in summary}),
        "best_candidate_row": best,
        "allowed_now": (
            "This validates Stage-18 bundled runner wiring only; mock bundle effects are not evidence."
            if mode == "mock"
            else "Use these outputs only through the Stage-18 audit against Stage-16 final-token-only effects, Stage-17 single-component effects, and wrong-channel bundle controls."
        ),
        "forbidden_now": (
            "Do not claim distributed-writer causality from mock output."
            if mode == "mock"
            else "Do not claim distributed-writer causality before full audit coverage and controls pass."
        ),
    }


def _markdown(decision: dict[str, Any], summary: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-18 Distributed Final-Token Writer Run",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Mode: `{decision['mode']}`",
        f"- Effect rows: `{decision['n_effect_rows']}`",
        f"- Summary rows: `{decision['n_summary_rows']}`",
        "",
        "## Bundle Summary",
        "",
        "| cell | bundle | arm | n | budget effect | argmax success | leak |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {candidate_cell_id} | {component_bundle} | {arm} | {n} | "
            "{mean_signed_budget_effect:.4f} | {expected_argmax_success_rate:.3f} | "
            "{off_policy_leak_rate:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
            "## Inputs",
            "",
            f"- Execution plan: `{args.execution_plan}`",
            f"- Stimuli JSONL: `{args.stimuli_jsonl}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-18 distributed final-token writer interventions.")
    parser.add_argument(
        "--execution-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage18_distributed_writer_plan.csv"
        ),
    )
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl",
    )
    parser.add_argument("--output-dir", default="runs/stage18_distributed_writer_full_20260710")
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
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--bundles", default="")
    parser.add_argument("--arms", default="")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=18018)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--resume-from-checkpoint", action="store_true")
    parser.add_argument("--reuse-effects-csv", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_effects_csv:
        effect_rows = _read_effects(args.reuse_effects_csv)
    else:
        plan_rows = _filter_plan(_read_csv(args.execution_plan), args)
        if not plan_rows:
            raise SystemExit("No execution-plan rows remain after filters.")
        if args.mock:
            effect_rows = _run_mock(plan_rows, args.seed)
        else:
            stimuli = _read_stimuli(args.stimuli_jsonl)
            effect_rows = _run_real(plan_rows, stimuli, args)
    summary = _summary(effect_rows)
    decision = _decision(effect_rows, summary, mode="mock" if args.mock else "real")
    _write_csv(output_dir / "stage18_distributed_effects.csv", effect_rows)
    _write_csv(output_dir / "stage18_distributed_summary.csv", summary)
    _write_json(output_dir / "stage18_distributed_decision.json", decision)
    _write_text(output_dir / "stage18_distributed_report.md", _markdown(decision, summary, args))
    print(f"wrote Stage-18 distributed-writer run to {output_dir}")


if __name__ == "__main__":
    main()
