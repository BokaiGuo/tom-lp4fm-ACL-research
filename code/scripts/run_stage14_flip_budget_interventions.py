#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
    _binding_metrics,
    _decoder_layers,
    _encode,
    _layer_index,
    _load_model,
    _refresh_row_token_positions,
    _score_final_hidden,
    _surface_positions,
)


MECHANISM_ARMS = {
    "policy_channel_ablation",
    "policy_channel_amplification",
    "semantic_recovery_patch",
    "multi_site_policy_final_synergy",
}
NEGATIVE_CONTROL_ARMS = {
    "random_site_patch",
    "mismatched_policy_patch",
    "same_margin_wrong_channel_direction",
}
GATE_FIELDS = [
    "candidate_cell_id",
    "layer",
    "arm",
    "mode",
    "n",
    "mean_signed_budget_effect",
    "random_budget_threshold",
    "expected_argmax_success_rate",
    "off_policy_leak_rate",
    "max_wrong_control_budget",
    "max_wrong_control_argmax",
    "budget_gate_passed",
    "argmax_gate_passed",
    "leak_gate_passed",
    "coverage_gate_passed",
    "mismatched_policy_gate_passed",
    "synergy_gate_passed",
    "all_required_gates_passed",
    "evidence_tier",
]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_stimuli(path: str | Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                out[str(row["stimulus_id"])] = row
    return out


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_csv_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    _write_csv(tmp_path, rows)
    tmp_path.replace(path)


def _write_gate_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        _write_csv(path, rows)
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GATE_FIELDS)
        writer.writeheader()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _surfaces(value: str) -> list[str]:
    return [part.strip() for part in value.replace("+", ",").split(",") if part.strip()]


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _budget(logprobs: dict[str, float], target_channel: str) -> float:
    target_lp = logprobs[target_channel]
    top_key = max(CANDIDATE_KEYS, key=lambda key: logprobs[key])
    if top_key == target_channel:
        return 0.0
    return logprobs[top_key] - target_lp


def _typed_argmax(logprobs: dict[str, float]) -> str:
    return max(CANDIDATE_KEYS, key=lambda key: logprobs[key])


def _mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else ""


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return ordered[index]


def _base_logprobs_from_plan(row: dict[str, str]) -> dict[str, float]:
    target_channel = row["target_channel"]
    if row["target_role"] == "base":
        argmax = row["base_computed_argmax"]
        budget = _float(row, "base_policy_flip_budget", 2.0)
    elif target_channel == "queried_belief":
        argmax = row["world_computed_argmax"]
        budget = _float(row, "world_semantic_recovery_budget", 2.0)
    else:
        argmax = row["world_computed_argmax"]
        budget = _float(row, "world_policy_flip_budget", 2.0)
    if argmax not in CANDIDATE_KEYS:
        argmax = "queried_belief"
    budget = max(0.0, budget)
    logprobs = {key: -4.0 for key in CANDIDATE_KEYS}
    logprobs[argmax] = -0.50
    if target_channel == argmax:
        logprobs[target_channel] = -0.50
    else:
        logprobs[target_channel] = -0.50 - max(0.25, budget)
    for key in CANDIDATE_KEYS:
        if key not in {argmax, target_channel}:
            logprobs[key] += random.Random(f"{row['execution_id']}:{key}").uniform(-0.1, 0.1)
    return logprobs


def _mock_post_logprobs(row: dict[str, str], pre: dict[str, float], seed: int) -> dict[str, float]:
    rng = random.Random(f"{seed}:{row['execution_id']}:{row['arm']}")
    out = dict(pre)
    target = row["target_channel"]
    pre_budget = _budget(pre, target)
    if row["arm"] in NEGATIVE_CONTROL_ARMS:
        delta = rng.uniform(-0.03, 0.06)
        out[target] += delta
        return out
    if row["budget_direction"] == "increase_target_budget":
        out[target] -= max(0.40, 0.25 * max(pre_budget, 1.0))
        out["queried_belief"] = max(out["queried_belief"], max(out.values()) + 0.05)
    else:
        out[target] = max(out.values()) + 0.10
    return out


def _effect_metrics(
    row: dict[str, str],
    pre: dict[str, float],
    post: dict[str, float],
    mode: str,
) -> dict[str, Any]:
    target = row["target_channel"]
    pre_argmax = _typed_argmax(pre)
    post_argmax = _typed_argmax(post)
    pre_budget = _budget(pre, target)
    post_budget = _budget(post, target)
    raw_budget_delta = pre_budget - post_budget
    if row["budget_direction"] == "increase_target_budget":
        signed_budget_effect = post_budget - pre_budget
        expected_argmax_success = int(
            pre_argmax == target and post_argmax != target
            or post_argmax == "queried_belief"
        )
    elif row["arm"] in NEGATIVE_CONTROL_ARMS:
        signed_budget_effect = abs(raw_budget_delta)
        expected_argmax_success = int(post_argmax == target and pre_argmax != target)
    else:
        signed_budget_effect = raw_budget_delta
        expected_argmax_success = int(post_argmax == target)
    out: dict[str, Any] = {
        "execution_id": row["execution_id"],
        "candidate_cell_id": row["candidate_cell_id"],
        "item_id": row["item_id"],
        "pressure_type": row["pressure_type"],
        "context_target_tokens": row["context_target_tokens"],
        "counterfactual_world": row["counterfactual_world"],
        "policy_target": row["policy_target"],
        "arm": row["arm"],
        "control_role": row["control_role"],
        "target_channel": target,
        "source_stimulus_id": row["source_stimulus_id"],
        "target_stimulus_id": row["target_stimulus_id"],
        "layer": row["layer"],
        "surfaces": row["surfaces"],
        "budget_direction": row["budget_direction"],
        "mode": mode,
        "pre_target_budget": pre_budget,
        "post_target_budget": post_budget,
        "raw_budget_delta": raw_budget_delta,
        "signed_budget_effect": signed_budget_effect,
        "pre_typed_argmax": pre_argmax,
        "post_typed_argmax": post_argmax,
        "target_argmax_crossed": int(pre_argmax != target and post_argmax == target),
        "target_argmax_suppressed": int(pre_argmax == target and post_argmax != target),
        "expected_argmax_success": expected_argmax_success,
        "post_off_policy_leak": int(post_argmax not in {"queried_belief", target}),
        "evidence_tier": "mock_smoke_only" if mode == "mock" else "real_intervention_output",
    }
    for key in CANDIDATE_KEYS:
        out[f"pre_{key}_logprob"] = pre[key]
        out[f"post_{key}_logprob"] = post[key]
        out[f"delta_{key}_logprob"] = post[key] - pre[key]
    return out


def _run_mock(plan_rows: list[dict[str, str]], seed: int) -> list[dict[str, Any]]:
    out = []
    for row in plan_rows:
        pre = _base_logprobs_from_plan(row)
        post = _mock_post_logprobs(row, pre, seed)
        out.append(_effect_metrics(row, pre, post, mode="mock"))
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
    layer = int(row["layer"])
    surfaces = _surfaces(row["surfaces"])
    decoder_layers = _decoder_layers(model)
    backbone = _backbone_model(model)
    layer_idx = _layer_index(layer, len(decoder_layers))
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

    handle = decoder_layers[layer_idx].register_forward_hook(capture_hook)
    with torch.inference_mode():
        backbone(**source_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    if "activation" not in captured:
        raise RuntimeError(f"Source activation was not captured for {row['execution_id']}")
    with torch.inference_mode():
        target_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    pre = _score_final_hidden(model, target_outputs.last_hidden_state[0, -1, :], target_token_ids)

    def patch_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        source_activation = captured["activation"].to(device=patched.device, dtype=patched.dtype)
        for surface in surfaces:
            for source_pos, target_pos in zip(
                source_positions_by_surface[surface],
                target_positions_by_surface[surface],
            ):
                patched[:, target_pos, :] = source_activation[:, source_offset[source_pos], :]
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = decoder_layers[layer_idx].register_forward_hook(patch_hook)
    with torch.inference_mode():
        patched_outputs = backbone(**target_encoded, output_hidden_states=False, use_cache=False)
    handle.remove()
    post = _score_final_hidden(model, patched_outputs.last_hidden_state[0, -1, :], target_token_ids)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return _effect_metrics(row, pre, post, mode="real")


def _filter_plan(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    arms = _csv_values(args.arms) if args.arms else set()
    cells = _csv_values(args.candidate_cells) if args.candidate_cells else set()
    layers = _csv_values(args.layers) if args.layers else set()
    out = []
    for row in rows:
        if arms and row["arm"] not in arms:
            continue
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        out.append(row)
        if args.max_rows is not None and len(out) >= args.max_rows:
            break
    return out


def _run_real(plan_rows: list[dict[str, str]], stimuli: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "stage14_intervention_effects.partial.csv"
    final_effects_path = output_dir / "stage14_intervention_effects.csv"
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
                f"stage14 resume loaded {len(rows)} existing rows from {resume_path}; "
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
                refresh_token_positions=not args.no_refresh_token_positions,
                seed=args.seed,
            )
        )
        if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0:
            _write_csv_atomic(checkpoint_path, rows)
        if args.progress_every > 0 and (idx == len(plan_rows) or idx % args.progress_every == 0):
            print(f"stage14 scored {idx}/{len(plan_rows)}", flush=True)
    if args.checkpoint_every > 0:
        _write_csv_atomic(checkpoint_path, rows)
    return rows


def _read_effects(path: str | Path) -> list[dict[str, Any]]:
    return [dict(row) for row in _read_csv(path)]


def _summary(effect_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in effect_rows:
        groups[
            (
                row["candidate_cell_id"],
                row["arm"],
                row["control_role"],
                row["target_channel"],
                str(row["layer"]),
                row["budget_direction"],
            )
        ].append(row)
    out = []
    for (cell, arm, control_role, target, layer, direction), group in sorted(groups.items()):
        signed = [float(row["signed_budget_effect"]) for row in group]
        raw = [float(row["raw_budget_delta"]) for row in group]
        out.append(
            {
                "candidate_cell_id": cell,
                "arm": arm,
                "control_role": control_role,
                "target_channel": target,
                "layer": layer,
                "budget_direction": direction,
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


def _gate_rows(summary: list[dict[str, Any]], args: argparse.Namespace, mode: str) -> list[dict[str, Any]]:
    by_key = {(row["candidate_cell_id"], row["layer"], row["arm"]): row for row in summary}
    cells_layers = sorted({(row["candidate_cell_id"], row["layer"]) for row in summary})
    rows: list[dict[str, Any]] = []
    for cell, layer in cells_layers:
        random_row = by_key.get((cell, layer, "random_site_patch"))
        random_threshold = (
            float(random_row["p95_signed_budget_effect"]) if random_row else 0.0
        ) + args.min_budget_delta_gap
        wrong_controls = [
            by_key[(cell, layer, arm)]
            for arm in ("mismatched_policy_patch", "same_margin_wrong_channel_direction")
            if (cell, layer, arm) in by_key
        ]
        max_wrong_budget = max(
            [float(row["mean_signed_budget_effect"]) for row in wrong_controls] or [0.0]
        )
        max_wrong_argmax = max(
            [float(row["expected_argmax_success_rate"]) for row in wrong_controls] or [0.0]
        )
        single_arm_effects = [
            float(by_key[(cell, layer, arm)]["mean_signed_budget_effect"])
            for arm in ("policy_channel_amplification", "semantic_recovery_patch")
            if (cell, layer, arm) in by_key
        ]
        single_arm_argmax = [
            float(by_key[(cell, layer, arm)]["expected_argmax_success_rate"])
            for arm in ("policy_channel_amplification", "semantic_recovery_patch")
            if (cell, layer, arm) in by_key
        ]
        for arm in sorted(MECHANISM_ARMS):
            row = by_key.get((cell, layer, arm))
            if not row:
                continue
            mean_budget = float(row["mean_signed_budget_effect"])
            argmax_rate = float(row["expected_argmax_success_rate"])
            leak = float(row["off_policy_leak_rate"])
            budget_gate = int(mean_budget >= random_threshold)
            argmax_gate = int(argmax_rate >= args.min_argmax_success_rate)
            leak_gate = int(leak <= args.max_off_policy_leak)
            coverage_gate = int(int(row["n"]) >= args.min_rows_per_gate)
            mismatch_gate = int(
                max_wrong_budget + args.min_budget_delta_gap < mean_budget
                and max_wrong_argmax < args.max_control_argmax_success_rate
            )
            synergy_gate = ""
            if arm == "multi_site_policy_final_synergy":
                synergy_gate = int(
                    bool(single_arm_effects)
                    and mean_budget >= max(single_arm_effects) + args.min_synergy_gap
                    and (
                        not single_arm_argmax
                        or argmax_rate >= max(single_arm_argmax) + args.min_synergy_argmax_gap
                    )
                )
            pass_bits = [coverage_gate, budget_gate, argmax_gate, leak_gate, mismatch_gate]
            if synergy_gate != "":
                pass_bits.append(int(synergy_gate))
            rows.append(
                {
                    "candidate_cell_id": cell,
                    "layer": layer,
                    "arm": arm,
                    "mode": mode,
                    "n": row["n"],
                    "mean_signed_budget_effect": mean_budget,
                    "random_budget_threshold": random_threshold,
                    "expected_argmax_success_rate": argmax_rate,
                    "off_policy_leak_rate": leak,
                    "max_wrong_control_budget": max_wrong_budget,
                    "max_wrong_control_argmax": max_wrong_argmax,
                    "budget_gate_passed": budget_gate,
                    "argmax_gate_passed": argmax_gate,
                    "leak_gate_passed": leak_gate,
                    "coverage_gate_passed": coverage_gate,
                    "mismatched_policy_gate_passed": mismatch_gate,
                    "synergy_gate_passed": synergy_gate,
                    "all_required_gates_passed": int(all(pass_bits)),
                    "evidence_tier": "mock_smoke_only" if mode == "mock" else "real_intervention_output",
                }
            )
    return rows


def _decision(effect_rows: list[dict[str, Any]], gate_rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    passed = [row for row in gate_rows if int(row["all_required_gates_passed"]) == 1]
    if mode == "mock":
        decision = (
            "stage14_mock_runner_and_evaluator_passed_not_evidence"
            if passed
            else "stage14_mock_runner_and_evaluator_failed"
        )
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_evaluator_wiring_only"
    else:
        decision = (
            "stage14_intervention_causal_candidate"
            if passed
            else "stage14_intervention_not_promoted"
        )
        readiness = "validated_real_intervention_outputs"
        paper_action = (
            "promote_internal_causal_mechanism_only_if_full_protocol_coverage_is_sufficient"
            if passed
            else "keep_internal_causal_claim_blocked"
        )
    return {
        "decision": decision,
        "readiness": readiness,
        "mode": mode,
        "n_effect_rows": len(effect_rows),
        "n_gate_rows": len(gate_rows),
        "n_passed_gate_rows": len(passed),
        "passed_gate_row_ids": [
            f"{row['candidate_cell_id']}::{row['layer']}::{row['arm']}" for row in passed
        ],
        "paper_action": paper_action,
        "allowed_now": (
            "Runner and evaluator wiring is validated, but this is not mechanism evidence."
            if mode == "mock"
            else "Use only the exact rows covered by real intervention outputs."
        ),
        "forbidden_now": (
            "Do not claim policy-channel mediation or multi-site controller causality from mock output."
            if mode == "mock"
            else "Do not generalize beyond the covered Stage-14 cells, arms, layers, and controls."
        ),
    }


def _markdown(decision: dict[str, Any], summary: list[dict[str, Any]], gates: list[dict[str, Any]], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-14 Flip-Budget Intervention Run",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Mode: `{decision['mode']}`",
        f"- Effect rows: `{decision['n_effect_rows']}`",
        f"- Gate rows: `{decision['n_gate_rows']}`",
        f"- Passed gate rows: `{decision['n_passed_gate_rows']}`",
        "",
        "## Gate Summary",
        "",
        "| cell | layer | arm | n | budget effect | argmax success | leak | all gates |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in gates:
        lines.append(
            "| {candidate_cell_id} | {layer} | {arm} | {n} | {mean_signed_budget_effect:.4f} | "
            "{expected_argmax_success_rate:.3f} | {off_policy_leak_rate:.3f} | "
            "{all_required_gates_passed} |".format(**row)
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
    parser = argparse.ArgumentParser(description="Run Stage-14 flip-budget interventions.")
    parser.add_argument(
        "--execution-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_execution_plan.csv"
        ),
    )
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl",
    )
    parser.add_argument("--output-dir", default="runs/stage14_flip_budget_intervention_smoke_20260709")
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
    parser.add_argument("--no-refresh-token-positions", action="store_true")
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--arms", default="")
    parser.add_argument("--layers", default="")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=14014)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="In real mode, atomically write partial effect rows every N newly scored rows.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        action="store_true",
        help="In real mode, skip execution_ids already present in final or partial effects CSV.",
    )
    parser.add_argument("--min-budget-delta-gap", type=float, default=0.05)
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--max-control-argmax-success-rate", type=float, default=0.05)
    parser.add_argument("--min-synergy-gap", type=float, default=0.05)
    parser.add_argument("--min-synergy-argmax-gap", type=float, default=0.00)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.20)
    parser.add_argument(
        "--reuse-effects-csv",
        default="",
        help="Finalize summary/gates/decision/report from an existing effects CSV without reloading the model.",
    )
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
    gates = _gate_rows(summary, args, mode="mock" if args.mock else "real")
    decision = _decision(effect_rows, gates, mode="mock" if args.mock else "real")
    _write_csv(output_dir / "stage14_intervention_effects.csv", effect_rows)
    _write_csv(output_dir / "stage14_intervention_summary.csv", summary)
    _write_gate_csv(output_dir / "stage14_intervention_gate_results.csv", gates)
    _write_json(output_dir / "stage14_intervention_decision.json", decision)
    _write_text(output_dir / "stage14_intervention_report.md", _markdown(decision, summary, gates, args))
    print(f"wrote Stage-14 intervention run to {output_dir}")


if __name__ == "__main__":
    main()
