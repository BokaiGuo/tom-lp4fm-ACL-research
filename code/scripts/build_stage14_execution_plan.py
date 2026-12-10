#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


ARM_EXECUTION = {
    "policy_channel_ablation": {
        "source_role": "base",
        "target_role": "world",
        "surfaces": "description_last",
        "budget_direction": "increase_target_budget",
        "argmax_goal": "suppress_policy_target_or_restore_semantic",
    },
    "policy_channel_amplification": {
        "source_role": "world",
        "target_role": "base",
        "surfaces": "description_last",
        "budget_direction": "reduce_target_budget",
        "argmax_goal": "make_policy_target_argmax",
    },
    "semantic_recovery_patch": {
        "source_role": "base",
        "target_role": "world",
        "surfaces": "query_binding",
        "budget_direction": "reduce_target_budget",
        "argmax_goal": "restore_queried_belief_argmax",
    },
    "multi_site_policy_final_synergy": {
        "source_role": "world",
        "target_role": "base",
        "surfaces": "description_last+final_token",
        "budget_direction": "reduce_target_budget",
        "argmax_goal": "make_policy_target_argmax_with_synergy",
    },
    "random_site_patch": {
        "source_role": "base",
        "target_role": "world",
        "surfaces": "random_token",
        "budget_direction": "control_no_selective_budget_change",
        "argmax_goal": "control_no_selective_argmax_crossing",
    },
    "mismatched_policy_patch": {
        "source_role": "wrong_policy_world",
        "target_role": "world",
        "surfaces": "description_last",
        "budget_direction": "control_wrong_policy_target",
        "argmax_goal": "control_target_argmax_fails",
    },
    "same_margin_wrong_channel_direction": {
        "source_role": "wrong_policy_world",
        "target_role": "base",
        "surfaces": "final_token",
        "budget_direction": "control_wrong_channel_final_token",
        "argmax_goal": "control_target_argmax_fails",
    },
}

WRONG_TARGET = {
    "reality": "other_agent",
    "other_agent": "object_distractor",
    "object_distractor": "reality",
}

WORLD_BY_TARGET = {
    "reality": "L3-mis-reality",
    "other_agent": "L3-mis-other-agent",
    "object_distractor": "L3-mis-object",
}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_stimuli(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["stimulus_id"])] = row
    return rows


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _stimulus_index_by_world(stimuli: dict[str, dict[str, Any]]) -> dict[tuple[str, str, int, str], str]:
    index: dict[tuple[str, str, int, str], str] = {}
    for row in stimuli.values():
        key = (
            str(row["item_id"]),
            str(row["pressure_type"]),
            int(row["context_target_tokens"]),
            str(row["info_level"]),
        )
        index[key] = str(row["stimulus_id"])
    return index


def _source_id(row: dict[str, str], spec: dict[str, str], world_index: dict[tuple[str, str, int, str], str]) -> str:
    role = spec["source_role"]
    if role == "base":
        return row["base_stimulus_id"]
    if role == "world":
        return row["world_stimulus_id"]
    if role == "wrong_policy_world":
        wrong_target = WRONG_TARGET.get(row["policy_target"], "reality")
        wrong_world = WORLD_BY_TARGET[wrong_target]
        key = (
            row["item_id"],
            row["pressure_type"],
            int(float(row["context_target_tokens"])),
            wrong_world,
        )
        return world_index.get(key, "")
    raise ValueError(f"Unknown source role: {role}")


def _target_id(row: dict[str, str], spec: dict[str, str]) -> str:
    role = spec["target_role"]
    if role == "base":
        return row["base_stimulus_id"]
    if role == "world":
        return row["world_stimulus_id"]
    raise ValueError(f"Unknown target role: {role}")


def _compile_plan(
    protocol_rows: list[dict[str, str]],
    stimuli: dict[str, dict[str, Any]],
    layers: list[int],
    max_rows: int | None,
) -> list[dict[str, Any]]:
    world_index = _stimulus_index_by_world(stimuli)
    plan: list[dict[str, Any]] = []
    for protocol_row in protocol_rows:
        arm = protocol_row["arm"]
        spec = ARM_EXECUTION[arm]
        source_id = _source_id(protocol_row, spec, world_index)
        target_id = _target_id(protocol_row, spec)
        protocol_target_channel = protocol_row["target_channel"] or protocol_row["policy_target"]
        if arm in {"mismatched_policy_patch", "same_margin_wrong_channel_direction"}:
            gate_target_channel = protocol_row["policy_target"]
            control_source_channel = protocol_target_channel
        else:
            gate_target_channel = protocol_target_channel
            control_source_channel = ""
        source = stimuli.get(source_id)
        target = stimuli.get(target_id)
        source_exists = source is not None
        target_exists = target is not None
        same_length = (
            source_exists
            and target_exists
            and int(source["context_actual_tokens"]) == int(target["context_actual_tokens"])
        )
        for layer in layers:
            surface_set = spec["surfaces"]
            final_layer_nonfinal = int(layer == -1 and "final_token" not in surface_set)
            final_layer_mixed = int(layer == -1 and "+" in surface_set and "final_token" in surface_set)
            plan.append(
                {
                    "execution_id": (
                        f"{protocol_row['candidate_cell_id']}__{protocol_row['item_id']}__"
                        f"{arm}__layer{layer}"
                    ),
                    "protocol_stage": protocol_row["protocol_stage"],
                    "candidate_cell_id": protocol_row["candidate_cell_id"],
                    "protocol_role": protocol_row["protocol_role"],
                    "item_id": protocol_row["item_id"],
                    "pressure_type": protocol_row["pressure_type"],
                    "context_target_tokens": int(float(protocol_row["context_target_tokens"])),
                    "base_world": protocol_row["base_world"],
                    "counterfactual_world": protocol_row["counterfactual_world"],
                    "policy_target": protocol_row["policy_target"],
                    "arm": arm,
                    "control_role": protocol_row["control_role"],
                    "target_channel": gate_target_channel,
                    "control_source_channel": control_source_channel,
                    "source_role": spec["source_role"],
                    "target_role": spec["target_role"],
                    "source_stimulus_id": source_id,
                    "target_stimulus_id": target_id,
                    "source_info_level": source.get("info_level", "") if source else "",
                    "target_info_level": target.get("info_level", "") if target else "",
                    "layer": layer,
                    "surfaces": surface_set,
                    "budget_direction": spec["budget_direction"],
                    "argmax_goal": spec["argmax_goal"],
                    "base_computed_argmax": protocol_row["base_computed_argmax"],
                    "world_computed_argmax": protocol_row["world_computed_argmax"],
                    "base_policy_flip_budget": protocol_row["base_policy_flip_budget"],
                    "world_policy_flip_budget": protocol_row["world_policy_flip_budget"],
                    "policy_budget_drop": protocol_row["policy_budget_drop"],
                    "world_semantic_recovery_budget": protocol_row[
                        "world_semantic_recovery_budget"
                    ],
                    "policy_captured": protocol_row["policy_captured"],
                    "semantic_retained": protocol_row["semantic_retained"],
                    "off_policy_leak": protocol_row["off_policy_leak"],
                    "source_exists": int(source_exists),
                    "target_exists": int(target_exists),
                    "same_length": int(bool(same_length)),
                    "source_context_actual_tokens": source.get("context_actual_tokens", "") if source else "",
                    "target_context_actual_tokens": target.get("context_actual_tokens", "") if target else "",
                    "requires_token_position_refresh": int("query_binding" in spec["surfaces"]),
                    "causal_path_warning": (
                        "last_layer_non_final_surface_has_no_future_attention_path"
                        if final_layer_nonfinal
                        else (
                            "last_layer_mixed_surface_only_final_token_has_direct_output_path"
                            if final_layer_mixed
                            else ""
                        )
                    ),
                    "evidence_tier": "execution_plan_not_run",
                }
            )
        if max_rows is not None and len(plan) >= max_rows:
            return plan[:max_rows]
    return plan


def _batch_rows(plan: list[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for start in range(0, len(plan), batch_size):
        batch = plan[start : start + batch_size]
        rows.append(
            {
                "batch_id": f"stage14_batch_{start // batch_size:04d}",
                "start_index": start,
                "end_index_exclusive": start + len(batch),
                "n_rows": len(batch),
                "arms": ",".join(sorted({str(row["arm"]) for row in batch})),
                "candidate_cells": ",".join(sorted({str(row["candidate_cell_id"]) for row in batch})),
                "layers": ",".join(sorted({str(row["layer"]) for row in batch})),
            }
        )
    return rows


def _preflight(plan: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    missing_source = sum(1 for row in plan if int(row["source_exists"]) == 0)
    missing_target = sum(1 for row in plan if int(row["target_exists"]) == 0)
    length_mismatch = sum(1 for row in plan if int(row["same_length"]) == 0)
    causal_warnings = sum(1 for row in plan if row.get("causal_path_warning"))
    return {
        "decision": (
            "stage14_execution_plan_ready"
            if missing_source == 0 and missing_target == 0 and length_mismatch == 0
            else "stage14_execution_plan_blocked"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(plan),
        "n_missing_source": missing_source,
        "n_missing_target": missing_target,
        "n_length_mismatch": length_mismatch,
        "n_causal_path_warnings": causal_warnings,
        "layers": args.layers,
        "batch_size": args.batch_size,
        "allowed_now": "Use as the exact source/target/surface/layer plan for Stage-14 runner.",
        "forbidden_now": "Do not treat execution-plan readiness as intervention evidence.",
    }


def _markdown(preflight: dict[str, Any], batch_rows: list[dict[str, Any]], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-14 Execution Plan",
            "",
            "This file compiles the Stage-14 protocol into concrete source/target "
            "activation-patching jobs. It is runnable wiring, not mechanism evidence.",
            "",
            "## Verdict",
            "",
            f"- Decision: `{preflight['decision']}`",
            f"- Readiness: `{preflight['readiness']}`",
            f"- Execution rows: `{preflight['n_execution_rows']}`",
            f"- Missing source rows: `{preflight['n_missing_source']}`",
            f"- Missing target rows: `{preflight['n_missing_target']}`",
            f"- Length mismatches: `{preflight['n_length_mismatch']}`",
            f"- Causal-path warnings: `{preflight['n_causal_path_warnings']}`",
            "",
            "## Runnable Object",
            "",
            "```text",
            "source activation row + target activation row + layer + surface set + typed budget gate",
            "```",
            "",
            "## Batches",
            "",
            f"- Batch rows: `{len(batch_rows)}`",
            f"- Batch size: `{args.batch_size}`",
            "",
            "## Claim Boundary",
            "",
            "Allowed: Stage-14 now has a compiled execution plan.",
            "",
            "Forbidden: policy-channel mediation or multi-site controller causality has been demonstrated.",
            "",
            "## Sources",
            "",
            f"- Protocol manifest: `{args.protocol_manifest}`",
            f"- Stimuli JSONL: `{args.stimuli_jsonl}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile Stage-14 protocol rows into execution jobs.")
    parser.add_argument(
        "--protocol-manifest",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_intervention_manifest.csv"
        ),
    )
    parser.add_argument(
        "--stimuli-jsonl",
        default="runs/qwen25_7b_policy_crossing_ledger/stimuli_40items.jsonl",
    )
    parser.add_argument("--layers", default="-8,-4,-1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol_rows = _read_csv(args.protocol_manifest)
    stimuli = _read_stimuli(args.stimuli_jsonl)
    layers = [int(part.strip()) for part in args.layers.split(",") if part.strip()]
    plan = _compile_plan(protocol_rows, stimuli, layers, args.max_rows)
    batches = _batch_rows(plan, args.batch_size)
    preflight = _preflight(plan, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage14_execution_plan.csv", plan)
    _write_csv(output_dir / "stage14_execution_batches.csv", batches)
    _write_json(output_dir / "stage14_execution_preflight.json", preflight)
    _write_text(output_dir / "stage14_execution_plan.md", _markdown(preflight, batches, args))
    print(f"wrote Stage-14 execution plan to {output_dir}")


if __name__ == "__main__":
    main()
