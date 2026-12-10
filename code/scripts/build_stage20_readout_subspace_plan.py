#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _selected_cell_layers(stage19_rows: list[dict[str, str]], late_only: bool) -> list[tuple[str, str]]:
    out = []
    for row in stage19_rows:
        if row.get("readout_layer_gate_passed") != "1":
            continue
        if late_only and row.get("late_readout_layer_gate_passed") != "1":
            continue
        out.append((row["candidate_cell_id"], row["layer"]))
    return sorted(set(out), key=lambda value: (value[0], int(value[1])))


def _index_plan_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["item_id"], row["layer"], row["arm"]): row
        for row in rows
    }


def _rewrite(row: dict[str, str], patch_type: str, arm: str, control_role: str) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage20_readout_subspace"
    rewritten["arm"] = arm
    rewritten["control_role"] = control_role
    rewritten["surfaces"] = "final_token"
    rewritten["stage20_subspace_patch_type"] = patch_type
    rewritten["execution_id"] = (
        f"{row['candidate_cell_id']}__{row['item_id']}__stage20_{patch_type}__layer{row['layer']}"
    )
    rewritten["causal_path_warning"] = ""
    rewritten["requires_token_position_refresh"] = "0"
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _build_rows(
    stage19_matrix: list[dict[str, str]],
    stage19_plan: list[dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    selected = _selected_cell_layers(stage19_matrix, args.late_only)
    plan_index = _index_plan_rows(stage19_plan)
    rows: list[dict[str, str]] = []
    for cell, layer in selected:
        item_ids = sorted(
            {
                item
                for c, item, l, arm in plan_index
                if c == cell and l == layer and arm == "final_token_only_policy_patch"
            }
        )
        for item_id in item_ids:
            candidate = plan_index[(cell, item_id, layer, "final_token_only_policy_patch")]
            rows.append(
                _rewrite(
                    candidate,
                    "target_readout_subspace",
                    "target_readout_subspace_patch",
                    "readout_subspace_candidate",
                )
            )
            rows.append(
                _rewrite(
                    candidate,
                    "orthogonal_residual",
                    "orthogonal_residual_patch",
                    "orthogonal_residual_control",
                )
            )
            rows.append(
                _rewrite(
                    candidate,
                    "random_readout_direction",
                    "random_readout_direction_control",
                    "random_direction_control",
                )
            )
            wrong = plan_index.get((cell, item_id, layer, "same_margin_wrong_channel_direction"))
            if wrong:
                rows.append(
                    _rewrite(
                        wrong,
                        "wrong_channel_readout_subspace",
                        "wrong_channel_readout_subspace_control",
                        "wrong_channel_subspace_control",
                    )
                )
    return rows


def _decision(rows: list[dict[str, str]], selected: list[tuple[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    cells = sorted({row["candidate_cell_id"] for row in rows})
    layers = sorted({row["layer"] for row in rows}, key=lambda value: int(value))
    patch_types = sorted({row["stage20_subspace_patch_type"] for row in rows})
    return {
        "decision": "stage20_readout_subspace_plan_ready" if rows else "stage20_readout_subspace_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_selected_cell_layers": len(selected),
        "selected_cell_layers": [{"candidate_cell_id": cell, "layer": layer} for cell, layer in selected],
        "candidate_cells": cells,
        "layers": layers,
        "patch_types": patch_types,
        "late_only": args.late_only,
        "source_stage19_matrix": args.stage19_matrix,
        "source_stage19_plan": args.stage19_plan,
        "allowed_now": (
            "Stage-20 is a readout-subspace mediation plan for Stage-19 positive layer rows. "
            "It asks whether target answer-logit contrast directions are sufficient and "
            "whether orthogonal, random, and wrong-channel subspace controls fail."
        ),
        "forbidden_now": (
            "Do not claim readout-subspace mediation before real Stage-20 rows pass coverage, "
            "Stage-19 reproduction, argmax, leak, orthogonal collapse, random, and wrong-channel gates."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-20 Readout-Subspace Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Selected cell-layer rows: `{decision['n_selected_cell_layers']}`",
        f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        f"- Patch types: `{', '.join(decision['patch_types'])}`",
        "",
        "## Purpose",
        "",
        "Stage-19 found named final-token readout-layer candidates, but whole hidden-state "
        "patching is still too broad for a mechanism-oral claim. Stage-20 tests whether "
        "the effect is mediated by a typed answer-logit contrast subspace, rather than "
        "by arbitrary residual-vector replacement.",
        "",
        "## Arms",
        "",
        "- `target_readout_subspace_patch`: project the source-target delta onto the target-vs-current-competitor unembedding contrast.",
        "- `orthogonal_residual_patch`: apply the residual delta orthogonal to that contrast.",
        "- `random_readout_direction_control`: apply a deterministic random one-dimensional projection.",
        "- `wrong_channel_readout_subspace_control`: apply the same subspace projection using the matched wrong-channel source.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Stage-19 matrix: `{args.stage19_matrix}`",
        f"- Stage-19 plan: `{args.stage19_plan}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-20 readout-subspace mediation rows.")
    parser.add_argument(
        "--stage19-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage19_readout_layer_sweep_matrix.csv"
        ),
    )
    parser.add_argument(
        "--stage19-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage19_readout_layer_sweep_plan.csv"
        ),
    )
    parser.add_argument("--late-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage19_matrix = _read_csv(args.stage19_matrix)
    selected = _selected_cell_layers(stage19_matrix, args.late_only)
    rows = _build_rows(stage19_matrix, _read_csv(args.stage19_plan), args)
    decision = _decision(rows, selected, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage20_readout_subspace_plan.csv", rows)
    _write_json(output_dir / "stage20_readout_subspace_plan.json", decision)
    _write_text(output_dir / "stage20_readout_subspace_plan.md", _markdown(decision, args))
    print(f"wrote Stage-20 readout-subspace plan to {output_dir}")


if __name__ == "__main__":
    main()
