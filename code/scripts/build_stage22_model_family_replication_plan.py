#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = {
    "target_readout_subspace",
    "orthogonal_residual",
    "random_readout_direction",
    "wrong_channel_readout_subspace",
}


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


def _stable_rows(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("bootstrap_gate_passed") == "1"
    }


def _stage20_reference(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
    }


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
    return ""


def _build_rows(
    stable: dict[tuple[str, str], dict[str, str]],
    stage20: dict[tuple[str, str], dict[str, str]],
    plan_rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = set(stable)
    for row in plan_rows:
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        patch_type = _patch_type(row)
        if key not in selected or patch_type not in PATCH_TYPES:
            continue
        stage20_ref = stage20.get(key, {})
        stable_ref = stable.get(key, {})
        rewritten: dict[str, Any] = dict(row)
        rewritten["protocol_stage"] = "stage22_model_family_replication"
        rewritten["execution_id"] = (
            f"{row['candidate_cell_id']}__{row['item_id']}__stage22_{patch_type}"
            f"__layer{row['layer']}__{args.replication_label}"
        )
        rewritten["reference_model"] = args.reference_model
        rewritten["replication_model"] = args.replication_model
        rewritten["replication_label"] = args.replication_label
        rewritten["reference_stage20_target_budget"] = stage20_ref.get(
            "target_subspace_budget_effect", ""
        )
        rewritten["reference_stage20_target_argmax"] = stage20_ref.get(
            "target_subspace_argmax_success_rate", ""
        )
        rewritten["reference_stage20_control_gap"] = stage20_ref.get(
            "target_minus_max_control_budget", ""
        )
        rewritten["reference_stage21_bootstrap_pass_rate"] = stable_ref.get(
            "bootstrap_pass_rate", ""
        )
        rewritten["reference_stage21_budget_gap_p05"] = stable_ref.get(
            "bootstrap_budget_gap_p05", ""
        )
        rewritten["evidence_tier"] = "execution_plan_not_run"
        rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    stable: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "decision": (
            "stage22_model_family_replication_plan_ready"
            if rows
            else "stage22_model_family_replication_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_selected_cell_layers": len(stable),
        "selected_cell_layers": [
            {"candidate_cell_id": cell, "layer": layer}
            for cell, layer in sorted(stable, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "replication_model": args.replication_model,
        "replication_label": args.replication_label,
        "patch_types": sorted({str(row["stage20_subspace_patch_type"]) for row in rows}),
        "source_stage20_plan": args.stage20_plan,
        "source_stage20_matrix": args.stage20_matrix,
        "source_stage21_matrix": args.stage21_matrix,
        "allowed_now": (
            "Stage-22 is a model-scale/family replication plan for the Stage-21 "
            "item-stable named readout-subspace rows."
        ),
        "forbidden_now": (
            "Do not claim model-family transfer before the replication model passes "
            "coverage, target budget, argmax, leak, and orthogonal/random/wrong-channel "
            "specificity gates."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-22 Model-Family Readout-Subspace Replication Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Selected cell-layer rows: `{decision['n_selected_cell_layers']}`",
        f"- Reference model: `{args.reference_model}`",
        f"- Replication model: `{args.replication_model}`",
        f"- Replication label: `{args.replication_label}`",
        "",
        "## Purpose",
        "",
        "Stage-21 made the Stage-20 positive rows item-stable, but only on the "
        "Qwen2.5-7B grid. Stage-22 asks whether the same named answer-logit "
        "readout-subspace rows retain their effect on a second Qwen2.5 scale.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Stage-20 plan: `{args.stage20_plan}`",
        f"- Stage-20 matrix: `{args.stage20_matrix}`",
        f"- Stage-21 matrix: `{args.stage21_matrix}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-22 model-family replication rows.")
    parser.add_argument(
        "--stage20-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_plan.csv"
        ),
    )
    parser.add_argument(
        "--stage20-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_matrix.csv"
        ),
    )
    parser.add_argument(
        "--stage21-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage21_readout_subspace_stability_matrix.csv"
        ),
    )
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--replication-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_15b")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stable = _stable_rows(args.stage21_matrix)
    stage20 = _stage20_reference(args.stage20_matrix)
    rows = _build_rows(stable, stage20, _read_csv(args.stage20_plan), args)
    decision = _decision(rows, stable, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage22_model_family_replication_plan.csv", rows)
    _write_json(output_dir / "stage22_model_family_replication_plan.json", decision)
    _write_text(output_dir / "stage22_model_family_replication_plan.md", _markdown(decision, args))
    print(f"wrote Stage-22 model-family replication plan to {output_dir}")


if __name__ == "__main__":
    main()
