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


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _rewrite(row: dict[str, str], component: str) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage17_final_token_component_writer"
    rewritten["component"] = component
    if row["arm"] == "final_token_only_policy_patch":
        rewritten["arm"] = f"final_token_{component}_patch"
        rewritten["control_role"] = "component_writer_candidate"
        arm_token = f"stage17_final_token_{component}_patch"
    elif row["arm"] == "same_margin_wrong_channel_direction":
        rewritten["arm"] = "same_margin_wrong_channel_direction"
        rewritten["control_role"] = "component_writer_wrong_channel_control"
        arm_token = f"stage17_final_token_{component}_wrong_channel_control"
    else:
        raise ValueError(f"Unsupported Stage-17 source arm: {row['arm']}")
    rewritten["surfaces"] = "final_token"
    rewritten["execution_id"] = row["execution_id"].replace(
        f"__{row['arm']}__",
        f"__{arm_token}__",
    )
    if rewritten["execution_id"] == row["execution_id"]:
        rewritten["execution_id"] = row["execution_id"].replace(
            f"__stage16_{row['arm']}__",
            f"__{arm_token}__",
        )
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _build_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = set(_csv_values(args.candidate_cells))
    layers = set(_csv_values(args.layers))
    components = _csv_values(args.components)
    source_arms = {"final_token_only_policy_patch"}
    if args.include_wrong_channel_controls:
        source_arms.add("same_margin_wrong_channel_direction")
    out: list[dict[str, str]] = []
    for row in rows:
        if row["arm"] not in source_arms:
            continue
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        for component in components:
            out.append(_rewrite(row, component))
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "decision": "stage17_component_writer_plan_ready" if rows else "stage17_component_writer_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "candidate_cells": sorted({row["candidate_cell_id"] for row in rows}),
        "layers": sorted({row["layer"] for row in rows}, key=lambda value: int(value)),
        "components": sorted({row["component"] for row in rows}),
        "arms": sorted({row["arm"] for row in rows}),
        "source_plan": args.stage16_plan,
        "allowed_now": "This plan tests which layer component writes the final-token typed controller state.",
        "forbidden_now": "Do not claim component-writer causality before running real interventions and component-level wrong-channel controls.",
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-17 Component-Writer Plan",
            "",
            f"- Decision: `{decision['decision']}`",
            f"- Readiness: `{decision['readiness']}`",
            f"- Execution rows: `{decision['n_execution_rows']}`",
            f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
            f"- Layers: `{', '.join(decision['layers'])}`",
            f"- Components: `{', '.join(decision['components'])}`",
            f"- Arms: `{', '.join(decision['arms'])}`",
            "",
            "## Purpose",
            "",
            "Stage-16 showed that raw multi-site effects are explained by final-token "
            "readout patching. Stage-17 moves one level upstream: it patches only the "
            "`self_attn` or `mlp` component output at the final-token position, so a "
            "passing row localizes a component writer for the typed controller state.",
            "Wrong-channel final-token component controls are included so component "
            "writer candidates cannot be promoted from nonspecific answer-state transfer.",
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
            "## Inputs",
            "",
            f"- Stage-16 plan: `{args.stage16_plan}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-17 final-token component-writer rows.")
    parser.add_argument(
        "--stage16-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage16_readout_shortcut_plan.csv"
        ),
    )
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--layers", default="-8,-4")
    parser.add_argument("--components", default="self_attn_output,mlp_output")
    parser.add_argument(
        "--no-wrong-channel-controls",
        dest="include_wrong_channel_controls",
        action="store_false",
        help="Only emit target-channel component rows; by default wrong-channel controls are included.",
    )
    parser.set_defaults(include_wrong_channel_controls=True)
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = _build_rows(_read_csv(args.stage16_plan), args)
    decision = _decision(rows, args)
    _write_csv(output_dir / "stage17_component_writer_plan.csv", rows)
    _write_json(output_dir / "stage17_component_writer_plan.json", decision)
    _write_text(output_dir / "stage17_component_writer_plan.md", _markdown(decision, args))
    print(f"wrote Stage-17 component-writer plan to {output_dir}")


if __name__ == "__main__":
    main()
