#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_BUNDLES = [
    (
        "self_attn_l8_l4",
        "best",
        [
            {"layer": "-8", "component": "self_attn_output"},
            {"layer": "-4", "component": "self_attn_output"},
        ],
    ),
    (
        "mlp_l8_l4",
        "best",
        [
            {"layer": "-8", "component": "mlp_output"},
            {"layer": "-4", "component": "mlp_output"},
        ],
    ),
    (
        "branches_l8",
        "-8",
        [
            {"layer": "-8", "component": "self_attn_output"},
            {"layer": "-8", "component": "mlp_output"},
        ],
    ),
    (
        "branches_l4",
        "-4",
        [
            {"layer": "-4", "component": "self_attn_output"},
            {"layer": "-4", "component": "mlp_output"},
        ],
    ),
    (
        "all_branches_l8_l4",
        "best",
        [
            {"layer": "-8", "component": "self_attn_output"},
            {"layer": "-8", "component": "mlp_output"},
            {"layer": "-4", "component": "self_attn_output"},
            {"layer": "-4", "component": "mlp_output"},
        ],
    ),
]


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


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _bundles(selected: set[str]) -> list[tuple[str, str, list[dict[str, str]]]]:
    bundles = DEFAULT_BUNDLES
    if selected:
        bundles = [bundle for bundle in bundles if bundle[0] in selected]
    if not bundles:
        raise ValueError(f"No Stage-18 bundles selected by {sorted(selected)}")
    return bundles


def _rewrite(
    row: dict[str, str],
    bundle_name: str,
    reference_layer: str,
    patch_sites: list[dict[str, str]],
) -> dict[str, str]:
    out = dict(row)
    out["protocol_stage"] = "stage18_distributed_final_token_writer"
    out["component_bundle"] = bundle_name
    out["patch_sites_json"] = json.dumps(patch_sites, sort_keys=True)
    out["reference_layer"] = reference_layer
    out["source_plan_layer"] = row["layer"]
    out["layer"] = "bundle"
    out["surfaces"] = "final_token"
    if row["arm"] == "final_token_only_policy_patch":
        out["arm"] = f"final_token_{bundle_name}_patch"
        out["control_role"] = "distributed_writer_candidate"
        arm_token = f"stage18_final_token_{bundle_name}_patch"
    elif row["arm"] == "same_margin_wrong_channel_direction":
        out["arm"] = "same_margin_wrong_channel_direction"
        out["control_role"] = "distributed_writer_wrong_channel_control"
        arm_token = f"stage18_final_token_{bundle_name}_wrong_channel_control"
    else:
        raise ValueError(f"Unsupported Stage-18 source arm: {row['arm']}")
    out["execution_id"] = row["execution_id"].replace(
        f"__{row['arm']}__",
        f"__{arm_token}__",
    )
    if out["execution_id"] == row["execution_id"]:
        out["execution_id"] = row["execution_id"].replace(
            f"__stage16_{row['arm']}__",
            f"__{arm_token}__",
        )
    out["evidence_tier"] = "execution_plan_not_run"
    return out


def _build_rows(source_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = _csv_values(args.candidate_cells)
    source_arms = {"final_token_only_policy_patch"}
    if args.include_wrong_channel_controls:
        source_arms.add("same_margin_wrong_channel_direction")
    bundles = _bundles(_csv_values(args.bundles))
    out: list[dict[str, str]] = []
    for row in source_rows:
        if row["arm"] not in source_arms:
            continue
        if row["layer"] != args.source_plan_layer:
            continue
        if cells and row["candidate_cell_id"] not in cells:
            continue
        for bundle_name, reference_layer, patch_sites in bundles:
            out.append(_rewrite(row, bundle_name, reference_layer, patch_sites))
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "decision": "stage18_distributed_writer_plan_ready" if rows else "stage18_distributed_writer_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "candidate_cells": sorted({row["candidate_cell_id"] for row in rows}),
        "component_bundles": sorted({row["component_bundle"] for row in rows}),
        "source_plan_layer": args.source_plan_layer,
        "source_plan": args.stage16_plan,
        "allowed_now": (
            "This plan tests whether the Stage-16 final-readout shortcut is written "
            "by a distributed final-token writer across branches and layers."
        ),
        "forbidden_now": (
            "Do not claim distributed-writer causality before running real bundled "
            "interventions and matched wrong-channel bundle controls."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-18 Distributed Final-Token Writer Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Component bundles: `{', '.join(decision['component_bundles'])}`",
        "",
        "## Purpose",
        "",
        "Stage-17 localizes single final-token branch writers. Stage-18 tests the "
        "next boundary: the final-readout shortcut may be distributed across "
        "self-attention and MLP outputs or across layers -8 and -4. Each bundled "
        "intervention patches multiple final-token component outputs in one target "
        "forward pass.",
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
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-18 distributed writer rows.")
    parser.add_argument(
        "--stage16-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage16_readout_shortcut_plan.csv"
        ),
    )
    parser.add_argument("--candidate-cells", default="")
    parser.add_argument("--source-plan-layer", default="-8")
    parser.add_argument("--bundles", default="")
    parser.add_argument(
        "--no-wrong-channel-controls",
        dest="include_wrong_channel_controls",
        action="store_false",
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
    _write_csv(output_dir / "stage18_distributed_writer_plan.csv", rows)
    _write_json(output_dir / "stage18_distributed_writer_plan.json", decision)
    _write_text(output_dir / "stage18_distributed_writer_plan.md", _markdown(decision, args))
    print(f"wrote Stage-18 distributed-writer plan to {output_dir}")


if __name__ == "__main__":
    main()
