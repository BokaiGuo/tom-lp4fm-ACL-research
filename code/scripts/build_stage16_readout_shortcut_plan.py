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


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _candidate_cells(args: argparse.Namespace) -> set[str]:
    explicit = _csv_values(args.candidate_cells)
    if explicit:
        return explicit
    rows = _read_csv(args.candidate_cells_csv)
    return {row["candidate_cell_id"] for row in rows if row.get("protocol_role") == "primary_candidate"}


def _rewrite_final_only(row: dict[str, str]) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage16_readout_shortcut_generalization"
    rewritten["arm"] = "final_token_only_policy_patch"
    rewritten["control_role"] = "mechanism_decomposition_final_token_only"
    rewritten["surfaces"] = "final_token"
    rewritten["execution_id"] = row["execution_id"].replace(
        "__multi_site_policy_final_synergy__",
        "__stage16_final_token_only_policy_patch__",
    )
    rewritten["causal_path_warning"] = ""
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _rewrite_residualized(row: dict[str, str]) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage16_readout_shortcut_generalization"
    rewritten["arm"] = "residualized_multisite_no_final"
    rewritten["control_role"] = "mechanism_candidate_residualized_no_final"
    rewritten["surfaces"] = "description_last+query_binding"
    rewritten["execution_id"] = row["execution_id"].replace(
        "__multi_site_policy_final_synergy__",
        "__stage16_residualized_multisite_no_final__",
    )
    rewritten["requires_token_position_refresh"] = "1"
    rewritten["causal_path_warning"] = ""
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _rewrite_stage16_raw(row: dict[str, str]) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage16_readout_shortcut_generalization"
    rewritten["execution_id"] = row["execution_id"].replace(
        "__multi_site_policy_final_synergy__",
        "__stage16_multi_site_policy_final_synergy__",
    )
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _rewrite_stage16_wrong(row: dict[str, str]) -> dict[str, str]:
    rewritten = dict(row)
    rewritten["protocol_stage"] = "stage16_readout_shortcut_generalization"
    rewritten["execution_id"] = row["execution_id"].replace(
        "__same_margin_wrong_channel_direction__",
        "__stage16_same_margin_wrong_channel_direction__",
    )
    rewritten["evidence_tier"] = "execution_plan_not_run"
    return rewritten


def _build_rows(plan_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = _candidate_cells(args)
    layers = _csv_values(args.layers)
    out: list[dict[str, str]] = []
    for row in plan_rows:
        if row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        if row["arm"] == "multi_site_policy_final_synergy":
            out.append(_rewrite_stage16_raw(row))
            out.append(_rewrite_final_only(row))
            out.append(_rewrite_residualized(row))
        elif row["arm"] == "same_margin_wrong_channel_direction":
            out.append(_rewrite_stage16_wrong(row))
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    arms = sorted({row["arm"] for row in rows})
    cells = sorted({row["candidate_cell_id"] for row in rows})
    layers = sorted({row["layer"] for row in rows}, key=lambda value: int(value))
    expected_rows = len(cells) * len(layers) * 4 * args.expected_items_per_cell
    return {
        "decision": "stage16_readout_shortcut_plan_ready" if rows else "stage16_readout_shortcut_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "expected_rows_for_complete_four_arm_grid": expected_rows,
        "candidate_cells": cells,
        "layers": layers,
        "arms": arms,
        "source_execution_plan": args.execution_plan,
        "allowed_now": (
            "This plan generalizes the final-readout shortcut test across primary Stage-14 "
            "candidate cells and causal-path-valid layers."
        ),
        "forbidden_now": (
            "Do not claim a generalized readout shortcut or residualized mediation before "
            "running the plan and auditing coverage, final-only reproduction, residual collapse, "
            "and wrong-channel controls."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-16 Readout Shortcut Generalization Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Complete-grid expected rows: `{decision['expected_rows_for_complete_four_arm_grid']}`",
        f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        f"- Arms: `{', '.join(decision['arms'])}`",
        "",
        "## Purpose",
        "",
        "Stage-14/15 found that the strongest multi-site effect in one cell is almost "
        "fully reproduced by final-token-only patching, while no-final-token residualized "
        "patching collapses. Stage-16 turns that negative mechanism result into a "
        "coverage test: across all primary Stage-14 cells, does raw multi-site control "
        "come from the direct final-readout surface rather than non-final policy/query sites?",
        "",
        "## Four Arms",
        "",
        "- `multi_site_policy_final_synergy`: raw policy+final patching.",
        "- `final_token_only_policy_patch`: same source/target pairs, final token only.",
        "- `residualized_multisite_no_final`: description/query sites, final token removed.",
        "- `same_margin_wrong_channel_direction`: same-margin wrong-channel final-token control.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Source execution plan: `{args.execution_plan}`",
        f"- Candidate cell CSV: `{args.candidate_cells_csv}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-16 readout-shortcut generalization rows.")
    parser.add_argument(
        "--execution-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_execution_plan.csv"
        ),
    )
    parser.add_argument(
        "--candidate-cells-csv",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_candidate_cells.csv"
        ),
    )
    parser.add_argument(
        "--candidate-cells",
        default="",
        help="Comma-separated cells. Empty means all primary_candidate cells from --candidate-cells-csv.",
    )
    parser.add_argument("--layers", default="-8,-4")
    parser.add_argument("--expected-items-per-cell", type=int, default=40)
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = _build_rows(_read_csv(args.execution_plan), args)
    decision = _decision(rows, args)
    _write_csv(output_dir / "stage16_readout_shortcut_plan.csv", rows)
    _write_json(output_dir / "stage16_readout_shortcut_plan.json", decision)
    _write_text(output_dir / "stage16_readout_shortcut_plan.md", _markdown(decision, args))
    print(f"wrote Stage-16 readout-shortcut plan to {output_dir}")


if __name__ == "__main__":
    main()
