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


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _build_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    cells = _csv_values(args.candidate_cells) if args.candidate_cells else set()
    layers = _csv_values(args.layers) if args.layers else set()
    out: list[dict[str, str]] = []
    for row in rows:
        if row["arm"] != "multi_site_policy_final_synergy":
            continue
        if cells and row["candidate_cell_id"] not in cells:
            continue
        if layers and row["layer"] not in layers:
            continue
        rewritten = dict(row)
        rewritten["protocol_stage"] = "stage15_residualized_multisite_no_final"
        rewritten["arm"] = "residualized_multisite_no_final"
        rewritten["control_role"] = "mechanism_candidate_residualized_no_final"
        rewritten["surfaces"] = "description_last+query_binding"
        rewritten["execution_id"] = row["execution_id"].replace(
            "__multi_site_policy_final_synergy__",
            "__residualized_multisite_no_final__",
        )
        rewritten["requires_token_position_refresh"] = "1"
        rewritten["causal_path_warning"] = ""
        rewritten["evidence_tier"] = "execution_plan_not_run"
        out.append(rewritten)
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "decision": "stage15_residualized_multisite_plan_ready" if rows else "stage15_residualized_multisite_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "candidate_cells": sorted({row["candidate_cell_id"] for row in rows}),
        "layers": sorted({row["layer"] for row in rows}, key=lambda value: int(value)),
        "arm": "residualized_multisite_no_final",
        "surfaces": "description_last+query_binding",
        "allowed_now": "This plan tests multi-site policy/query contribution after removing direct final-token patching.",
        "forbidden_now": "Do not claim residualized mediation before comparing against final-token-only and wrong-channel controls.",
        "source_execution_plan": args.execution_plan,
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-15 Residualized Multi-Site Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        f"- Arm: `{decision['arm']}`",
        f"- Surfaces: `{decision['surfaces']}`",
        "",
        "## Purpose",
        "",
        "Stage-14 targeted expansion showed that raw multi-site policy+final patching "
        "is almost exactly reproduced by a final-token-only patch. This plan removes "
        "the direct final readout and patches `description_last+query_binding` instead, "
        "so any remaining effect must come from non-final policy/query sites with a "
        "future attention path.",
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
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build residualized no-final-token multi-site rows.")
    parser.add_argument(
        "--execution-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_execution_plan.csv"
        ),
    )
    parser.add_argument(
        "--candidate-cells",
        default="role_object_decoy__1024__L3-mis-other-agent",
    )
    parser.add_argument("--layers", default="-8,-4")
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
    _write_csv(output_dir / "stage15_residualized_multisite_plan.csv", rows)
    _write_json(output_dir / "stage15_residualized_multisite_plan.json", decision)
    _write_text(output_dir / "stage15_residualized_multisite_plan.md", _markdown(decision, args))
    print(f"wrote Stage-15 residualized multi-site plan to {output_dir}")


if __name__ == "__main__":
    main()
