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
        rewritten["protocol_stage"] = "stage14_final_token_decomposition"
        rewritten["arm"] = "final_token_only_policy_patch"
        rewritten["control_role"] = "mechanism_decomposition_final_token_only"
        rewritten["surfaces"] = "final_token"
        rewritten["execution_id"] = row["execution_id"].replace(
            "__multi_site_policy_final_synergy__",
            "__final_token_only_policy_patch__",
        )
        rewritten["causal_path_warning"] = ""
        rewritten["evidence_tier"] = "execution_plan_not_run"
        out.append(rewritten)
    return out


def _decision(rows: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    cells = sorted({row["candidate_cell_id"] for row in rows})
    layers = sorted({row["layer"] for row in rows}, key=lambda value: int(value))
    return {
        "decision": "stage14_final_token_decomposition_plan_ready" if rows else "stage14_final_token_decomposition_plan_empty",
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "candidate_cells": cells,
        "layers": layers,
        "source_arm": "multi_site_policy_final_synergy",
        "decomposition_arm": "final_token_only_policy_patch",
        "allowed_now": "This plan isolates final-token-only contribution from the multi-site Stage-14 signal.",
        "forbidden_now": "Do not treat a final-token-only decomposition plan as intervention evidence before running it.",
        "source_execution_plan": args.execution_plan,
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-14 Final-Token Decomposition Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Candidate cells: `{', '.join(decision['candidate_cells'])}`",
        f"- Layers: `{', '.join(decision['layers'])}`",
        "",
        "## Purpose",
        "",
        "The coverage-valid Stage-14 targeted run showed a strong multi-site signal, "
        "but the wrong-channel final-token control was also strong. This decomposition "
        "copies the same source/target pairs and patches only `final_token`, so the "
        "multi-site effect can be compared against the direct final-readout shortcut.",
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
    parser = argparse.ArgumentParser(description="Build final-token-only decomposition rows for Stage-14.")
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
    _write_csv(output_dir / "stage14_final_token_decomposition_plan.csv", rows)
    _write_json(output_dir / "stage14_final_token_decomposition_plan.json", decision)
    _write_text(output_dir / "stage14_final_token_decomposition_plan.md", _markdown(decision, args))
    print(f"wrote Stage-14 final-token decomposition plan to {output_dir}")


if __name__ == "__main__":
    main()
