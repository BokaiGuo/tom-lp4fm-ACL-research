#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


CAUSAL_CELLS = (
    "native_delta_native_basis",
    "native_delta_external_basis",
    "external_delta_native_basis",
    "external_delta_external_basis",
)
CONTROL_CELLS = (
    "external_delta_wrong_channel_basis",
    "external_delta_random_basis",
)
ALL_CELLS = CAUSAL_CELLS + CONTROL_CELLS


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _read_effects(run_dirs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "stage35_factorial_checkpoint_effects.csv"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                copied = dict(row)
                copied["run_dir"] = run_dir
                rows.append(copied)
    return rows


def _mean(rows: list[dict[str, str]], field: str) -> float:
    return sum(_as_float(row.get(field)) for row in rows) / len(rows) if rows else 0.0


def _cell_summary(rows: list[dict[str, str]], cell: str) -> dict[str, Any]:
    selected = [row for row in rows if row.get("stage35_factorial_cell") == cell]
    return {
        f"{cell}_n": len(selected),
        f"{cell}_budget": _mean(selected, "signed_budget_effect"),
        f"{cell}_argmax": _mean(selected, "expected_argmax_success"),
        f"{cell}_leak": _mean(selected, "post_off_policy_leak"),
    }


def _classify(summary: dict[str, Any], args: argparse.Namespace) -> str:
    effects = {
        "representation_rewiring": abs(summary["delta_source_main_budget"]),
        "readout_interface_rewiring": abs(summary["basis_source_main_budget"]),
        "joint_checkpoint_coadaptation": abs(summary["delta_basis_interaction_budget"]),
    }
    ordered = sorted(effects.items(), key=lambda item: item[1], reverse=True)
    if ordered[0][1] < args.min_mechanism_effect:
        return "factorial_mechanism_not_identified"
    if len(ordered) > 1 and ordered[1][1] >= args.min_mechanism_effect:
        if ordered[0][1] <= ordered[1][1] * args.mixed_effect_ratio:
            return "mixed_checkpoint_rewiring"
    return ordered[0][0]


def _matrix(effect_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in effect_rows:
        grouped[
            (
                row.get("stage34_transport_direction", ""),
                row.get("candidate_cell_id", ""),
                row.get("layer", ""),
            )
        ].append(row)
    matrix: list[dict[str, Any]] = []
    for (direction, candidate_cell, layer), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "transport_direction": direction,
            "candidate_cell_id": candidate_cell,
            "layer": layer,
            "delta_source_model": rows[0].get("stage35_delta_source_model", ""),
            "basis_source_model": rows[0].get("stage35_basis_source_model", ""),
        }
        for cell in ALL_CELLS:
            summary.update(_cell_summary(rows, cell))
        coverage = int(all(summary[f"{cell}_n"] >= args.min_rows_per_cell for cell in ALL_CELLS))
        y00 = summary["native_delta_native_basis_budget"]
        y01 = summary["native_delta_external_basis_budget"]
        y10 = summary["external_delta_native_basis_budget"]
        y11 = summary["external_delta_external_basis_budget"]
        a00 = summary["native_delta_native_basis_argmax"]
        a01 = summary["native_delta_external_basis_argmax"]
        a10 = summary["external_delta_native_basis_argmax"]
        a11 = summary["external_delta_external_basis_argmax"]
        max_control_budget = max(
            summary["external_delta_wrong_channel_basis_budget"],
            summary["external_delta_random_basis_budget"],
        )
        max_control_argmax = max(
            summary["external_delta_wrong_channel_basis_argmax"],
            summary["external_delta_random_basis_argmax"],
        )
        summary.update(
            {
                "coverage_gate_passed": coverage,
                "delta_source_main_budget": ((y10 + y11) - (y00 + y01)) / 2.0,
                "basis_source_main_budget": ((y01 + y11) - (y00 + y10)) / 2.0,
                "delta_basis_interaction_budget": y11 - y10 - y01 + y00,
                "delta_source_main_argmax": ((a10 + a11) - (a00 + a01)) / 2.0,
                "basis_source_main_argmax": ((a01 + a11) - (a00 + a10)) / 2.0,
                "delta_basis_interaction_argmax": a11 - a10 - a01 + a00,
                "max_control_budget": max_control_budget,
                "max_control_argmax": max_control_argmax,
                "external_joint_minus_control_budget": y11 - max_control_budget,
                "external_joint_minus_control_argmax": a11 - max_control_argmax,
            }
        )
        selective_gate = int(
            coverage
            and y11 >= args.min_budget_effect
            and a11 >= args.min_argmax_success
            and y11 >= max_control_budget + args.min_control_budget_gap
            and a11 >= max_control_argmax + args.min_control_argmax_gap
            and summary["external_delta_external_basis_leak"] <= args.max_leak
        )
        summary["external_joint_selective_gate_passed"] = selective_gate
        summary["mechanism_class"] = (
            _classify(summary, args) if selective_gate else "selective_transport_gate_failed"
        )
        matrix.append(summary)
    return matrix


def _decision(
    matrix: list[dict[str, Any]], effect_rows: list[dict[str, str]]
) -> dict[str, Any]:
    all_mock = bool(effect_rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in effect_rows)
    complete = [row for row in matrix if row["coverage_gate_passed"]]
    passed = [row for row in complete if row["external_joint_selective_gate_passed"]]
    directions = sorted({row["transport_direction"] for row in matrix if row["transport_direction"]})
    classes: dict[str, int] = defaultdict(int)
    for row in passed:
        classes[row["mechanism_class"]] += 1
    if all_mock:
        verdict = "stage35_mock_factorial_checkpoint_transport_wiring_only"
        readiness = "mock_smoke_only"
        allowed = "Use this audit only to validate Stage-35 runner, coverage, estimands, controls, and mechanism classification wiring."
    elif len(directions) < 2 or len(complete) < len(matrix):
        verdict = "stage35_factorial_checkpoint_transport_incomplete"
        readiness = "partial_or_running"
        allowed = "Only report completed directional factorial diagnostics; do not promote a checkpoint-rewiring mechanism."
    elif not passed:
        verdict = "stage35_factorial_checkpoint_transport_not_supported"
        readiness = "validated_real_negative_factorial_boundary"
        allowed = "The tested activation-delta/readout-basis exchange does not identify a selective cross-checkpoint mechanism under the Stage-35 gates."
    else:
        verdict = "stage35_factorial_checkpoint_rewiring_selectively_identified"
        readiness = "validated_real_factorial_mechanism_candidate"
        allowed = (
            "For named rows and directions that pass all controls, report the factorial mechanism class "
            "from activation-delta, readout-basis, and interaction estimands."
        )
    return {
        "decision": verdict,
        "readiness": readiness,
        "n_effect_rows": len(effect_rows),
        "n_matrix_rows": len(matrix),
        "n_complete_rows": len(complete),
        "n_selective_gate_passed_rows": len(passed),
        "directions": directions,
        "mechanism_class_counts": dict(sorted(classes.items())),
        "allowed_now": allowed,
        "forbidden_now": (
            "Do not claim broad belief control, universal checkpoint transfer, or complete writer localization. "
            "Stage-35 identifies only named answer-interface rewiring patterns under the covered factorial intervention."
        ),
    }


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-35 factorial checkpoint transport.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-rows-per-cell", type=int, default=20)
    parser.add_argument("--min-budget-effect", type=float, default=1.0)
    parser.add_argument("--min-argmax-success", type=float, default=0.5)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.5)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.1)
    parser.add_argument("--max-leak", type=float, default=0.25)
    parser.add_argument("--min-mechanism-effect", type=float, default=0.5)
    parser.add_argument("--mixed-effect-ratio", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    effect_rows = _read_effects(args.run_dirs)
    matrix = _matrix(effect_rows, args)
    decision = _decision(matrix, effect_rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage35_factorial_checkpoint_transport_matrix.csv", matrix)
    (output_dir / "stage35_factorial_checkpoint_transport_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Stage-35 Factorial Checkpoint Transport Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Complete rows: `{decision['n_complete_rows']}/{decision['n_matrix_rows']}`",
        f"- Selective gates passed: `{decision['n_selective_gate_passed_rows']}`",
        f"- Mechanism classes: `{decision['mechanism_class_counts']}`",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
    ]
    (output_dir / "stage35_factorial_checkpoint_transport_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
