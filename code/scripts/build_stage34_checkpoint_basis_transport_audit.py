#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PATCH_ROLES = {
    "external_answer_simplex_subspace": "transported",
    "target_answer_simplex_subspace": "native",
    "external_orthogonal_answer_simplex_residual": "orthogonal",
    "random_answer_simplex_subspace": "random",
    "external_wrong_channel_answer_simplex_subspace": "wrong_channel",
}


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _read_effects(run_dirs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "stage20_readout_subspace_effects.csv"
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


def _role_summary(rows: list[dict[str, str]], role: str) -> dict[str, Any]:
    selected = [row for row in rows if PATCH_ROLES.get(row.get("stage20_subspace_patch_type", "")) == role]
    return {
        f"{role}_n": len(selected),
        f"{role}_budget_effect": _mean(selected, "signed_budget_effect"),
        f"{role}_argmax_success_rate": _mean(selected, "expected_argmax_success"),
        f"{role}_leak_rate": _mean(selected, "post_off_policy_leak"),
    }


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
    for (direction, cell, layer), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "transport_direction": direction,
            "candidate_cell_id": cell,
            "layer": layer,
            "basis_source_model": rows[0].get("stage34_basis_source_model", ""),
            "target_model": rows[0].get("stage34_target_model", ""),
        }
        for role in ("transported", "native", "orthogonal", "random", "wrong_channel"):
            summary.update(_role_summary(rows, role))
        coverage = int(
            all(summary[f"{role}_n"] >= args.min_rows_per_arm for role in PATCH_ROLES.values())
        )
        max_control_budget = max(
            summary["orthogonal_budget_effect"],
            summary["random_budget_effect"],
            summary["wrong_channel_budget_effect"],
        )
        max_control_argmax = max(
            summary["orthogonal_argmax_success_rate"],
            summary["random_argmax_success_rate"],
            summary["wrong_channel_argmax_success_rate"],
        )
        transport_gate = int(
            coverage
            and summary["transported_budget_effect"] >= args.min_budget_effect
            and summary["transported_argmax_success_rate"] >= args.min_argmax_success
            and summary["transported_budget_effect"] >= max_control_budget + args.min_control_budget_gap
            and summary["transported_argmax_success_rate"] >= max_control_argmax + args.min_control_argmax_gap
            and summary["transported_leak_rate"] <= args.max_leak
        )
        native_gate = int(
            coverage
            and summary["native_budget_effect"] >= args.min_budget_effect
            and summary["native_argmax_success_rate"] >= args.min_argmax_success
            and summary["native_budget_effect"] >= max_control_budget + args.min_control_budget_gap
            and summary["native_argmax_success_rate"] >= max_control_argmax + args.min_control_argmax_gap
            and summary["native_leak_rate"] <= args.max_leak
        )
        summary.update(
            {
                "coverage_gate_passed": coverage,
                "max_control_budget_effect": max_control_budget,
                "max_control_argmax_success_rate": max_control_argmax,
                "transported_minus_native_budget": summary["transported_budget_effect"]
                - summary["native_budget_effect"],
                "transported_minus_native_argmax": summary["transported_argmax_success_rate"]
                - summary["native_argmax_success_rate"],
                "transport_gate_passed": transport_gate,
                "native_gate_passed": native_gate,
            }
        )
        matrix.append(summary)
    return matrix


def _geometry(artifacts: list[str]) -> list[dict[str, Any]]:
    if len(artifacts) < 2:
        return []
    import torch

    loaded = [torch.load(path, map_location="cpu", weights_only=True) for path in artifacts[:2]]
    bases_by_signature: list[dict[str, Any]] = []
    for artifact in loaded:
        indexed: dict[str, Any] = {}
        for execution_id, basis in artifact["bases"].items():
            if "external_answer_simplex_subspace" not in execution_id:
                continue
            prefix = execution_id.split("__stage34_", 1)[0]
            indexed[prefix] = basis.to(dtype=torch.float32)
        bases_by_signature.append(indexed)
    rows: list[dict[str, Any]] = []
    for signature in sorted(set(bases_by_signature[0]) & set(bases_by_signature[1])):
        left = bases_by_signature[0][signature]
        right = bases_by_signature[1][signature]
        singular = torch.linalg.svdvals(left @ right.T).clamp(0.0, 1.0)
        angles = torch.rad2deg(torch.acos(singular))
        rows.append(
            {
                "signature": signature,
                "mean_subspace_cosine": float(singular.mean().item()),
                "min_subspace_cosine": float(singular.min().item()),
                "max_principal_angle_deg": float(angles.max().item()),
            }
        )
    return rows


def _decision(
    matrix: list[dict[str, Any]], geometry: list[dict[str, Any]], all_mock: bool
) -> dict[str, Any]:
    complete = [row for row in matrix if row["coverage_gate_passed"]]
    transport_passed = [row for row in matrix if row["transport_gate_passed"]]
    native_passed = [row for row in matrix if row["native_gate_passed"]]
    directions = sorted({row["transport_direction"] for row in matrix})
    by_direction = {
        direction: {
            "n_rows": sum(row["transport_direction"] == direction for row in matrix),
            "n_transport_passed": sum(
                row["transport_direction"] == direction and row["transport_gate_passed"] for row in matrix
            ),
            "n_native_passed": sum(
                row["transport_direction"] == direction and row["native_gate_passed"] for row in matrix
            ),
        }
        for direction in directions
    }
    if all_mock:
        verdict = "stage34_mock_checkpoint_basis_transport_wiring_only"
        readiness = "mock_smoke_only"
        allowed = "Use this result only to validate Stage-34 plan, runner, and audit wiring."
    elif len(directions) < 2 or len(complete) < len(matrix):
        verdict = "stage34_checkpoint_basis_transport_incomplete"
        readiness = "partial_or_running"
        allowed = "Only report runner coverage and completed directional diagnostics."
    elif transport_passed:
        verdict = "stage34_checkpoint_basis_transport_selective"
        readiness = "validated_real_selective_basis_transport"
        allowed = "A transported answer-simplex basis selectively mediates typed answer control in the named checkpoint direction(s)."
    elif native_passed:
        verdict = "stage34_checkpoint_basis_transport_failed_native_retained"
        readiness = "validated_real_checkpoint_coadaptation_boundary"
        allowed = "Native checkpoint geometry survives while cross-checkpoint basis transport fails, supporting hidden-state/readout coadaptation."
    else:
        verdict = "stage34_checkpoint_basis_transport_not_supported"
        readiness = "validated_real_negative_transport_boundary"
        allowed = "The tested transported and native bases do not identify a selective controller under the Stage-34 gates."
    return {
        "decision": verdict,
        "readiness": readiness,
        "n_matrix_rows": len(matrix),
        "n_complete_rows": len(complete),
        "n_transport_gate_passed_rows": len(transport_passed),
        "n_native_gate_passed_rows": len(native_passed),
        "directions": by_direction,
        "mean_subspace_cosine": (
            sum(row["mean_subspace_cosine"] for row in geometry) / len(geometry) if geometry else None
        ),
        "max_principal_angle_deg": (
            max(row["max_principal_angle_deg"] for row in geometry) if geometry else None
        ),
        "allowed_now": allowed,
        "forbidden_now": "Do not claim broad belief control, model-family transfer, or complete writer localization from Stage-34.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-34 checkpoint basis transport.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--basis-artifacts", nargs="*", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-rows-per-arm", type=int, default=20)
    parser.add_argument("--min-budget-effect", type=float, default=1.0)
    parser.add_argument("--min-argmax-success", type=float, default=0.5)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.5)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.1)
    parser.add_argument("--max-leak", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    effect_rows = _read_effects(args.run_dirs)
    matrix = _matrix(effect_rows, args)
    geometry = _geometry(args.basis_artifacts)
    all_mock = bool(effect_rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in effect_rows)
    decision = _decision(matrix, geometry, all_mock)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage34_checkpoint_basis_transport_matrix.csv", matrix)
    _write_csv(output_dir / "stage34_checkpoint_basis_geometry.csv", geometry)
    (output_dir / "stage34_checkpoint_basis_transport_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Stage-34 Checkpoint Basis Transport Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Complete rows: `{decision['n_complete_rows']}/{decision['n_matrix_rows']}`",
        f"- Transport gates passed: `{decision['n_transport_gate_passed_rows']}`",
        f"- Native gates passed: `{decision['n_native_gate_passed_rows']}`",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
    ]
    (output_dir / "stage34_checkpoint_basis_transport_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
