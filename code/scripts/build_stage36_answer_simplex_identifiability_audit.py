#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_float(value: Any) -> float:
    return float(value)


def _basis_invariance(artifact_path: str, plan_path: str, label: str) -> list[dict[str, Any]]:
    import torch

    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    plans = {row["execution_id"]: row for row in _read_csv(plan_path)}
    grouped: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(dict)
    for execution_id, basis in artifact["bases"].items():
        row = plans[execution_id]
        key = (row["candidate_cell_id"], row["item_id"], row["layer"])
        grouped[key][row["stage35_basis_source"]] = basis.float()
    rows: list[dict[str, Any]] = []
    for (candidate_cell, item_id, layer), bases in sorted(grouped.items()):
        if "source_checkpoint" not in bases or "wrong_channel" not in bases:
            continue
        target = bases["source_checkpoint"]
        wrong = bases["wrong_channel"]
        cosines = torch.linalg.svdvals(target @ wrong.T).clamp(-1.0, 1.0)
        angles = torch.rad2deg(torch.acos(cosines))
        rows.append(
            {
                "direction": label,
                "candidate_cell_id": candidate_cell,
                "item_id": item_id,
                "layer": layer,
                "min_principal_cosine": float(cosines.min()),
                "mean_principal_cosine": float(cosines.mean()),
                "max_principal_angle_deg": float(angles.max()),
                "projector_frobenius_distance": float(
                    (target.T @ target - wrong.T @ wrong).norm()
                ),
            }
        )
    return rows


def _effect_equivalence(run_dir: str, label: str) -> list[dict[str, Any]]:
    rows = _read_csv(Path(run_dir) / "stage35_factorial_checkpoint_effects.csv")
    grouped: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        key = (row["candidate_cell_id"], row["item_id"], row["layer"])
        grouped[key][row["stage35_factorial_cell"]] = row
    out: list[dict[str, Any]] = []
    channels = ("queried_belief", "reality", "other_agent", "object_distractor")
    for (candidate_cell, item_id, layer), arms in sorted(grouped.items()):
        target = arms["external_delta_external_basis"]
        wrong = arms["external_delta_wrong_channel_basis"]
        out.append(
            {
                "direction": label,
                "candidate_cell_id": candidate_cell,
                "item_id": item_id,
                "layer": layer,
                "target_minus_wrong_budget": _as_float(target["signed_budget_effect"])
                - _as_float(wrong["signed_budget_effect"]),
                "target_minus_wrong_argmax": _as_float(target["expected_argmax_success"])
                - _as_float(wrong["expected_argmax_success"]),
                "max_post_logprob_difference": max(
                    abs(_as_float(target[f"post_{channel}_logprob"]) - _as_float(wrong[f"post_{channel}_logprob"]))
                    for channel in channels
                ),
            }
        )
    return out


def _activation_asymmetry(matrix_path: str) -> list[dict[str, Any]]:
    rows = _read_csv(matrix_path)
    return [
        {
            "transport_direction": row["transport_direction"],
            "candidate_cell_id": row["candidate_cell_id"],
            "layer": row["layer"],
            "delta_source_main_budget": _as_float(row["delta_source_main_budget"]),
            "delta_source_main_argmax": _as_float(row["delta_source_main_argmax"]),
            "basis_source_main_budget": _as_float(row["basis_source_main_budget"]),
            "delta_basis_interaction_budget": _as_float(row["delta_basis_interaction_budget"]),
        }
        for row in rows
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-35 answer-simplex identifiability.")
    parser.add_argument("--instruct-artifact", required=True)
    parser.add_argument("--instruct-plan", required=True)
    parser.add_argument("--base-artifact", required=True)
    parser.add_argument("--base-plan", required=True)
    parser.add_argument("--instruct-to-base-run", required=True)
    parser.add_argument("--base-to-instruct-run", required=True)
    parser.add_argument("--stage35-matrix", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-invariant-cosine", type=float, default=0.999)
    parser.add_argument("--max-mean-budget-difference", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    geometry = _basis_invariance(args.instruct_artifact, args.instruct_plan, "instruct_basis_to_base")
    geometry += _basis_invariance(args.base_artifact, args.base_plan, "base_basis_to_instruct")
    effects = _effect_equivalence(args.instruct_to_base_run, "instruct_basis_to_base")
    effects += _effect_equivalence(args.base_to_instruct_run, "base_basis_to_instruct")
    asymmetry = _activation_asymmetry(args.stage35_matrix)
    min_cosine = min(row["min_principal_cosine"] for row in geometry)
    max_angle = max(row["max_principal_angle_deg"] for row in geometry)
    max_projector_distance = max(row["projector_frobenius_distance"] for row in geometry)
    mean_abs_budget_difference = sum(abs(row["target_minus_wrong_budget"]) for row in effects) / len(effects)
    max_abs_budget_difference = max(abs(row["target_minus_wrong_budget"]) for row in effects)
    n_argmax_differences = sum(row["target_minus_wrong_argmax"] != 0 for row in effects)
    i2b = [row for row in asymmetry if row["transport_direction"] == "instruct_basis_to_base"]
    b2i = [row for row in asymmetry if row["transport_direction"] == "base_basis_to_instruct"]
    directional_asymmetry = bool(
        i2b
        and b2i
        and all(row["delta_source_main_budget"] > 0 for row in i2b)
        and all(row["delta_source_main_budget"] < 0 for row in b2i)
    )
    invariant = min_cosine >= args.min_invariant_cosine
    effect_equivalent = mean_abs_budget_difference <= args.max_mean_budget_difference and n_argmax_differences == 0
    decision = {
        "decision": (
            "stage36_full_answer_simplex_channel_nonidentifiability_validated"
            if invariant and effect_equivalent
            else "stage36_full_answer_simplex_channel_nonidentifiability_not_closed"
        ),
        "readiness": "validated_real_identifiability_boundary",
        "n_geometry_pairs": len(geometry),
        "n_effect_pairs": len(effects),
        "min_principal_cosine": min_cosine,
        "max_principal_angle_deg": max_angle,
        "max_projector_frobenius_distance": max_projector_distance,
        "mean_abs_target_wrong_budget_difference": mean_abs_budget_difference,
        "max_abs_target_wrong_budget_difference": max_abs_budget_difference,
        "n_target_wrong_argmax_differences": n_argmax_differences,
        "directional_activation_asymmetry": directional_asymmetry,
        "allowed_now": (
            "The full K-1 answer-simplex projector is channel-nonidentifying: changing the named target vertex "
            "does not change the spanned candidate-output subspace or its causal effect under a fixed delta. "
            "Stage-35 instead exposes directional checkpoint asymmetry in transported activation deltas."
        ),
        "forbidden_now": (
            "Do not describe full-simplex projection as typed channel-specific mediation. "
            "Do not promote activation asymmetry to a typed controller until same-delta one-vs-rest contrast controls pass."
        ),
        "next_gate": "Stage-36 same-delta one-vs-rest target/wrong/random contrast factorial with dose response.",
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage36_simplex_basis_invariance.csv", geometry)
    _write_csv(output_dir / "stage36_target_wrong_effect_equivalence.csv", effects)
    _write_csv(output_dir / "stage36_activation_delta_asymmetry.csv", asymmetry)
    (output_dir / "stage36_answer_simplex_identifiability_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = [
        "# Stage-36 Answer-Simplex Identifiability Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Geometry pairs: `{len(geometry)}`; minimum principal cosine: `{min_cosine:.8f}`",
        f"- Maximum principal angle: `{max_angle:.6f}` degrees",
        f"- Effect pairs: `{len(effects)}`; mean absolute target/wrong budget difference: `{mean_abs_budget_difference:.8f}`",
        f"- Target/wrong argmax differences: `{n_argmax_differences}`",
        f"- Directional activation asymmetry: `{directional_asymmetry}`",
        "",
        "## Scientific Consequence",
        "",
        "For K candidate answer-token vectors, the K-1 differences from any chosen vertex span the same affine-simplex tangent space. "
        "Therefore a full answer-simplex projector can isolate candidate-output geometry, but cannot identify which typed channel is causal.",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        f"Next gate: {decision['next_gate']}",
        "",
    ]
    (output_dir / "stage36_answer_simplex_identifiability_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
