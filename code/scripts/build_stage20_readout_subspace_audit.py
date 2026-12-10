#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    candidate = Path(path)
    if not candidate.exists():
        return []
    with candidate.open("r", encoding="utf-8", newline="") as handle:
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


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0.0)


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _stage20_summaries(run_dirs: list[str]) -> dict[tuple[str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for run_dir in run_dirs:
        for row in _read_csv(Path(run_dir) / "stage20_readout_subspace_summary.csv"):
            key = (
                row.get("candidate_cell_id", ""),
                row.get("layer", ""),
                row.get("stage20_subspace_patch_type", ""),
            )
            enriched = dict(row)
            enriched["run_dir"] = run_dir
            out[key] = enriched
    return out


def _stage19_reference(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
    }


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    summaries = _stage20_summaries(args.run_dirs)
    stage19 = _stage19_reference(args.stage19_matrix)
    cell_layers = sorted(
        {
            (cell, layer)
            for cell, layer, patch_type in summaries
            if patch_type == "target_readout_subspace"
        },
        key=lambda value: (value[0], int(value[1])),
    )
    rows: list[dict[str, Any]] = []
    for cell, layer in cell_layers:
        target = summaries.get((cell, layer, "target_readout_subspace"), {})
        orthogonal = summaries.get((cell, layer, "orthogonal_residual"), {})
        random = summaries.get((cell, layer, "random_readout_direction"), {})
        wrong = summaries.get((cell, layer, "wrong_channel_readout_subspace"), {})
        ref = stage19.get((cell, layer), {})

        target_n = _as_int(target, "n")
        orthogonal_n = _as_int(orthogonal, "n")
        random_n = _as_int(random, "n")
        wrong_n = _as_int(wrong, "n")
        target_effect = _as_float(target, "mean_signed_budget_effect")
        target_argmax = _as_float(target, "expected_argmax_success_rate")
        target_leak = _as_float(target, "off_policy_leak_rate")
        orthogonal_effect = _as_float(orthogonal, "mean_signed_budget_effect")
        orthogonal_argmax = _as_float(orthogonal, "expected_argmax_success_rate")
        random_effect = _as_float(random, "mean_signed_budget_effect")
        random_argmax = _as_float(random, "expected_argmax_success_rate")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        wrong_argmax = _as_float(wrong, "expected_argmax_success_rate")
        ref_effect = _as_float(ref, "candidate_budget_effect")
        ref_argmax = _as_float(ref, "candidate_argmax_success_rate")
        max_control_effect = max(orthogonal_effect, random_effect, wrong_effect)
        max_control_argmax = max(orthogonal_argmax, random_argmax, wrong_argmax)
        coverage = int(
            target_n >= args.min_rows_per_gate
            and orthogonal_n >= args.min_rows_per_gate
            and random_n >= args.min_rows_per_gate
            and wrong_n >= args.min_rows_per_gate
            and bool(ref)
        )
        reproduction = int(
            coverage
            and target_effect >= args.min_subspace_budget_effect
            and _safe_ratio(target_effect, ref_effect) >= args.min_stage19_budget_ratio
        )
        argmax_gate = int(coverage and target_argmax >= args.min_argmax_success_rate)
        specificity = int(
            coverage
            and target_effect >= max_control_effect + args.min_control_budget_gap
            and target_argmax >= max_control_argmax + args.min_control_argmax_gap
        )
        orthogonal_collapse = int(
            coverage
            and (
                _safe_ratio(orthogonal_effect, ref_effect) <= args.max_orthogonal_stage19_ratio
                or target_effect >= orthogonal_effect + args.min_control_budget_gap
            )
        )
        leak = int(coverage and target_leak <= args.max_off_policy_leak)
        gate = int(
            all([coverage, reproduction, argmax_gate, specificity, orthogonal_collapse, leak])
        )
        rows.append(
            {
                "candidate_cell_id": cell,
                "layer": layer,
                "coverage_gate_passed": coverage,
                "stage19_budget_effect": ref_effect,
                "stage19_argmax_success_rate": ref_argmax,
                "target_subspace_n": target_n,
                "target_subspace_budget_effect": target_effect,
                "target_subspace_argmax_success_rate": target_argmax,
                "target_subspace_leak_rate": target_leak,
                "target_to_stage19_budget_ratio": _safe_ratio(target_effect, ref_effect),
                "orthogonal_n": orthogonal_n,
                "orthogonal_budget_effect": orthogonal_effect,
                "orthogonal_argmax_success_rate": orthogonal_argmax,
                "orthogonal_to_stage19_budget_ratio": _safe_ratio(orthogonal_effect, ref_effect),
                "random_n": random_n,
                "random_budget_effect": random_effect,
                "random_argmax_success_rate": random_argmax,
                "wrong_channel_n": wrong_n,
                "wrong_channel_budget_effect": wrong_effect,
                "wrong_channel_argmax_success_rate": wrong_argmax,
                "max_control_budget_effect": max_control_effect,
                "max_control_argmax_success_rate": max_control_argmax,
                "target_minus_max_control_budget": target_effect - max_control_effect,
                "target_minus_max_control_argmax": target_argmax - max_control_argmax,
                "reproduction_gate_passed": reproduction,
                "argmax_gate_passed": argmax_gate,
                "specificity_gate_passed": specificity,
                "orthogonal_collapse_gate_passed": orthogonal_collapse,
                "leak_gate_passed": leak,
                "readout_subspace_gate_passed": gate,
                "evidence_tier": target.get("evidence_tier", ""),
                "run_dir": target.get("run_dir", ""),
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(rows)
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    passed = [row for row in rows if int(row["readout_subspace_gate_passed"]) == 1]
    all_mock = bool(rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in rows)
    cells = sorted({row["candidate_cell_id"] for row in rows})
    pass_cells = sorted({row["candidate_cell_id"] for row in passed})
    if all_mock:
        decision = "stage20_mock_readout_subspace_audit_passed_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_wiring_only_not_mechanism_evidence"
    elif total and len(pass_cells) == len(cells) and cells:
        decision = "stage20_readout_subspace_generalized_candidate"
        readiness = "validated_real_readout_subspace_candidate"
        paper_action = "promote_named_readout_subspace_candidates_only"
    elif passed:
        decision = "stage20_readout_subspace_partial_candidate"
        readiness = "validated_real_readout_subspace_partial"
        paper_action = "promote_named_subspace_rows_only"
    elif total and len(complete) == total:
        decision = "stage20_readout_subspace_not_found"
        readiness = "validated_real_negative_readout_subspace_audit"
        paper_action = "keep_stage19_layer_candidates_as_whole_hidden_readout_only"
    else:
        decision = "stage20_readout_subspace_incomplete"
        readiness = "partial_or_running_readout_subspace_audit"
        paper_action = "finish_stage20_before_changing_mechanism_claims"
    best = max(
        rows,
        key=lambda row: (
            row["readout_subspace_gate_passed"],
            row["target_minus_max_control_budget"],
            row["target_subspace_budget_effect"],
            row["target_subspace_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_cell_layer_rows": total,
        "n_complete_rows": len(complete),
        "n_readout_subspace_gate_passed_rows": len(passed),
        "n_cells": len(cells),
        "n_cells_with_passed_subspace": len(pass_cells),
        "complete_fraction": len(complete) / total if total else 0.0,
        "readout_subspace_pass_fraction": len(passed) / total if total else 0.0,
        "best_readout_subspace_row": best,
        "run_dirs": args.run_dirs,
        "stage19_matrix": args.stage19_matrix,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_subspace_budget_effect": args.min_subspace_budget_effect,
            "min_stage19_budget_ratio": args.min_stage19_budget_ratio,
            "min_argmax_success_rate": args.min_argmax_success_rate,
            "min_control_budget_gap": args.min_control_budget_gap,
            "min_control_argmax_gap": args.min_control_argmax_gap,
            "max_orthogonal_stage19_ratio": args.max_orthogonal_stage19_ratio,
            "max_off_policy_leak": args.max_off_policy_leak,
        },
        "allowed_now": (
            "Stage-20 can support only named readout-subspace candidates whose target "
            "answer-logit contrast patch reproduces Stage-19 whole-hidden budget movement, "
            "crosses the typed argmax gate, stays low-leak, and beats orthogonal, random, "
            "and wrong-channel subspace controls."
        ),
        "forbidden_now": (
            "Do not claim broad internal belief control, non-final policy/query mediation, "
            "or full writer localization from Stage-20 alone."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-20 Readout-Subspace Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Complete rows: `{decision['n_complete_rows']}`",
        f"- Gate-passed rows: `{decision['n_readout_subspace_gate_passed_rows']}`",
        f"- Cells with passed subspace: `{decision['n_cells_with_passed_subspace']}/{decision['n_cells']}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | layer | stage19 budget | subspace budget | sub/stage19 | sub argmax | orth budget | random budget | wrong budget | max control | gap | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {stage19_budget_effect:.4f} | "
            "{target_subspace_budget_effect:.4f} | {target_to_stage19_budget_ratio:.3f} | "
            "{target_subspace_argmax_success_rate:.3f} | {orthogonal_budget_effect:.4f} | "
            "{random_budget_effect:.4f} | {wrong_channel_budget_effect:.4f} | "
            "{max_control_budget_effect:.4f} | {target_minus_max_control_budget:.4f} | "
            "{readout_subspace_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit tests whether Stage-19 whole-hidden readout-layer candidates are "
            "mediated by the target answer-logit contrast subspace. Passing rows must "
            "survive three shortcut controls: orthogonal residual, random direction, "
            "and matched wrong-channel subspace.",
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-20 readout-subspace runs.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage20_readout_subspace_full_20260710"],
    )
    parser.add_argument(
        "--stage19-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage19_readout_layer_sweep_matrix.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-subspace-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-stage19-budget-ratio", type=float, default=0.35)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.35)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-orthogonal-stage19-ratio", type=float, default=0.50)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage20_readout_subspace_matrix.csv", rows)
    _write_json(output_dir / "stage20_readout_subspace_decision.json", decision)
    _write_text(output_dir / "stage20_readout_subspace_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-20 readout-subspace audit to {output_dir}")


if __name__ == "__main__":
    main()
