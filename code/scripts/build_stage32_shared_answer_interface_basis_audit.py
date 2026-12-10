#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = {
    "target": "target_shared_answer_simplex_basis",
    "orthogonal": "orthogonal_shared_answer_simplex_residual",
    "random": "random_shared_answer_simplex_basis",
    "wrong": "wrong_channel_shared_answer_simplex_basis",
}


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
    seen: set[str] = set()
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
    value = row.get(key, "")
    return float(value) if value not in ("", None) else 0.0


def _as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(float(value)) if value not in ("", None) else 0


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _stage24_reference(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _basis_summary(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.exists():
        return {}
    return json.loads(candidate.read_text(encoding="utf-8"))


def _fit_rows(path: str | Path) -> list[dict[str, str]]:
    return _read_csv(path)


def _effect_rows(path: str | Path) -> list[dict[str, str]]:
    return _read_csv(path)


def _aggregate_fit_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("candidate_cell_id", ""), row.get("layer", ""))].append(row)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, group in grouped.items():
        out[key] = {
            "selection_rows_used": len(group),
            "selection_vectors_used": sum(_as_int(row, "n_delta_vectors") for row in group),
            "mean_answer_projected_delta_norm": sum(
                _as_float(row, "mean_answer_projected_delta_norm") for row in group
            )
            / len(group),
            "mean_raw_delta_norm": sum(_as_float(row, "mean_raw_delta_norm") for row in group)
            / len(group),
            "evidence_tier": group[0].get("evidence_tier", ""),
        }
    return out


def _aggregate_eval_rows(
    rows: list[dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        split = row.get("stage32_split", "")
        if split != "evaluation":
            continue
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""), row.get("stage20_subspace_patch_type", ""))
        grouped[key].append(row)
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, group in grouped.items():
        out[key] = {
            "n": len(group),
            "mean_signed_budget_effect": sum(_as_float(row, "signed_budget_effect") for row in group)
            / len(group),
            "expected_argmax_success_rate": sum(
                _as_float(row, "expected_argmax_success") for row in group
            )
            / len(group),
            "off_policy_leak_rate": sum(
                _as_float(row, "post_off_policy_leak") for row in group
            )
            / len(group),
            "evidence_tier": group[0].get("evidence_tier", ""),
            "stage32_basis_rank_effective": group[0].get("stage32_basis_rank_effective", ""),
            "stage32_basis_energy_captured": group[0].get("stage32_basis_energy_captured", ""),
            "stage32_selection_rows_used": group[0].get("stage32_selection_rows_used", ""),
            "stage32_selection_vectors_used": group[0].get("stage32_selection_vectors_used", ""),
        }
    return out


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    refs = _stage24_reference(args.stage24_matrix)
    fit_agg = _aggregate_fit_rows(_fit_rows(args.fit_csv))
    eval_agg = _aggregate_eval_rows(_effect_rows(args.effects_csv))
    basis_info = _basis_summary(args.basis_summary)
    rows: list[dict[str, Any]] = []
    for cell, layer in sorted(refs, key=lambda value: (value[0], int(value[1]))):
        target = eval_agg.get((cell, layer, PATCH_TYPES["target"]), {})
        orthogonal = eval_agg.get((cell, layer, PATCH_TYPES["orthogonal"]), {})
        random = eval_agg.get((cell, layer, PATCH_TYPES["random"]), {})
        wrong = eval_agg.get((cell, layer, PATCH_TYPES["wrong"]), {})
        fit = fit_agg.get((cell, layer), {})
        ref = refs[(cell, layer)]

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
        max_control_effect = max(orthogonal_effect, random_effect, wrong_effect)
        max_control_argmax = max(orthogonal_argmax, random_argmax, wrong_argmax)
        selection_rows_used = _as_int(fit, "selection_rows_used")
        selection_vectors_used = _as_int(fit, "selection_vectors_used")
        basis_energy = _as_float(target, "stage32_basis_energy_captured")
        basis_rank = _as_int(target, "stage32_basis_rank_effective")

        selection_coverage = int(
            selection_rows_used >= args.min_selection_rows_per_cell_layer
            and selection_vectors_used >= args.min_selection_vectors_per_cell_layer
        )
        evaluation_coverage = int(
            target_n >= args.min_rows_per_gate
            and orthogonal_n >= args.min_rows_per_gate
            and random_n >= args.min_rows_per_gate
            and wrong_n >= args.min_rows_per_gate
        )
        coverage = int(selection_coverage and evaluation_coverage)
        budget = int(
            coverage
            and target_effect >= args.min_budget_effect
            and _safe_ratio(target_effect, _as_float(ref, "target_simplex_budget_effect"))
            >= args.min_reference_budget_ratio
        )
        argmax = int(coverage and target_argmax >= args.min_argmax_success_rate)
        specificity = int(
            coverage
            and target_effect >= max_control_effect + args.min_control_budget_gap
            and target_argmax >= max_control_argmax + args.min_control_argmax_gap
        )
        leak = int(coverage and target_leak <= args.max_off_policy_leak)
        gate = int(all([coverage, budget, argmax, specificity, leak]))
        rows.append(
            {
                "candidate_cell_id": cell,
                "layer": layer,
                "reference_stage24_target_budget": _as_float(ref, "target_simplex_budget_effect"),
                "reference_stage24_target_argmax": _as_float(ref, "target_simplex_argmax_success_rate"),
                "selection_rows_used": selection_rows_used,
                "selection_vectors_used": selection_vectors_used,
                "selection_coverage_gate_passed": selection_coverage,
                "evaluation_target_n": target_n,
                "evaluation_target_budget_effect": target_effect,
                "evaluation_target_argmax_success_rate": target_argmax,
                "evaluation_target_leak_rate": target_leak,
                "evaluation_target_to_reference_budget_ratio": _safe_ratio(
                    target_effect, _as_float(ref, "target_simplex_budget_effect")
                ),
                "evaluation_orthogonal_n": orthogonal_n,
                "evaluation_orthogonal_budget_effect": orthogonal_effect,
                "evaluation_orthogonal_argmax_success_rate": orthogonal_argmax,
                "evaluation_random_n": random_n,
                "evaluation_random_budget_effect": random_effect,
                "evaluation_random_argmax_success_rate": random_argmax,
                "evaluation_wrong_channel_n": wrong_n,
                "evaluation_wrong_channel_budget_effect": wrong_effect,
                "evaluation_wrong_channel_argmax_success_rate": wrong_argmax,
                "evaluation_max_control_budget_effect": max_control_effect,
                "evaluation_max_control_argmax_success_rate": max_control_argmax,
                "evaluation_target_minus_max_control_budget": target_effect - max_control_effect,
                "evaluation_target_minus_max_control_argmax": target_argmax - max_control_argmax,
                "coverage_gate_passed": coverage,
                "budget_gate_passed": budget,
                "argmax_gate_passed": argmax,
                "specificity_gate_passed": specificity,
                "leak_gate_passed": leak,
                "shared_answer_interface_basis_gate_passed": gate,
                "basis_rank_effective": basis_rank,
                "basis_energy_captured": basis_energy,
                "basis_summary_mode": basis_info.get("mode", ""),
                "basis_summary_rank": basis_info.get("effective_rank", ""),
                "basis_summary_energy": basis_info.get("energy_captured", ""),
                "basis_summary_selection_rows_used": basis_info.get("selection_rows_used", ""),
                "basis_summary_selection_vectors_used": basis_info.get("selection_vectors_used", ""),
                "evidence_tier": target.get("evidence_tier", ""),
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(rows)
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    passed = [row for row in rows if int(row["shared_answer_interface_basis_gate_passed"]) == 1]
    all_mock = bool(rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in rows)
    basis_info = {}
    if rows:
        basis_info = {
            "basis_rank_effective": rows[0].get("basis_rank_effective", ""),
            "basis_energy_captured": rows[0].get("basis_energy_captured", ""),
            "basis_summary_mode": rows[0].get("basis_summary_mode", ""),
        }
    if all_mock:
        decision = "stage32_mock_shared_answer_interface_basis_wiring_only_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_wiring_only_not_shared_basis_evidence"
    elif total and len(passed) == total:
        decision = "stage32_shared_answer_interface_basis_replicated_all_named_rows"
        readiness = "validated_real_shared_answer_interface_basis"
        paper_action = "promote_shared_answer_interface_basis_named_rows"
    elif passed:
        decision = "stage32_shared_answer_interface_basis_replicated_partial"
        readiness = "validated_real_partial_shared_answer_interface_basis"
        paper_action = "promote_only_shared_basis_replicated_named_rows"
    elif total and len(complete) == total:
        decision = "stage32_shared_answer_interface_basis_not_replicated"
        readiness = "validated_real_negative_shared_answer_interface_basis"
        paper_action = "keep_stage24_as_row_local_or_condition_local"
    else:
        decision = "stage32_shared_answer_interface_basis_incomplete"
        readiness = "partial_or_running_shared_answer_interface_basis"
        paper_action = "finish_stage32_before_changing_claims"
    best = max(
        rows,
        key=lambda row: (
            row["shared_answer_interface_basis_gate_passed"],
            row["evaluation_target_minus_max_control_budget"],
            row["evaluation_target_budget_effect"],
            row["evaluation_target_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "n_cell_layer_rows": total,
        "n_complete_rows": len(complete),
        "n_shared_answer_interface_basis_gate_passed_rows": len(passed),
        "complete_fraction": len(complete) / total if total else 0.0,
        "replication_pass_fraction": len(passed) / total if total else 0.0,
        "best_shared_answer_interface_basis_row": best,
        "basis": basis_info,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_selection_rows_per_cell_layer": args.min_selection_rows_per_cell_layer,
            "min_selection_vectors_per_cell_layer": args.min_selection_vectors_per_cell_layer,
            "min_budget_effect": args.min_budget_effect,
            "min_reference_budget_ratio": args.min_reference_budget_ratio,
            "min_argmax_success_rate": args.min_argmax_success_rate,
            "min_control_budget_gap": args.min_control_budget_gap,
            "min_control_argmax_gap": args.min_control_argmax_gap,
            "max_off_policy_leak": args.max_off_policy_leak,
        },
        "allowed_now": (
            "Stage-32 can support only named shared answer-interface basis rows that "
            "replicate the Stage-24 held-out effect while beating orthogonal, "
            "random, and wrong-channel controls on the evaluation split."
        ),
        "forbidden_now": (
            "Do not claim broad internal belief control, non-final policy/query "
            "mediation, broad model-family transfer, or writer localization from "
            "Stage-32. A positive result is still bounded to the tested 7B rows."
        ),
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-32 Shared Answer-Interface Basis Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Complete rows: `{decision['n_complete_rows']}`",
        f"- Gate-passed rows: `{decision['n_shared_answer_interface_basis_gate_passed_rows']}`",
        f"- Basis rank: `{decision['basis'].get('basis_rank_effective', '')}`",
        f"- Basis energy captured: `{decision['basis'].get('basis_energy_captured', '')}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | layer | selection rows | eval target budget | eval target argmax | eval leak | target/ref | orth budget | random budget | wrong budget | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {selection_rows_used} | "
            "{evaluation_target_budget_effect:.4f} | {evaluation_target_argmax_success_rate:.3f} | "
            "{evaluation_target_leak_rate:.3f} | {evaluation_target_to_reference_budget_ratio:.3f} | "
            "{evaluation_orthogonal_budget_effect:.4f} | {evaluation_random_budget_effect:.4f} | "
            "{evaluation_wrong_channel_budget_effect:.4f} | {shared_answer_interface_basis_gate_passed} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit asks whether the Stage-24 named rows are explained by one "
            "shared low-rank answer-interface basis fit on selection items and "
            "validated on held-out items.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-32 shared answer-interface basis runs.")
    parser.add_argument(
        "--fit-csv",
        default="runs/stage32_shared_answer_interface_basis_qwen25_7b_20260711/stage32_shared_basis_fit.csv",
    )
    parser.add_argument(
        "--effects-csv",
        default="runs/stage32_shared_answer_interface_basis_qwen25_7b_20260711/stage32_shared_answer_interface_effects.csv",
    )
    parser.add_argument(
        "--basis-summary",
        default="runs/stage32_shared_answer_interface_basis_qwen25_7b_20260711/stage32_shared_basis_summary.json",
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_7b_shared_answer_basis")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-selection-rows-per-cell-layer", type=int, default=10)
    parser.add_argument("--min-selection-vectors-per-cell-layer", type=int, default=10)
    parser.add_argument("--min-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-reference-budget-ratio", type=float, default=0.20)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.35)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage32_shared_answer_interface_basis_matrix.csv", rows)
    _write_json(output_dir / "stage32_shared_answer_interface_basis_decision.json", decision)
    _write_text(output_dir / "stage32_shared_answer_interface_basis_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-32 shared answer-interface basis audit to {output_dir}")


if __name__ == "__main__":
    main()
