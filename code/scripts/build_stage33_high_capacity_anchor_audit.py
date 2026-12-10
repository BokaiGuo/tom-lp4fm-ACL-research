#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = {
    "target": "target_answer_simplex_subspace",
    "orthogonal": "orthogonal_answer_simplex_residual",
    "random": "random_answer_simplex_subspace",
    "wrong": "wrong_channel_answer_simplex_subspace",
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
    return float(row.get(key, "0") or 0.0)


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _stage24_reference(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _summaries(run_dirs: list[str]) -> dict[tuple[str, str, str], dict[str, str]]:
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


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    summaries = _summaries(args.run_dirs)
    refs = _stage24_reference(args.stage24_matrix)
    rows: list[dict[str, Any]] = []
    for cell, layer in sorted(refs, key=lambda value: (value[0], int(value[1]))):
        target = summaries.get((cell, layer, PATCH_TYPES["target"]), {})
        orthogonal = summaries.get((cell, layer, PATCH_TYPES["orthogonal"]), {})
        random = summaries.get((cell, layer, PATCH_TYPES["random"]), {})
        wrong = summaries.get((cell, layer, PATCH_TYPES["wrong"]), {})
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
        reference_effect = _as_float(ref, "target_simplex_budget_effect")
        reference_argmax = _as_float(ref, "target_simplex_argmax_success_rate")

        coverage = int(
            target_n >= args.min_rows_per_gate
            and orthogonal_n >= args.min_rows_per_gate
            and random_n >= args.min_rows_per_gate
            and wrong_n >= args.min_rows_per_gate
        )
        budget = int(
            coverage
            and target_effect >= args.min_budget_effect
            and _safe_ratio(target_effect, reference_effect) >= args.min_reference_budget_ratio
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
                "reference_model": args.reference_model,
                "anchor_model": args.anchor_model,
                "anchor_label": args.anchor_label,
                "coverage_gate_passed": coverage,
                "reference_stage24_target_budget": reference_effect,
                "reference_stage24_target_argmax": reference_argmax,
                "target_simplex_n": target_n,
                "target_simplex_budget_effect": target_effect,
                "target_simplex_argmax_success_rate": target_argmax,
                "target_simplex_leak_rate": target_leak,
                "target_to_reference_budget_ratio": _safe_ratio(
                    target_effect, reference_effect
                ),
                "orthogonal_n": orthogonal_n,
                "orthogonal_budget_effect": orthogonal_effect,
                "orthogonal_argmax_success_rate": orthogonal_argmax,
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
                "budget_gate_passed": budget,
                "argmax_gate_passed": argmax,
                "specificity_gate_passed": specificity,
                "leak_gate_passed": leak,
                "high_capacity_anchor_gate_passed": gate,
                "evidence_tier": target.get("evidence_tier", ""),
                "run_dir": target.get("run_dir", ""),
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(rows)
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    passed = [row for row in rows if int(row["high_capacity_anchor_gate_passed"]) == 1]
    all_mock = bool(rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in rows)
    if all_mock:
        decision = "stage33_mock_high_capacity_anchor_wiring_only_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_wiring_only_not_anchor_evidence"
    elif total and len(passed) == total:
        decision = "stage33_high_capacity_anchor_replicated_all_named_rows"
        readiness = "validated_real_second_high_capacity_anchor"
        paper_action = "promote_second_high_capacity_anchor_for_named_rows"
    elif passed:
        decision = "stage33_high_capacity_anchor_replicated_partial"
        readiness = "validated_real_partial_second_high_capacity_anchor"
        paper_action = "promote_only_anchor_replicated_named_rows"
    elif total and len(complete) == total:
        decision = "stage33_high_capacity_anchor_not_replicated"
        readiness = "validated_real_negative_second_high_capacity_anchor"
        paper_action = "keep_current_positive_as_single_qwen25_7b_anchor"
    else:
        decision = "stage33_high_capacity_anchor_incomplete"
        readiness = "partial_or_running_high_capacity_anchor"
        paper_action = "finish_stage33_before_changing_anchor_claims"
    best = max(
        rows,
        key=lambda row: (
            row["high_capacity_anchor_gate_passed"],
            row["target_minus_max_control_budget"],
            row["target_simplex_budget_effect"],
            row["target_simplex_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "n_cell_layer_rows": total,
        "n_complete_rows": len(complete),
        "n_high_capacity_anchor_gate_passed_rows": len(passed),
        "complete_fraction": len(complete) / total if total else 0.0,
        "replication_pass_fraction": len(passed) / total if total else 0.0,
        "best_high_capacity_anchor_row": best,
        "run_dirs": args.run_dirs,
        "stage24_matrix": args.stage24_matrix,
        "reference_model": args.reference_model,
        "anchor_model": args.anchor_model,
        "anchor_label": args.anchor_label,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_budget_effect": args.min_budget_effect,
            "min_reference_budget_ratio": args.min_reference_budget_ratio,
            "min_argmax_success_rate": args.min_argmax_success_rate,
            "min_control_budget_gap": args.min_control_budget_gap,
            "min_control_argmax_gap": args.min_control_argmax_gap,
            "max_off_policy_leak": args.max_off_policy_leak,
        },
        "allowed_now": (
            "Stage-33 can support only named second-anchor answer-interface rows "
            "that reproduce the Stage-24 answer-simplex effect while beating "
            "orthogonal, random, and wrong-channel controls under unchanged gates."
        ),
        "forbidden_now": (
            "Do not claim broad model-family transfer, internal belief control, "
            "non-final policy/query mediation, or writer localization from Stage-33. "
            "A positive result is a second high-capacity anchor only."
        ),
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-33 High-Capacity Anchor Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Reference model: `{decision['reference_model']}`",
        f"- Anchor model: `{decision['anchor_model']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Complete rows: `{decision['n_complete_rows']}`",
        f"- Gate-passed rows: `{decision['n_high_capacity_anchor_gate_passed_rows']}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | layer | ref budget | anchor budget | anchor/ref | anchor argmax | orth budget | random budget | wrong budget | gap | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {reference_stage24_target_budget:.4f} | "
            "{target_simplex_budget_effect:.4f} | {target_to_reference_budget_ratio:.3f} | "
            "{target_simplex_argmax_success_rate:.3f} | {orthogonal_budget_effect:.4f} | "
            "{random_budget_effect:.4f} | {wrong_channel_budget_effect:.4f} | "
            "{target_minus_max_control_budget:.4f} | {high_capacity_anchor_gate_passed} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit tests whether the named Stage-24 Qwen2.5-7B answer-interface "
            "geometry survives on a second high-capacity Qwen-architecture text "
            "anchor under unchanged rows, answer-simplex intervention object, and "
            "matched controls.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-33 high-capacity anchor runs.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage33_high_capacity_anchor_deepseek_r1_distill_qwen_7b_20260711"],
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--anchor-model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--anchor-label", default="deepseek_r1_distill_qwen_7b")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-reference-budget-ratio", type=float, default=0.25)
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
    _write_csv(output_dir / "stage33_high_capacity_anchor_matrix.csv", rows)
    _write_json(output_dir / "stage33_high_capacity_anchor_decision.json", decision)
    _write_text(output_dir / "stage33_high_capacity_anchor_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-33 high-capacity anchor audit to {output_dir}")


if __name__ == "__main__":
    main()
