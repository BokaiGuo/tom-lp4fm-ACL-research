#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_stage26_eligible_functional_answer_simplex_audit import (  # noqa: E402
    _decision as _stage26_decision,
    _matrix_rows,
    _write_csv,
    _write_json,
    _write_text,
)


DECISION_MAP = {
    "stage26_eligible_functional_answer_simplex_replicated_all_named_rows": (
        "stage28_eligible_scale_threshold_replicated_all_named_rows",
        "validated_no_gpu_intermediate_scale_eligible_functional_transfer",
        "promote_eligible_conditioned_intermediate_scale_threshold_rows",
    ),
    "stage26_eligible_functional_answer_simplex_replicated_partial": (
        "stage28_eligible_scale_threshold_replicated_partial",
        "validated_no_gpu_partial_intermediate_scale_eligible_functional_transfer",
        "promote_only_eligible_intermediate_scale_threshold_rows",
    ),
    "stage26_eligible_functional_answer_simplex_not_replicated": (
        "stage28_eligible_scale_threshold_not_replicated",
        "validated_no_gpu_negative_intermediate_scale_eligible_functional_transfer",
        "treat_stage27_negative_as_not_caused_by_ineligible_items",
    ),
    "stage26_eligible_functional_answer_simplex_incomplete": (
        "stage28_eligible_scale_threshold_incomplete",
        "partial_or_low_eligible_coverage_intermediate_scale",
        "finish_stage27_or_stage28_before_changing_scale_threshold_claims",
    ),
}


def _missing_run_decision(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "decision": "stage28_eligible_scale_threshold_waiting_for_stage27_run",
        "readiness": "blocked_until_stage27_effect_rows_exist",
        "paper_action": "run_stage27_before_stage28_eligible_reanalysis",
        "n_source_rows": 0,
        "n_complete_source_rows": 0,
        "n_eligible_functional_gate_passed_rows": 0,
        "n_layer_rows": 0,
        "stage27_run_dir": args.stage27_run_dir,
        "scale_model": args.scale_model,
        "scale_label": args.scale_label,
        "allowed_now": (
            "Stage-28 is only an eligible-row rescue audit for completed Stage-27 "
            "effect rows. Before the completed Stage-27 effect file exists, it is "
            "a blocked analysis plan."
        ),
        "forbidden_now": (
            "Do not infer eligible-row transfer, transfer failure, or model-scale "
            "thresholds from Stage-28 before the completed Stage-27 effect file exists."
        ),
        "best_rows_by_source": [],
        "best_eligible_functional_row": {},
    }


def _remap_decision(base: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    decision, readiness, paper_action = DECISION_MAP.get(
        base.get("decision", ""),
        (
            "stage28_eligible_scale_threshold_incomplete",
            "partial_or_low_eligible_coverage_intermediate_scale",
            "finish_stage27_or_stage28_before_changing_scale_threshold_claims",
        ),
    )
    out = dict(base)
    out.update(
        {
            "decision": decision,
            "readiness": readiness,
            "paper_action": paper_action,
            "stage27_run_dir": args.stage27_run_dir,
            "scale_model": args.scale_model,
            "scale_label": args.scale_label,
            "allowed_now": (
                "Stage-28 tests whether a Stage-27 intermediate-scale negative is "
                "explained away by item/layer cases without remaining target flip "
                "budget. It can support only eligibility-conditioned named rows."
            ),
            "forbidden_now": (
                "Do not claim broad model-family transfer, broad internal belief "
                "control, non-final policy/query mediation, or writer localization "
                "from eligibility-conditioned no-GPU reanalysis."
            ),
        }
    )
    return out


def _markdown(decision: dict[str, Any]) -> str:
    lines = [
        "# Stage-28 Eligible Scale-Threshold Answer-Simplex Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Scale model: `{decision.get('scale_model', '')}`",
        f"- Source rows: `{decision.get('n_source_rows', 0)}`",
        f"- Complete source rows: `{decision.get('n_complete_source_rows', 0)}`",
        f"- Gate-passed source rows: `{decision.get('n_eligible_functional_gate_passed_rows', 0)}`",
        f"- Minimum pre-target budget: `{decision.get('min_pre_target_budget', 'NA')}`",
        "",
        "## Selected Rows",
        "",
        "| cell | ref layer | selected layer | selection n | eval n | eval budget | eval argmax | eval leak | eval gap | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decision.get("best_rows_by_source", []):
        lines.append(
            "| {candidate_cell_id} | {reference_layer} | {functional_layer} | "
            "{selection_eligible_n} | {evaluation_eligible_n} | "
            "{target_budget:.4f} | {target_argmax:.3f} | {target_leak:.3f} | "
            "{target_minus_max_control_budget:.4f} | "
            "{eligible_functional_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage-28 is the no-GPU rescue audit paired to Stage-27. It keeps only "
            "item/layer cases where the target arm has enough pre-target budget and "
            "the pre-argmax is not already target, then reruns the split-half "
            "functional-layer gate on the same four answer-simplex arms.",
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
    parser = argparse.ArgumentParser(
        description="Audit eligible-only Stage-27 intermediate-scale effects."
    )
    parser.add_argument(
        "--stage27-run-dir",
        default="runs/stage27_scale_threshold_answer_simplex_qwen25_3b_20260711",
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument("--scale-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--scale-label", default="qwen25_3b_scale_threshold")
    parser.add_argument("--functional-layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-pre-target-budget", type=float, default=0.5)
    parser.add_argument("--min-rows-per-gate", type=int, default=5)
    parser.add_argument("--min-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-reference-budget-ratio", type=float, default=0.15)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.35)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    effect_path = Path(args.stage27_run_dir) / "stage20_readout_subspace_effects.csv"
    if not effect_path.exists():
        decision = _missing_run_decision(args)
        _write_json(output_dir / "stage28_eligible_scale_threshold_decision.json", decision)
        _write_text(output_dir / "stage28_eligible_scale_threshold_audit.md", _markdown(decision))
        print(f"wrote blocked Stage-28 eligible scale-threshold audit to {output_dir}")
        return

    # Reuse the Stage-26 implementation by passing the Stage-27 run directory
    # through the same argument name expected by the underlying helper.
    args.stage25_run_dir = args.stage27_run_dir
    rows = _matrix_rows(args)
    decision = _remap_decision(_stage26_decision(rows, args), args)
    _write_csv(output_dir / "stage28_eligible_scale_threshold_matrix.csv", rows)
    _write_json(output_dir / "stage28_eligible_scale_threshold_decision.json", decision)
    _write_text(output_dir / "stage28_eligible_scale_threshold_audit.md", _markdown(decision))
    print(f"wrote Stage-28 eligible scale-threshold audit to {output_dir}")


if __name__ == "__main__":
    main()
