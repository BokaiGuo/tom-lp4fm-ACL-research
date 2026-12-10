#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_stage25_functional_answer_simplex_model_family_audit import (  # noqa: E402
    _decision as _stage25_decision,
    _matrix_rows,
    _write_csv,
    _write_json,
    _write_text,
)


DECISION_MAP = {
    "stage25_mock_functional_model_family_passed_not_evidence": (
        "stage27_mock_scale_threshold_passed_not_evidence",
        "mock_smoke_only",
        "use_as_runner_wiring_only_not_scale_threshold_evidence",
    ),
    "stage25_functional_answer_simplex_model_family_replicated_all_named_rows": (
        "stage27_scale_threshold_answer_simplex_replicated_all_named_rows",
        "validated_real_intermediate_scale_functional_replication",
        "promote_intermediate_scale_answer_interface_threshold_candidate",
    ),
    "stage25_functional_answer_simplex_model_family_replicated_partial": (
        "stage27_scale_threshold_answer_simplex_replicated_partial",
        "validated_real_partial_intermediate_scale_functional_replication",
        "promote_only_intermediate_scale_replicated_named_rows",
    ),
    "stage25_functional_answer_simplex_model_family_not_replicated": (
        "stage27_scale_threshold_answer_simplex_not_replicated",
        "validated_real_negative_intermediate_scale_functional_replication",
        "treat_intermediate_scale_as_negative_threshold_boundary",
    ),
    "stage25_functional_answer_simplex_model_family_incomplete": (
        "stage27_scale_threshold_answer_simplex_incomplete",
        "partial_or_running_intermediate_scale_functional_replication",
        "finish_stage27_before_changing_scale_threshold_claims",
    ),
}


def _remap_decision(base: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    decision, readiness, paper_action = DECISION_MAP.get(
        base.get("decision", ""),
        (
            "stage27_scale_threshold_answer_simplex_incomplete",
            "partial_or_running_intermediate_scale_functional_replication",
            "finish_stage27_before_changing_scale_threshold_claims",
        ),
    )
    out = dict(base)
    out.update(
        {
            "decision": decision,
            "readiness": readiness,
            "paper_action": paper_action,
            "scale_model": args.scale_model,
            "scale_label": args.scale_label,
            "threshold_hypothesis": args.threshold_hypothesis,
            "source_stage25_negative": args.stage25_decision,
            "source_stage26_negative": args.stage26_decision,
            "allowed_now": (
                "Stage-27 can support only an intermediate-scale functional "
                "answer-simplex replication claim for named source rows. The layer "
                "must be selected on the selection split and pass the independent "
                "evaluation split against orthogonal, random-subspace, and "
                "wrong-channel controls."
            ),
            "forbidden_now": (
                "Do not claim broad model-family transfer, broad internal belief "
                "control, non-final policy/query mediation, or writer localization "
                "from Stage-27. A negative result is a scale-threshold boundary, not "
                "evidence that the 7B named rows are invalid."
            ),
        }
    )
    return out


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-27 Scale-Threshold Answer-Simplex Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Scale model: `{decision['scale_model']}`",
        f"- Source rows: `{decision.get('n_source_rows', 0)}`",
        f"- Complete source rows: `{decision.get('n_complete_source_rows', 0)}`",
        f"- Gate-passed source rows: `{decision.get('n_functional_model_family_gate_passed_rows', 0)}`",
        f"- Functional layers: `{', '.join(decision.get('functional_layers', []))}`",
        "",
        "## Split-Half Selected Functional Layer Per Source Row",
        "",
        "| cell | ref layer | selected layer | ref budget | selection gap | eval budget | eval/ref | eval argmax | eval leak | eval gap | eval gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decision.get("best_rows_by_source", []):
        lines.append(
            "| {candidate_cell_id} | {reference_layer} | {functional_layer} | "
            "{reference_stage24_target_budget:.4f} | "
            "{selection_target_minus_max_control_budget:.4f} | "
            "{target_simplex_budget_effect:.4f} | "
            "{target_to_reference_budget_ratio:.3f} | "
            "{target_simplex_argmax_success_rate:.3f} | "
            "{target_simplex_leak_rate:.3f} | "
            "{target_minus_max_control_budget:.4f} | "
            "{functional_answer_simplex_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Full Layer Sweep",
            "",
            "| cell | ref layer | functional layer | selection budget | selection gap | eval budget | eval argmax | eval wrong budget | eval gap | eval gate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {reference_layer} | {functional_layer} | "
            "{selection_target_simplex_budget_effect:.4f} | "
            "{selection_target_minus_max_control_budget:.4f} | "
            "{target_simplex_budget_effect:.4f} | "
            "{target_simplex_argmax_success_rate:.3f} | "
            "{evaluation_wrong_channel_budget_effect:.4f} | "
            "{target_minus_max_control_budget:.4f} | "
            "{functional_answer_simplex_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage-27 maps the boundary opened by the 1.5B negative results onto an "
            "intermediate model scale. It uses the same four answer-simplex arms and "
            "the same split-half functional-layer discipline as Stage-25, but the "
            "claim is scale-threshold mapping: whether the 7B answer-interface "
            "geometry appears at this scale, not whether broad model-family transfer "
            "has been proven.",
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
        description="Audit Stage-27 intermediate-scale answer-simplex runs."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage27_scale_threshold_answer_simplex_qwen25_3b_20260711"],
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument(
        "--stage25-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage25_functional_answer_simplex_model_family_decision.json"
        ),
    )
    parser.add_argument(
        "--stage26-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage26_eligible_functional_answer_simplex_decision.json"
        ),
    )
    parser.add_argument("--scale-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--scale-label", default="qwen25_3b_scale_threshold")
    parser.add_argument("--replication-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_3b_scale_threshold")
    parser.add_argument("--functional-layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
    parser.add_argument(
        "--threshold-hypothesis",
        default="answer_interface_geometry_emerges_between_1p5b_and_7b",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-reference-budget-ratio", type=float, default=0.15)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.35)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    decision = _remap_decision(_stage25_decision(rows, args), args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage27_scale_threshold_answer_simplex_matrix.csv", rows)
    _write_json(output_dir / "stage27_scale_threshold_answer_simplex_decision.json", decision)
    _write_text(
        output_dir / "stage27_scale_threshold_answer_simplex_audit.md",
        _markdown(decision, rows),
    )
    print(f"wrote Stage-27 scale-threshold answer-simplex audit to {output_dir}")


if __name__ == "__main__":
    main()
