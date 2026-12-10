#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_stage25_functional_answer_simplex_model_family_plan import (  # noqa: E402
    PATCH_TYPES,
    _layers,
    _patch_type,
    _read_csv,
    _stage24_positive,
    _write_csv,
    _write_json,
    _write_text,
)


def _hf_model_cache_dir(model: str) -> Path:
    model_dir = f"models--{model.replace('/', '--')}"
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache) / model_dir
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub" / model_dir
    return Path.home() / ".cache" / "huggingface" / "hub" / model_dir


def _build_rows(
    stage24_plan: list[dict[str, str]],
    positives: dict[tuple[str, str], dict[str, str]],
    layers: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in stage24_plan:
        source_key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        patch_type = _patch_type(row)
        if source_key not in positives or patch_type not in PATCH_TYPES:
            continue
        ref = positives[source_key]
        source_cell, source_layer = source_key
        for functional_layer in layers:
            rewritten: dict[str, Any] = dict(row)
            rewritten["protocol_stage"] = "stage27_scale_threshold_answer_simplex"
            rewritten["execution_id"] = (
                f"{source_cell}__{row['item_id']}__stage27_{patch_type}"
                f"__ref{source_layer}__functional{functional_layer}"
                f"__{args.scale_label}"
            )
            rewritten["layer"] = functional_layer
            rewritten["reference_model"] = args.reference_model
            rewritten["replication_model"] = args.scale_model
            rewritten["replication_label"] = args.scale_label
            rewritten["evidence_tier"] = "execution_plan_not_run"

            # Keep Stage-25 metadata names so the existing Stage-20 runner/audit path
            # remains compatible, and add Stage-27 names for provenance.
            rewritten["stage25_reference_candidate_cell_id"] = source_cell
            rewritten["stage25_reference_layer"] = source_layer
            rewritten["stage25_reference_stage24_target_budget"] = ref.get(
                "target_simplex_budget_effect", ""
            )
            rewritten["stage25_reference_stage24_target_argmax"] = ref.get(
                "target_simplex_argmax_success_rate", ""
            )
            rewritten["stage25_reference_stage24_control_gap"] = ref.get(
                "target_minus_max_control_budget", ""
            )
            rewritten["stage25_functional_layer_sweep"] = ",".join(layers)
            rewritten["stage25_replication_model"] = args.scale_model
            rewritten["stage25_replication_label"] = args.scale_label
            rewritten["stage27_reference_candidate_cell_id"] = source_cell
            rewritten["stage27_reference_layer"] = source_layer
            rewritten["stage27_reference_stage24_target_budget"] = ref.get(
                "target_simplex_budget_effect", ""
            )
            rewritten["stage27_reference_stage24_target_argmax"] = ref.get(
                "target_simplex_argmax_success_rate", ""
            )
            rewritten["stage27_reference_stage24_control_gap"] = ref.get(
                "target_minus_max_control_budget", ""
            )
            rewritten["stage27_functional_layer_sweep"] = ",".join(layers)
            rewritten["stage27_scale_model"] = args.scale_model
            rewritten["stage27_scale_label"] = args.scale_label
            rewritten["stage27_threshold_hypothesis"] = args.threshold_hypothesis
            rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    positives: dict[tuple[str, str], dict[str, str]],
    layers: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    cache_dir = _hf_model_cache_dir(args.scale_model)
    cache_present = cache_dir.is_dir()
    if not rows:
        decision = "stage27_scale_threshold_answer_simplex_plan_empty"
        readiness = "execution_plan_empty"
        paper_action = "repair_stage24_sources_before_scale_threshold_mapping"
    elif cache_present:
        decision = "stage27_scale_threshold_answer_simplex_plan_ready"
        readiness = "execution_plan_ready"
        paper_action = "queue_real_stage27_scale_threshold_run"
    else:
        decision = "stage27_scale_threshold_answer_simplex_plan_ready_model_artifact_blocked"
        readiness = "execution_plan_ready_model_artifact_blocked"
        paper_action = "download_or_mount_scale_model_before_real_stage27_run"
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "n_execution_rows": len(rows),
        "n_stage24_positive_source_rows": len(positives),
        "n_functional_layers": len(layers),
        "functional_layers": layers,
        "selected_source_rows": [
            {"candidate_cell_id": cell, "reference_layer": layer}
            for cell, layer in sorted(positives, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "scale_model": args.scale_model,
        "scale_label": args.scale_label,
        "threshold_hypothesis": args.threshold_hypothesis,
        "model_cache_dir": str(cache_dir),
        "model_cache_present": cache_present,
        "source_stage24_plan": args.stage24_plan,
        "source_stage24_matrix": args.stage24_matrix,
        "source_stage25_decision": args.stage25_decision,
        "source_stage26_decision": args.stage26_decision,
        "allowed_now": (
            "Stage-27 is a scale-threshold test, not a retry of the 1.5B transfer "
            "claim. A pass would show that the named Qwen2.5-7B answer-interface "
            "geometry has a functional counterpart at this intermediate scale under "
            "pre-registered split-half layer selection and matched controls."
        ),
        "forbidden_now": (
            "Do not claim broad model-family transfer, broad internal belief control, "
            "non-final policy/query mediation, or writer localization from the plan. "
            "If the model artifact is absent, the status is blocked, not negative."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-27 Scale-Threshold Answer-Simplex Plan",
            "",
            f"- Decision: `{decision['decision']}`",
            f"- Readiness: `{decision['readiness']}`",
            f"- Execution rows: `{decision['n_execution_rows']}`",
            f"- Stage-24 source rows: `{decision['n_stage24_positive_source_rows']}`",
            f"- Functional layers: `{', '.join(decision['functional_layers'])}`",
            f"- Reference model: `{args.reference_model}`",
            f"- Scale model: `{args.scale_model}`",
            f"- Model cache present: `{decision['model_cache_present']}`",
            f"- Model cache dir: `{decision['model_cache_dir']}`",
            "",
            "## Purpose",
            "",
            "Stage-22, Stage-25, and Stage-26 close the Qwen2.5-1.5B repair route. "
            "Stage-27 changes the mechanism question: does typed answer-interface "
            "geometry appear only above a model-scale threshold? It tests an "
            "intermediate scale with the same answer-simplex arms, the same "
            "pre-registered late layer sweep, and the same split-half layer "
            "selection/evaluation discipline.",
            "",
            "## Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
            "## Inputs",
            "",
            f"- Stage-24 plan: `{args.stage24_plan}`",
            f"- Stage-24 matrix: `{args.stage24_matrix}`",
            f"- Stage-25 decision: `{args.stage25_decision}`",
            f"- Stage-26 decision: `{args.stage26_decision}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage-27 scale-threshold answer-simplex rows."
    )
    parser.add_argument(
        "--stage24-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_plan.csv"
        ),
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
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--scale-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--scale-label", default="qwen25_3b_scale_threshold")
    parser.add_argument("--functional-layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
    parser.add_argument(
        "--threshold-hypothesis",
        default="answer_interface_geometry_emerges_between_1p5b_and_7b",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layers = _layers(args.functional_layers)
    positives = _stage24_positive(args.stage24_matrix)
    rows = _build_rows(_read_csv(args.stage24_plan), positives, layers, args)
    decision = _decision(rows, positives, layers, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage27_scale_threshold_answer_simplex_plan.csv", rows)
    _write_json(output_dir / "stage27_scale_threshold_answer_simplex_plan.json", decision)
    _write_json(output_dir / "stage27_scale_threshold_answer_simplex_decision.json", decision)
    _write_text(
        output_dir / "stage27_scale_threshold_answer_simplex_plan.md",
        _markdown(decision, args),
    )
    print(f"wrote Stage-27 scale-threshold answer-simplex plan to {output_dir}")


if __name__ == "__main__":
    main()
