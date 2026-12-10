#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = {
    "target_answer_simplex_subspace",
    "orthogonal_answer_simplex_residual",
    "random_answer_simplex_subspace",
    "wrong_channel_answer_simplex_subspace",
}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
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


def _patch_type(row: dict[str, str]) -> str:
    return row.get("stage20_subspace_patch_type", "")


def _stage24_positive(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _build_rows(
    stage24_plan: list[dict[str, str]],
    positives: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in stage24_plan:
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        patch_type = _patch_type(row)
        if key not in positives or patch_type not in PATCH_TYPES:
            continue
        ref = positives[key]
        rewritten: dict[str, Any] = dict(row)
        rewritten["protocol_stage"] = "stage33_high_capacity_anchor"
        rewritten["execution_id"] = (
            f"{row['candidate_cell_id']}__{row['item_id']}__stage33_{patch_type}"
            f"__layer{row['layer']}__{args.anchor_label}"
        )
        rewritten["reference_model"] = args.reference_model
        rewritten["replication_model"] = args.anchor_model
        rewritten["replication_label"] = args.anchor_label
        rewritten["evidence_tier"] = "execution_plan_not_run"
        rewritten["stage33_reference_candidate_cell_id"] = row.get("candidate_cell_id", "")
        rewritten["stage33_reference_layer"] = row.get("layer", "")
        rewritten["stage33_anchor_model"] = args.anchor_model
        rewritten["stage33_anchor_label"] = args.anchor_label
        rewritten["stage33_anchor_role"] = args.anchor_role
        rewritten["stage33_reference_stage24_target_budget"] = ref.get(
            "target_simplex_budget_effect", ""
        )
        rewritten["stage33_reference_stage24_target_argmax"] = ref.get(
            "target_simplex_argmax_success_rate", ""
        )
        rewritten["stage33_reference_stage24_control_gap"] = ref.get(
            "target_minus_max_control_budget", ""
        )
        rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    positives: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "decision": (
            "stage33_high_capacity_anchor_plan_ready"
            if rows
            else "stage33_high_capacity_anchor_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_stage24_positive_source_rows": len(positives),
        "selected_source_rows": [
            {"candidate_cell_id": cell, "reference_layer": layer}
            for cell, layer in sorted(positives, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "anchor_model": args.anchor_model,
        "anchor_label": args.anchor_label,
        "anchor_role": args.anchor_role,
        "source_stage24_plan": args.stage24_plan,
        "source_stage24_matrix": args.stage24_matrix,
        "patch_types": sorted({str(row["stage20_subspace_patch_type"]) for row in rows}),
        "allowed_now": (
            "Stage-33 tests whether the Stage-24 named Qwen2.5-7B answer-interface "
            "geometry has a second high-capacity text-model anchor under the same "
            "answer-simplex intervention object, rows, controls, and thresholds."
        ),
        "forbidden_now": (
            "Do not claim capacity-threshold generality, broad model-family transfer, "
            "or internal belief control before real Stage-33 rows pass the full "
            "coverage, budget, argmax, leak, and specificity gate."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-33 High-Capacity Anchor Plan",
            "",
            f"- Decision: `{decision['decision']}`",
            f"- Readiness: `{decision['readiness']}`",
            f"- Execution rows: `{decision['n_execution_rows']}`",
            f"- Stage-24 source rows: `{decision['n_stage24_positive_source_rows']}`",
            f"- Reference model: `{args.reference_model}`",
            f"- Anchor model: `{args.anchor_model}`",
            f"- Anchor label: `{args.anchor_label}`",
            "",
            "## Purpose",
            "",
            "Stage-24 established named answer-interface geometry in Qwen2.5-7B. "
            "Stage-33 asks the next oral-relevant question: is that positive a "
            "single checkpoint artifact, or does the same gate survive on a second "
            "high-capacity Qwen-architecture text anchor?",
            "",
            "The experiment deliberately keeps the same named rows, answer-simplex "
            "patch types, held-out items, and matched controls. A positive result "
            "would support a second high-capacity anchor. A negative result keeps "
            "the paper at a single-Qwen2.5-7B positive boundary.",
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
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-33 high-capacity anchor rows.")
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
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--anchor-model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--anchor-label", default="deepseek_r1_distill_qwen_7b")
    parser.add_argument(
        "--anchor-role",
        default="second_high_capacity_qwen_architecture_text_anchor",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positives = _stage24_positive(args.stage24_matrix)
    rows = _build_rows(_read_csv(args.stage24_plan), positives, args)
    decision = _decision(rows, positives, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage33_high_capacity_anchor_plan.csv", rows)
    _write_json(output_dir / "stage33_high_capacity_anchor_plan.json", decision)
    _write_text(output_dir / "stage33_high_capacity_anchor_plan.md", _markdown(decision, args))
    print(f"wrote Stage-33 high-capacity anchor plan to {output_dir}")


if __name__ == "__main__":
    main()
