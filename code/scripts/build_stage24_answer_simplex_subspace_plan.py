#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


PATCH_REWRITE = {
    "target_readout_subspace": (
        "target_answer_simplex_subspace",
        "target_answer_simplex_subspace_patch",
        "answer_simplex_candidate",
    ),
    "orthogonal_residual": (
        "orthogonal_answer_simplex_residual",
        "orthogonal_answer_simplex_residual_patch",
        "orthogonal_answer_simplex_control",
    ),
    "random_readout_direction": (
        "random_answer_simplex_subspace",
        "random_answer_simplex_subspace_control",
        "random_answer_simplex_control",
    ),
    "wrong_channel_readout_subspace": (
        "wrong_channel_answer_simplex_subspace",
        "wrong_channel_answer_simplex_subspace_control",
        "wrong_channel_answer_simplex_control",
    ),
}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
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


def _patch_type(row: dict[str, str]) -> str:
    return row.get("stage20_subspace_patch_type", "")


def _stage23_positive(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("heldout_item_replication_gate_passed") == "1"
    }


def _build_rows(
    stage23_rows: list[dict[str, str]],
    positive: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in stage23_rows:
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        old_patch = _patch_type(row)
        if key not in positive or old_patch not in PATCH_REWRITE:
            continue
        patch_type, arm, control_role = PATCH_REWRITE[old_patch]
        ref = positive[key]
        rewritten: dict[str, Any] = dict(row)
        rewritten["protocol_stage"] = "stage24_answer_simplex_subspace"
        rewritten["execution_id"] = (
            f"{row['candidate_cell_id']}__{row['item_id']}__stage24_{patch_type}"
            f"__layer{row['layer']}__{args.replication_label}"
        )
        rewritten["arm"] = arm
        rewritten["control_role"] = control_role
        rewritten["stage20_subspace_patch_type"] = patch_type
        rewritten["evidence_tier"] = "execution_plan_not_run"
        rewritten["reference_model"] = args.reference_model
        rewritten["replication_label"] = args.replication_label
        rewritten["source_stage23_target_budget"] = ref.get(
            "target_subspace_budget_effect", ""
        )
        rewritten["source_stage23_target_argmax"] = ref.get(
            "target_subspace_argmax_success_rate", ""
        )
        rewritten["source_stage23_control_gap"] = ref.get(
            "target_minus_max_control_budget", ""
        )
        rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    positive: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "decision": (
            "stage24_answer_simplex_subspace_plan_ready"
            if rows
            else "stage24_answer_simplex_subspace_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_selected_cell_layers": len(positive),
        "selected_cell_layers": [
            {"candidate_cell_id": cell, "layer": layer}
            for cell, layer in sorted(positive, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "replication_label": args.replication_label,
        "source_stage23_plan": args.stage23_plan,
        "source_stage23_matrix": args.stage23_matrix,
        "patch_types": sorted({str(row["stage20_subspace_patch_type"]) for row in rows}),
        "allowed_now": (
            "Stage-24 is a causal answer-simplex subspace plan: it tests whether "
            "the Stage-23 held-out replicated rows survive a pre-registered typed "
            "answer-channel subspace spanning the target answer against all other "
            "typed candidates."
        ),
        "forbidden_now": (
            "Do not claim learned/causal subspace mediation before real Stage-24 "
            "rows pass coverage, target budget, argmax, leak, and orthogonal/random/"
            "wrong-channel specificity gates."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    lines = [
        "# Stage-24 Answer-Simplex Subspace Plan",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Execution rows: `{decision['n_execution_rows']}`",
        f"- Selected cell-layer rows: `{decision['n_selected_cell_layers']}`",
        f"- Reference model: `{args.reference_model}`",
        "",
        "## Purpose",
        "",
        "Stage-23 shows that the one-dimensional target readout-subspace rows "
        "replicate on held-out same-model items. Stage-24 asks whether the effect "
        "belongs to a typed answer-channel subspace rather than a single "
        "target-vs-current-competitor direction. The target subspace is the "
        "orthonormal span of target-answer unembedding contrasts against all other "
        "typed answer candidates.",
        "",
        "## Claim Boundary",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
        "## Inputs",
        "",
        f"- Stage-23 plan: `{args.stage23_plan}`",
        f"- Stage-23 matrix: `{args.stage23_matrix}`",
        f"- Output dir: `{args.output_dir}`",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-24 answer-simplex subspace rows.")
    parser.add_argument(
        "--stage23-plan",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage23_heldout_item_replication_plan.csv"
        ),
    )
    parser.add_argument(
        "--stage23-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage23_heldout_item_replication_matrix.csv"
        ),
    )
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_7b_probe_train_items")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive = _stage23_positive(args.stage23_matrix)
    rows = _build_rows(_read_csv(args.stage23_plan), positive, args)
    decision = _decision(rows, positive, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage24_answer_simplex_subspace_plan.csv", rows)
    _write_json(output_dir / "stage24_answer_simplex_subspace_plan.json", decision)
    _write_text(output_dir / "stage24_answer_simplex_subspace_plan.md", _markdown(decision, args))
    print(f"wrote Stage-24 answer-simplex subspace plan to {output_dir}")


if __name__ == "__main__":
    main()
