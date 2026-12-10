#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PATCH_REWRITE = {
    "target_answer_simplex_subspace": (
        "target_shared_answer_simplex_basis",
        "target_shared_answer_simplex_basis_patch",
        "shared_answer_basis_candidate",
    ),
    "orthogonal_answer_simplex_residual": (
        "orthogonal_shared_answer_simplex_residual",
        "orthogonal_shared_answer_simplex_residual_patch",
        "orthogonal_shared_answer_basis_control",
    ),
    "random_answer_simplex_subspace": (
        "random_shared_answer_simplex_basis",
        "random_shared_answer_simplex_basis_control",
        "random_shared_answer_basis_control",
    ),
    "wrong_channel_answer_simplex_subspace": (
        "wrong_channel_shared_answer_simplex_basis",
        "wrong_channel_shared_answer_simplex_basis_control",
        "wrong_channel_shared_answer_basis_control",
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


def _stage24_positive(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _patch_type(row: dict[str, str]) -> str:
    return row.get("stage20_subspace_patch_type", "")


def _split_items(rows: list[dict[str, str]]) -> dict[str, str]:
    items = sorted({row["item_id"] for row in rows})
    return {
        item_id: ("selection" if idx % 2 == 0 else "evaluation")
        for idx, item_id in enumerate(items)
    }


def _stage24_lookup(
    rows: list[dict[str, str]],
) -> dict[tuple[str, str, str, str], dict[str, str]]:
    lookup: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in rows:
        lookup[
            (
                row.get("candidate_cell_id", ""),
                row.get("layer", ""),
                row.get("item_id", ""),
                _patch_type(row),
            )
        ] = row
    return lookup


def _rewrite_row(
    row: dict[str, str],
    ref: dict[str, str],
    split: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    old_patch = _patch_type(row)
    patch_type, arm, control_role = PATCH_REWRITE[old_patch]
    rewritten: dict[str, Any] = dict(row)
    rewritten["protocol_stage"] = "stage32_shared_answer_interface_basis"
    rewritten["execution_id"] = (
        f"{row['candidate_cell_id']}__{row['item_id']}__stage32_{patch_type}"
        f"__layer{row['layer']}__rank{args.basis_rank}__{split}"
        f"__{args.replication_label}"
    )
    rewritten["arm"] = arm
    rewritten["control_role"] = control_role
    rewritten["stage20_subspace_patch_type"] = patch_type
    rewritten["evidence_tier"] = "execution_plan_not_run"
    rewritten["reference_model"] = args.reference_model
    rewritten["replication_label"] = args.replication_label
    rewritten["stage32_split"] = split
    rewritten["stage32_basis_group_id"] = args.basis_group_id
    rewritten["stage32_basis_rank"] = str(args.basis_rank)
    rewritten["stage32_basis_fit_source"] = (
        "selection_target_answer_simplex_projected_hidden_deltas"
    )
    rewritten["stage32_shared_scope"] = "all_stage24_positive_cell_layers"
    rewritten["stage32_reference_candidate_cell_id"] = row.get("candidate_cell_id", "")
    rewritten["stage32_reference_layer"] = row.get("layer", "")
    rewritten["stage32_reference_stage24_target_budget"] = ref.get(
        "target_simplex_budget_effect", ""
    )
    rewritten["stage32_reference_stage24_target_argmax"] = ref.get(
        "target_simplex_argmax_success_rate", ""
    )
    rewritten["stage32_reference_stage24_control_gap"] = ref.get(
        "target_minus_max_control_budget", ""
    )
    return rewritten


def _build_rows(
    stage24_plan: list[dict[str, str]],
    positives: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    lookup = _stage24_lookup(stage24_plan)
    split_lookup = _split_items(
        [
            row
            for row in stage24_plan
            if (row.get("candidate_cell_id", ""), row.get("layer", "")) in positives
            and _patch_type(row) == "target_answer_simplex_subspace"
        ]
    )
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in stage24_plan:
        key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
        if key in positives and _patch_type(row) == "target_answer_simplex_subspace":
            grouped[key].add(row["item_id"])

    for key in sorted(grouped, key=lambda value: (value[0], int(value[1]))):
        ref = positives[key]
        for item_id in sorted(grouped[key]):
            split = split_lookup[item_id]
            if split == "selection":
                source_row = lookup.get((*key, item_id, "target_answer_simplex_subspace"))
                if source_row:
                    rows.append(_rewrite_row(source_row, ref, split, args))
                continue
            for old_patch in PATCH_REWRITE:
                source_row = lookup.get((*key, item_id, old_patch))
                if source_row:
                    rows.append(_rewrite_row(source_row, ref, split, args))
    return rows


def _decision(
    rows: list[dict[str, Any]],
    positives: dict[tuple[str, str], dict[str, str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    split_counts: dict[str, int] = defaultdict(int)
    patch_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        split_counts[str(row["stage32_split"])] += 1
        patch_counts[str(row["stage20_subspace_patch_type"])] += 1
    return {
        "decision": (
            "stage32_shared_answer_interface_basis_plan_ready"
            if rows
            else "stage32_shared_answer_interface_basis_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_stage24_positive_source_rows": len(positives),
        "selection_rows": split_counts.get("selection", 0),
        "evaluation_rows": split_counts.get("evaluation", 0),
        "patch_counts": dict(sorted(patch_counts.items())),
        "basis_rank": args.basis_rank,
        "basis_group_id": args.basis_group_id,
        "selected_source_rows": [
            {"candidate_cell_id": cell, "reference_layer": layer}
            for cell, layer in sorted(positives, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "replication_label": args.replication_label,
        "source_stage24_plan": args.stage24_plan,
        "source_stage24_matrix": args.stage24_matrix,
        "allowed_now": (
            "Stage-32 is a within-7B compression test: fit one shared low-rank "
            "answer-interface basis on selection items from all Stage-24 positive "
            "cell-layer rows, then test held-out items with orthogonal, random, "
            "and wrong-channel controls."
        ),
        "forbidden_now": (
            "Do not claim shared 7B answer-interface mediation before real "
            "evaluation rows pass coverage, target budget, argmax, leak, and "
            "control-specificity gates. A plan or mock run is wiring only."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-32 Shared Answer-Interface Basis Plan",
            "",
            f"- Decision: `{decision['decision']}`",
            f"- Readiness: `{decision['readiness']}`",
            f"- Execution rows: `{decision['n_execution_rows']}`",
            f"- Selection rows: `{decision['selection_rows']}`",
            f"- Evaluation rows: `{decision['evaluation_rows']}`",
            f"- Stage-24 source rows: `{decision['n_stage24_positive_source_rows']}`",
            f"- Basis rank: `{args.basis_rank}`",
            f"- Basis group: `{args.basis_group_id}`",
            f"- Reference model: `{args.reference_model}`",
            "",
            "## Purpose",
            "",
            "Stage-24 proves that three named Qwen2.5-7B rows pass a typed "
            "answer-simplex subspace gate. Stage-32 asks the next mechanism question: "
            "are those rows manifestations of one shared low-dimensional "
            "answer-interface basis, or are they row-local effects?",
            "",
            "The fit split uses only target-arm selection items. The evaluation split "
            "tests held-out target rows against orthogonal residual, random shared "
            "basis, and wrong-channel source controls.",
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
    parser = argparse.ArgumentParser(
        description="Build Stage-32 shared answer-interface basis rows."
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
    parser.add_argument("--reference-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_7b_shared_answer_basis")
    parser.add_argument(
        "--basis-group-id",
        default="qwen25_7b_all_stage24_positive_answer_interface_basis",
    )
    parser.add_argument("--basis-rank", type=int, default=3)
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
    _write_csv(output_dir / "stage32_shared_answer_interface_basis_plan.csv", rows)
    _write_json(output_dir / "stage32_shared_answer_interface_basis_plan.json", decision)
    _write_text(
        output_dir / "stage32_shared_answer_interface_basis_plan.md",
        _markdown(decision, args),
    )
    print(f"wrote Stage-32 shared answer-interface basis plan to {output_dir}")


if __name__ == "__main__":
    main()
