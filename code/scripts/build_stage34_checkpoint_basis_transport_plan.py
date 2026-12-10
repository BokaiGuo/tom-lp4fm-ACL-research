#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


STAGE24_DEFAULT = (
    "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
    "stage24_answer_simplex_subspace_plan.csv"
)
OUTPUT_DEFAULT = (
    "results/oral_readiness_pack_20260707/stage34_checkpoint_basis_transport"
)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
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


def _rewrite(
    row: dict[str, str],
    patch_type: str,
    arm: str,
    control_role: str,
    basis_role: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    rewritten: dict[str, Any] = dict(row)
    rewritten.update(
        {
            "protocol_stage": "stage34_checkpoint_basis_transport",
            "execution_id": (
                f"{row['candidate_cell_id']}__{row['item_id']}__stage34_{patch_type}"
                f"__layer{row['layer']}__{args.transport_label}"
            ),
            "arm": arm,
            "control_role": control_role,
            "stage20_subspace_patch_type": patch_type,
            "evidence_tier": "execution_plan_not_run",
            "stage34_basis_source_model": args.basis_source_model,
            "stage34_basis_source_label": args.basis_source_label,
            "stage34_target_model": args.target_model,
            "stage34_target_label": args.target_label,
            "stage34_transport_direction": args.transport_label,
            "stage34_basis_role": basis_role,
        }
    )
    return rewritten


def _build_rows(source_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in source_rows:
        patch_type = row.get("stage20_subspace_patch_type", "")
        if patch_type == "target_answer_simplex_subspace":
            rows.append(
                _rewrite(
                    row,
                    "external_answer_simplex_subspace",
                    "external_answer_simplex_subspace_patch",
                    "transported_basis_candidate",
                    "external_target",
                    args,
                )
            )
            rows.append(
                _rewrite(
                    row,
                    "target_answer_simplex_subspace",
                    "target_answer_simplex_subspace_patch",
                    "native_target_basis_comparator",
                    "native_target",
                    args,
                )
            )
        elif patch_type == "orthogonal_answer_simplex_residual":
            rows.append(
                _rewrite(
                    row,
                    "external_orthogonal_answer_simplex_residual",
                    "external_orthogonal_answer_simplex_residual_patch",
                    "transported_basis_orthogonal_control",
                    "external_orthogonal",
                    args,
                )
            )
        elif patch_type == "random_answer_simplex_subspace":
            rows.append(
                _rewrite(
                    row,
                    "random_answer_simplex_subspace",
                    "random_answer_simplex_subspace_control",
                    "random_answer_simplex_control",
                    "random",
                    args,
                )
            )
        elif patch_type == "wrong_channel_answer_simplex_subspace":
            rows.append(
                _rewrite(
                    row,
                    "external_wrong_channel_answer_simplex_subspace",
                    "external_wrong_channel_answer_simplex_subspace_control",
                    "transported_wrong_channel_control",
                    "external_wrong_channel",
                    args,
                )
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-34 checkpoint basis transport plan.")
    parser.add_argument("--stage24-plan", default=STAGE24_DEFAULT)
    parser.add_argument("--basis-source-model", required=True)
    parser.add_argument("--basis-source-label", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-label", required=True)
    parser.add_argument("--transport-label", required=True)
    parser.add_argument("--output-dir", default=OUTPUT_DEFAULT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _build_rows(_read_csv(args.stage24_plan), args)
    output_dir = Path(args.output_dir)
    plan_path = output_dir / "stage34_checkpoint_basis_transport_plan.csv"
    _write_csv(plan_path, rows)
    counts: dict[str, int] = {}
    for row in rows:
        role = str(row["stage34_basis_role"])
        counts[role] = counts.get(role, 0) + 1
    decision = {
        "decision": "stage34_checkpoint_basis_transport_plan_ready" if rows else "stage34_plan_empty",
        "basis_source_model": args.basis_source_model,
        "target_model": args.target_model,
        "transport_label": args.transport_label,
        "n_rows": len(rows),
        "basis_role_counts": counts,
        "plan_path": str(plan_path),
        "allowed_now": "Run bidirectional transported-basis interventions with matched native and control arms.",
        "forbidden_now": "Do not claim instruction-tuning interface localization from the plan alone.",
    }
    (output_dir / "stage34_checkpoint_basis_transport_plan.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(rows)} Stage-34 plan rows to {plan_path}")


if __name__ == "__main__":
    main()
