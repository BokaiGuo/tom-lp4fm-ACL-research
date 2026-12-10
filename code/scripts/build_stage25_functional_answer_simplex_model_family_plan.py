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


def _stage24_positive(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _patch_type(row: dict[str, str]) -> str:
    return row.get("stage20_subspace_patch_type", "")


def _layers(value: str) -> list[str]:
    out = [part.strip() for part in value.split(",") if part.strip()]
    if not out:
        raise ValueError("At least one functional sweep layer is required.")
    return out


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
            rewritten["protocol_stage"] = "stage25_functional_answer_simplex_model_family"
            rewritten["execution_id"] = (
                f"{source_cell}__{row['item_id']}__stage25_{patch_type}"
                f"__ref{source_layer}__functional{functional_layer}"
                f"__{args.replication_label}"
            )
            rewritten["layer"] = functional_layer
            rewritten["reference_model"] = args.reference_model
            rewritten["replication_model"] = args.replication_model
            rewritten["replication_label"] = args.replication_label
            rewritten["evidence_tier"] = "execution_plan_not_run"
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
            rewritten["stage25_replication_model"] = args.replication_model
            rewritten["stage25_replication_label"] = args.replication_label
            rows.append(rewritten)
    return rows


def _decision(
    rows: list[dict[str, Any]],
    positives: dict[tuple[str, str], dict[str, str]],
    layers: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "decision": (
            "stage25_functional_answer_simplex_model_family_plan_ready"
            if rows
            else "stage25_functional_answer_simplex_model_family_plan_empty"
        ),
        "readiness": "execution_plan_not_run",
        "n_execution_rows": len(rows),
        "n_stage24_positive_source_rows": len(positives),
        "n_functional_layers": len(layers),
        "functional_layers": layers,
        "selected_source_rows": [
            {"candidate_cell_id": cell, "reference_layer": layer}
            for cell, layer in sorted(positives, key=lambda value: (value[0], int(value[1])))
        ],
        "reference_model": args.reference_model,
        "replication_model": args.replication_model,
        "replication_label": args.replication_label,
        "source_stage24_plan": args.stage24_plan,
        "source_stage24_matrix": args.stage24_matrix,
        "allowed_now": (
            "Stage-25 tests functional model-family replication: the second model "
            "may place the typed answer-simplex controller at a different late "
            "readout layer, but the selected functional layer must beat orthogonal, "
            "random-subspace, and wrong-channel controls."
        ),
        "forbidden_now": (
            "Do not claim broad model-family generality or internal belief control "
            "from this plan. A pass would show functional answer-interface transfer "
            "for the specified second model scale only."
        ),
    }


def _markdown(decision: dict[str, Any], args: argparse.Namespace) -> str:
    return "\n".join(
        [
            "# Stage-25 Functional Answer-Simplex Model-Family Plan",
            "",
            f"- Decision: `{decision['decision']}`",
            f"- Readiness: `{decision['readiness']}`",
            f"- Execution rows: `{decision['n_execution_rows']}`",
            f"- Stage-24 source rows: `{decision['n_stage24_positive_source_rows']}`",
            f"- Functional layers: `{', '.join(decision['functional_layers'])}`",
            f"- Reference model: `{args.reference_model}`",
            f"- Replication model: `{args.replication_model}`",
            "",
            "## Purpose",
            "",
            "Stage-22 failed a fixed-layer model-family replication: the Stage-21 "
            "item-stable rows did not transfer when the 7B layer indices were copied "
            "directly to Qwen2.5-1.5B. Stage-25 asks a sharper question: whether the "
            "typed answer-simplex mechanism is functionally conserved at any "
            "pre-registered late readout layer of the second model. The audit uses "
            "split-half functional alignment: one deterministic item split selects "
            "the layer, and the independent evaluation split decides promotion.",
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
        description="Build Stage-25 functional answer-simplex model-family rows."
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
    parser.add_argument("--replication-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_15b_functional_layer_sweep")
    parser.add_argument("--functional-layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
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
    _write_csv(output_dir / "stage25_functional_answer_simplex_model_family_plan.csv", rows)
    _write_json(output_dir / "stage25_functional_answer_simplex_model_family_plan.json", decision)
    _write_text(
        output_dir / "stage25_functional_answer_simplex_model_family_plan.md",
        _markdown(decision, args),
    )
    print(f"wrote Stage-25 functional answer-simplex model-family plan to {output_dir}")


if __name__ == "__main__":
    main()
