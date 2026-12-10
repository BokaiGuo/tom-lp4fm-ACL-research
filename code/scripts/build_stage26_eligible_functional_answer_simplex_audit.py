#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = {
    "target": "target_answer_simplex_subspace",
    "orthogonal": "orthogonal_answer_simplex_residual",
    "random": "random_answer_simplex_subspace",
    "wrong": "wrong_channel_answer_simplex_subspace",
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


def _as_float(value: Any, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    return float(value)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _source(row: dict[str, str]) -> tuple[str, str]:
    return (
        row.get("stage25_reference_candidate_cell_id") or row.get("candidate_cell_id", ""),
        row.get("stage25_reference_layer") or row.get("layer", ""),
    )


def _stage24_source_rows(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _split_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], str]:
    items: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        cell, ref_layer = _source(row)
        items[(cell, ref_layer)].add(row["item_id"])
    lookup: dict[tuple[str, str, str], str] = {}
    for (cell, ref_layer), item_ids in items.items():
        for idx, item_id in enumerate(sorted(item_ids)):
            lookup[(cell, ref_layer, item_id)] = "selection" if idx % 2 == 0 else "evaluation"
    return lookup


def _eligible_items(
    rows: list[dict[str, str]],
    min_pre_target_budget: float,
) -> set[tuple[str, str, str, str]]:
    eligible: set[tuple[str, str, str, str]] = set()
    for row in rows:
        if row.get("stage20_subspace_patch_type") != PATCH_TYPES["target"]:
            continue
        cell, ref_layer = _source(row)
        if (
            _as_float(row.get("pre_target_budget")) >= min_pre_target_budget
            and row.get("pre_typed_argmax") != row.get("target_channel")
        ):
            eligible.add((cell, ref_layer, row["layer"], row["item_id"]))
    return eligible


def _summaries(
    rows: list[dict[str, str]],
    split_lookup: dict[tuple[str, str, str], str],
    eligible_items: set[tuple[str, str, str, str]],
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        patch_type = row.get("stage20_subspace_patch_type", "")
        if patch_type not in PATCH_TYPES.values():
            continue
        cell, ref_layer = _source(row)
        layer = row["layer"]
        item_id = row["item_id"]
        if (cell, ref_layer, layer, item_id) not in eligible_items:
            continue
        split = split_lookup[(cell, ref_layer, item_id)]
        grouped[(cell, ref_layer, layer, split, patch_type)].append(row)
    out: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for key, group in grouped.items():
        out[key] = {
            "n": len(group),
            "budget": _mean([_as_float(row.get("signed_budget_effect")) for row in group]),
            "argmax": _mean([_as_float(row.get("expected_argmax_success")) for row in group]),
            "leak": _mean([_as_float(row.get("post_off_policy_leak")) for row in group]),
            "evidence_tier": group[0].get("evidence_tier", ""),
            "run_dir": group[0].get("run_dir", ""),
        }
    return out


def _split_metrics(
    summaries: dict[tuple[str, str, str, str, str], dict[str, Any]],
    cell: str,
    ref_layer: str,
    functional_layer: str,
    split: str,
    reference_budget: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    target = summaries.get((cell, ref_layer, functional_layer, split, PATCH_TYPES["target"]), {})
    orthogonal = summaries.get(
        (cell, ref_layer, functional_layer, split, PATCH_TYPES["orthogonal"]), {}
    )
    random = summaries.get((cell, ref_layer, functional_layer, split, PATCH_TYPES["random"]), {})
    wrong = summaries.get((cell, ref_layer, functional_layer, split, PATCH_TYPES["wrong"]), {})
    target_n = int(target.get("n", 0) or 0)
    orthogonal_n = int(orthogonal.get("n", 0) or 0)
    random_n = int(random.get("n", 0) or 0)
    wrong_n = int(wrong.get("n", 0) or 0)
    target_budget = _as_float(target.get("budget"))
    target_argmax = _as_float(target.get("argmax"))
    target_leak = _as_float(target.get("leak"))
    orthogonal_budget = _as_float(orthogonal.get("budget"))
    orthogonal_argmax = _as_float(orthogonal.get("argmax"))
    random_budget = _as_float(random.get("budget"))
    random_argmax = _as_float(random.get("argmax"))
    wrong_budget = _as_float(wrong.get("budget"))
    wrong_argmax = _as_float(wrong.get("argmax"))
    max_control_budget = max(orthogonal_budget, random_budget, wrong_budget)
    max_control_argmax = max(orthogonal_argmax, random_argmax, wrong_argmax)
    coverage = int(
        target_n >= args.min_rows_per_gate
        and orthogonal_n >= args.min_rows_per_gate
        and random_n >= args.min_rows_per_gate
        and wrong_n >= args.min_rows_per_gate
    )
    budget_gate = int(
        coverage
        and target_budget >= args.min_budget_effect
        and _safe_ratio(target_budget, reference_budget) >= args.min_reference_budget_ratio
    )
    argmax_gate = int(coverage and target_argmax >= args.min_argmax_success_rate)
    specificity_gate = int(
        coverage
        and target_budget >= max_control_budget + args.min_control_budget_gap
        and target_argmax >= max_control_argmax + args.min_control_argmax_gap
    )
    leak_gate = int(coverage and target_leak <= args.max_off_policy_leak)
    gate = int(all([coverage, budget_gate, argmax_gate, specificity_gate, leak_gate]))
    return {
        f"{split}_eligible_n": target_n,
        f"{split}_target_budget": target_budget,
        f"{split}_target_argmax": target_argmax,
        f"{split}_target_leak": target_leak,
        f"{split}_target_to_reference_budget_ratio": _safe_ratio(
            target_budget, reference_budget
        ),
        f"{split}_max_control_budget": max_control_budget,
        f"{split}_max_control_argmax": max_control_argmax,
        f"{split}_target_minus_max_control_budget": target_budget - max_control_budget,
        f"{split}_target_minus_max_control_argmax": target_argmax - max_control_argmax,
        f"{split}_coverage_gate_passed": coverage,
        f"{split}_budget_gate_passed": budget_gate,
        f"{split}_argmax_gate_passed": argmax_gate,
        f"{split}_specificity_gate_passed": specificity_gate,
        f"{split}_leak_gate_passed": leak_gate,
        f"{split}_eligible_functional_gate_passed": gate,
        f"{split}_evidence_tier": target.get("evidence_tier", ""),
        f"{split}_run_dir": target.get("run_dir", ""),
    }


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    effect_rows = _read_csv(Path(args.stage25_run_dir) / "stage20_readout_subspace_effects.csv")
    stage24 = _stage24_source_rows(args.stage24_matrix)
    splits = _split_lookup(effect_rows)
    eligible = _eligible_items(effect_rows, args.min_pre_target_budget)
    summaries = _summaries(effect_rows, splits, eligible)
    layers = [part.strip() for part in args.functional_layers.split(",") if part.strip()]
    rows: list[dict[str, Any]] = []
    for cell, ref_layer in sorted(stage24, key=lambda value: (value[0], int(value[1]))):
        ref = stage24[(cell, ref_layer)]
        reference_budget = _as_float(ref.get("target_simplex_budget_effect"))
        for layer in layers:
            selection = _split_metrics(summaries, cell, ref_layer, layer, "selection", reference_budget, args)
            evaluation = _split_metrics(summaries, cell, ref_layer, layer, "evaluation", reference_budget, args)
            rows.append(
                {
                    "candidate_cell_id": cell,
                    "reference_layer": ref_layer,
                    "functional_layer": layer,
                    "min_pre_target_budget": args.min_pre_target_budget,
                    "reference_stage24_target_budget": reference_budget,
                    **selection,
                    **evaluation,
                    "target_budget": evaluation["evaluation_target_budget"],
                    "target_argmax": evaluation["evaluation_target_argmax"],
                    "target_leak": evaluation["evaluation_target_leak"],
                    "target_minus_max_control_budget": evaluation[
                        "evaluation_target_minus_max_control_budget"
                    ],
                    "eligible_functional_gate_passed": evaluation[
                        "evaluation_eligible_functional_gate_passed"
                    ],
                    "evidence_tier": evaluation["evaluation_evidence_tier"]
                    or selection["selection_evidence_tier"],
                }
            )
    return rows


def _best_by_source(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["candidate_cell_id"], row["reference_layer"])].append(row)
    best: list[dict[str, Any]] = []
    for _key, group in grouped.items():
        best.append(
            max(
                group,
                key=lambda row: (
                    row["selection_eligible_functional_gate_passed"],
                    row["selection_target_minus_max_control_budget"],
                    row["selection_target_budget"],
                    row["selection_target_argmax"],
                ),
            )
        )
    return sorted(best, key=lambda row: (row["candidate_cell_id"], int(row["reference_layer"])))


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    selected = _best_by_source(rows)
    complete = [
        row
        for row in selected
        if row["selection_coverage_gate_passed"] and row["evaluation_coverage_gate_passed"]
    ]
    passed = [row for row in selected if row["eligible_functional_gate_passed"]]
    if selected and len(passed) == len(selected):
        decision = "stage26_eligible_functional_answer_simplex_replicated_all_named_rows"
        readiness = "validated_no_gpu_eligible_functional_transfer"
        paper_action = "promote_conditioned_functional_transfer_named_rows"
    elif passed:
        decision = "stage26_eligible_functional_answer_simplex_replicated_partial"
        readiness = "validated_no_gpu_partial_eligible_functional_transfer"
        paper_action = "promote_only_conditioned_functional_transfer_rows"
    elif selected and len(complete) == len(selected):
        decision = "stage26_eligible_functional_answer_simplex_not_replicated"
        readiness = "validated_no_gpu_negative_eligible_functional_transfer"
        paper_action = "treat_stage25_negative_as_not_caused_by_ineligible_items"
    else:
        decision = "stage26_eligible_functional_answer_simplex_incomplete"
        readiness = "partial_or_low_eligible_coverage"
        paper_action = "do_not_change_stage25_claims"
    best = max(
        selected,
        key=lambda row: (
            row["eligible_functional_gate_passed"],
            row["target_minus_max_control_budget"],
            row["target_budget"],
            row["target_argmax"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "n_source_rows": len(selected),
        "n_complete_source_rows": len(complete),
        "n_eligible_functional_gate_passed_rows": len(passed),
        "n_layer_rows": len(rows),
        "min_pre_target_budget": args.min_pre_target_budget,
        "best_eligible_functional_row": best,
        "best_rows_by_source": selected,
        "stage25_run_dir": args.stage25_run_dir,
        "allowed_now": (
            "Stage-26 tests whether Stage-25 failed merely because many rows were "
            "not behaviorally eligible on the replication model. It can support only "
            "named eligibility-conditioned functional transfer rows whose evaluation "
            "split passes after layer selection on the selection split."
        ),
        "forbidden_now": (
            "Do not claim broad model-family transfer or internal belief control from "
            "eligibility-conditioned no-GPU reanalysis."
        ),
    }


def _markdown(decision: dict[str, Any]) -> str:
    lines = [
        "# Stage-26 Eligible Functional Answer-Simplex Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Source rows: `{decision['n_source_rows']}`",
        f"- Complete source rows: `{decision['n_complete_source_rows']}`",
        f"- Gate-passed source rows: `{decision['n_eligible_functional_gate_passed_rows']}`",
        f"- Minimum pre-target budget: `{decision['min_pre_target_budget']}`",
        "",
        "## Selected Rows",
        "",
        "| cell | ref layer | selected layer | selection n | eval n | eval budget | eval argmax | eval leak | eval gap | gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decision["best_rows_by_source"]:
        lines.append(
            "| {candidate_cell_id} | {reference_layer} | {functional_layer} | "
            "{selection_eligible_n} | {evaluation_eligible_n} | "
            "{target_budget:.4f} | {target_argmax:.3f} | {target_leak:.3f} | "
            "{target_minus_max_control_budget:.4f} | {eligible_functional_gate_passed} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit checks whether the Stage-25 negative result is merely caused "
            "by rows where the replication model has no remaining target flip budget. "
            "It keeps only item/layer cases whose target arm has enough pre-target "
            "budget and whose pre-argmax is not already the target channel, then uses "
            "the same split-half layer-selection discipline.",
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
    parser = argparse.ArgumentParser(description="Audit eligible-only Stage-25 effects.")
    parser.add_argument(
        "--stage25-run-dir",
        default="runs/stage25_functional_answer_simplex_qwen25_15b_20260710",
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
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
    rows = _matrix_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage26_eligible_functional_answer_simplex_matrix.csv", rows)
    _write_json(output_dir / "stage26_eligible_functional_answer_simplex_decision.json", decision)
    _write_text(
        output_dir / "stage26_eligible_functional_answer_simplex_audit.md",
        _markdown(decision),
    )
    print(f"wrote Stage-26 eligible functional answer-simplex audit to {output_dir}")


if __name__ == "__main__":
    main()
