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


def _as_float(value: Any, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    return float(value)


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _effect_rows(run_dirs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in run_dirs:
        for row in _read_csv(Path(run_dir) / "stage20_readout_subspace_effects.csv"):
            enriched = dict(row)
            enriched["run_dir"] = run_dir
            rows.append(enriched)
    return rows


def _stage24_source_rows(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row["candidate_cell_id"], row["layer"]): row
        for row in _read_csv(path)
        if row.get("answer_simplex_subspace_gate_passed") == "1"
    }


def _source_key(row: dict[str, str]) -> tuple[str, str, str]:
    cell = row.get("stage25_reference_candidate_cell_id") or row.get("candidate_cell_id", "")
    ref_layer = row.get("stage25_reference_layer") or row.get("layer", "")
    functional_layer = row.get("layer", "")
    return cell, ref_layer, functional_layer


def _source_pair(row: dict[str, str]) -> tuple[str, str]:
    cell = row.get("stage25_reference_candidate_cell_id") or row.get("candidate_cell_id", "")
    ref_layer = row.get("stage25_reference_layer") or row.get("layer", "")
    return cell, ref_layer


def _split_lookup(effect_rows: list[dict[str, str]]) -> dict[tuple[str, str, str], str]:
    items_by_source: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in effect_rows:
        cell, ref_layer = _source_pair(row)
        if cell and ref_layer and row.get("item_id"):
            items_by_source[(cell, ref_layer)].add(row["item_id"])
    lookup: dict[tuple[str, str, str], str] = {}
    for (cell, ref_layer), items in items_by_source.items():
        for idx, item_id in enumerate(sorted(items)):
            lookup[(cell, ref_layer, item_id)] = "selection" if idx % 2 == 0 else "evaluation"
    return lookup


def _summaries(
    effect_rows: list[dict[str, str]],
    split_lookup: dict[tuple[str, str, str], str],
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in effect_rows:
        patch_type = row.get("stage20_subspace_patch_type", "")
        if patch_type not in PATCH_TYPES.values():
            continue
        cell, ref_layer, functional_layer = _source_key(row)
        split = split_lookup.get((cell, ref_layer, row.get("item_id", "")), "evaluation")
        grouped[(cell, ref_layer, functional_layer, patch_type, split)].append(row)

    out: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for key, rows in grouped.items():
        out[key] = {
            "n": len(rows),
            "mean_signed_budget_effect": _mean(
                [_as_float(row.get("signed_budget_effect")) for row in rows]
            ),
            "expected_argmax_success_rate": _mean(
                [_as_float(row.get("expected_argmax_success")) for row in rows]
            ),
            "off_policy_leak_rate": _mean(
                [_as_float(row.get("post_off_policy_leak")) for row in rows]
            ),
            "evidence_tier": rows[0].get("evidence_tier", ""),
            "run_dir": rows[0].get("run_dir", ""),
        }
    return out


def _split_gate(
    summaries: dict[tuple[str, str, str, str, str], dict[str, Any]],
    cell: str,
    ref_layer: str,
    functional_layer: str,
    split: str,
    reference_budget: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    target = summaries.get((cell, ref_layer, functional_layer, PATCH_TYPES["target"], split), {})
    orthogonal = summaries.get(
        (cell, ref_layer, functional_layer, PATCH_TYPES["orthogonal"], split), {}
    )
    random = summaries.get((cell, ref_layer, functional_layer, PATCH_TYPES["random"], split), {})
    wrong = summaries.get((cell, ref_layer, functional_layer, PATCH_TYPES["wrong"], split), {})
    target_n = int(target.get("n", 0) or 0)
    orthogonal_n = int(orthogonal.get("n", 0) or 0)
    random_n = int(random.get("n", 0) or 0)
    wrong_n = int(wrong.get("n", 0) or 0)
    target_effect = _as_float(target.get("mean_signed_budget_effect"))
    target_argmax = _as_float(target.get("expected_argmax_success_rate"))
    target_leak = _as_float(target.get("off_policy_leak_rate"))
    orthogonal_effect = _as_float(orthogonal.get("mean_signed_budget_effect"))
    orthogonal_argmax = _as_float(orthogonal.get("expected_argmax_success_rate"))
    random_effect = _as_float(random.get("mean_signed_budget_effect"))
    random_argmax = _as_float(random.get("expected_argmax_success_rate"))
    wrong_effect = _as_float(wrong.get("mean_signed_budget_effect"))
    wrong_argmax = _as_float(wrong.get("expected_argmax_success_rate"))
    max_control_effect = max(orthogonal_effect, random_effect, wrong_effect)
    max_control_argmax = max(orthogonal_argmax, random_argmax, wrong_argmax)
    coverage = int(
        target_n >= args.min_rows_per_gate
        and orthogonal_n >= args.min_rows_per_gate
        and random_n >= args.min_rows_per_gate
        and wrong_n >= args.min_rows_per_gate
    )
    budget = int(
        coverage
        and target_effect >= args.min_budget_effect
        and _safe_ratio(target_effect, reference_budget) >= args.min_reference_budget_ratio
    )
    argmax = int(coverage and target_argmax >= args.min_argmax_success_rate)
    specificity = int(
        coverage
        and target_effect >= max_control_effect + args.min_control_budget_gap
        and target_argmax >= max_control_argmax + args.min_control_argmax_gap
    )
    leak = int(coverage and target_leak <= args.max_off_policy_leak)
    gate = int(all([coverage, budget, argmax, specificity, leak]))
    return {
        f"{split}_coverage_gate_passed": coverage,
        f"{split}_target_simplex_n": target_n,
        f"{split}_target_simplex_budget_effect": target_effect,
        f"{split}_target_simplex_argmax_success_rate": target_argmax,
        f"{split}_target_simplex_leak_rate": target_leak,
        f"{split}_target_to_reference_budget_ratio": _safe_ratio(
            target_effect, reference_budget
        ),
        f"{split}_orthogonal_n": orthogonal_n,
        f"{split}_orthogonal_budget_effect": orthogonal_effect,
        f"{split}_orthogonal_argmax_success_rate": orthogonal_argmax,
        f"{split}_random_n": random_n,
        f"{split}_random_budget_effect": random_effect,
        f"{split}_random_argmax_success_rate": random_argmax,
        f"{split}_wrong_channel_n": wrong_n,
        f"{split}_wrong_channel_budget_effect": wrong_effect,
        f"{split}_wrong_channel_argmax_success_rate": wrong_argmax,
        f"{split}_max_control_budget_effect": max_control_effect,
        f"{split}_max_control_argmax_success_rate": max_control_argmax,
        f"{split}_target_minus_max_control_budget": target_effect - max_control_effect,
        f"{split}_target_minus_max_control_argmax": target_argmax - max_control_argmax,
        f"{split}_budget_gate_passed": budget,
        f"{split}_argmax_gate_passed": argmax,
        f"{split}_specificity_gate_passed": specificity,
        f"{split}_leak_gate_passed": leak,
        f"{split}_functional_answer_simplex_gate_passed": gate,
        f"{split}_evidence_tier": target.get("evidence_tier", ""),
        f"{split}_run_dir": target.get("run_dir", ""),
    }


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    source_rows = _stage24_source_rows(args.stage24_matrix)
    effect_rows = _effect_rows(args.run_dirs)
    splits = _split_lookup(effect_rows)
    summaries = _summaries(effect_rows, splits)
    layers = [part.strip() for part in args.functional_layers.split(",") if part.strip()]
    rows: list[dict[str, Any]] = []
    for cell, ref_layer in sorted(source_rows, key=lambda value: (value[0], int(value[1]))):
        ref = source_rows[(cell, ref_layer)]
        reference_budget = _as_float(ref.get("target_simplex_budget_effect"))
        reference_argmax = _as_float(ref.get("target_simplex_argmax_success_rate"))
        for functional_layer in layers:
            selection = _split_gate(
                summaries, cell, ref_layer, functional_layer, "selection", reference_budget, args
            )
            evaluation = _split_gate(
                summaries, cell, ref_layer, functional_layer, "evaluation", reference_budget, args
            )
            row = {
                "candidate_cell_id": cell,
                "reference_layer": ref_layer,
                "functional_layer": functional_layer,
                "replication_model": args.replication_model,
                "replication_label": args.replication_label,
                "reference_stage24_target_budget": reference_budget,
                "reference_stage24_target_argmax": reference_argmax,
                **selection,
                **evaluation,
                "coverage_gate_passed": evaluation["evaluation_coverage_gate_passed"],
                "target_simplex_n": evaluation["evaluation_target_simplex_n"],
                "target_simplex_budget_effect": evaluation[
                    "evaluation_target_simplex_budget_effect"
                ],
                "target_simplex_argmax_success_rate": evaluation[
                    "evaluation_target_simplex_argmax_success_rate"
                ],
                "target_simplex_leak_rate": evaluation["evaluation_target_simplex_leak_rate"],
                "target_to_reference_budget_ratio": evaluation[
                    "evaluation_target_to_reference_budget_ratio"
                ],
                "max_control_budget_effect": evaluation[
                    "evaluation_max_control_budget_effect"
                ],
                "max_control_argmax_success_rate": evaluation[
                    "evaluation_max_control_argmax_success_rate"
                ],
                "target_minus_max_control_budget": evaluation[
                    "evaluation_target_minus_max_control_budget"
                ],
                "target_minus_max_control_argmax": evaluation[
                    "evaluation_target_minus_max_control_argmax"
                ],
                "functional_answer_simplex_gate_passed": evaluation[
                    "evaluation_functional_answer_simplex_gate_passed"
                ],
                "evidence_tier": evaluation["evaluation_evidence_tier"]
                or selection["selection_evidence_tier"],
                "run_dir": evaluation["evaluation_run_dir"] or selection["selection_run_dir"],
            }
            rows.append(row)
    return rows


def _best_by_source(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["candidate_cell_id"], row["reference_layer"])].append(row)
    best_rows: list[dict[str, Any]] = []
    for key, group in grouped.items():
        selected = max(
            group,
            key=lambda row: (
                row["selection_functional_answer_simplex_gate_passed"],
                row["selection_target_minus_max_control_budget"],
                row["selection_target_simplex_budget_effect"],
                row["selection_target_simplex_argmax_success_rate"],
            ),
        )
        selected["selected_by_split"] = "selection"
        best_rows.append(selected)
    return sorted(best_rows, key=lambda row: (row["candidate_cell_id"], int(row["reference_layer"])))


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    best_rows = _best_by_source(rows)
    complete = [
        row
        for row in best_rows
        if any(
            layer_row["coverage_gate_passed"]
            for layer_row in rows
            if layer_row["candidate_cell_id"] == row["candidate_cell_id"]
            and layer_row["reference_layer"] == row["reference_layer"]
        )
    ]
    passed = [row for row in best_rows if int(row["functional_answer_simplex_gate_passed"]) == 1]
    all_mock = bool(rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in rows)
    if all_mock:
        decision = "stage25_mock_functional_model_family_passed_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_wiring_only_not_model_family_evidence"
    elif best_rows and len(passed) == len(best_rows):
        decision = "stage25_functional_answer_simplex_model_family_replicated_all_named_rows"
        readiness = "validated_real_functional_model_family_replication"
        paper_action = "promote_functional_answer_simplex_family_candidate_with_stage22_anatomical_boundary"
    elif passed:
        decision = "stage25_functional_answer_simplex_model_family_replicated_partial"
        readiness = "validated_real_partial_functional_model_family_replication"
        paper_action = "promote_only_functionally_replicated_named_rows"
    elif best_rows and len(complete) == len(best_rows):
        decision = "stage25_functional_answer_simplex_model_family_not_replicated"
        readiness = "validated_real_negative_functional_model_family_replication"
        paper_action = "keep_stage24_as_single_model_named_answer_simplex_rows"
    else:
        decision = "stage25_functional_answer_simplex_model_family_incomplete"
        readiness = "partial_or_running_functional_model_family_replication"
        paper_action = "finish_stage25_before_changing_model_family_claims"
    best = max(
        best_rows,
        key=lambda row: (
            row["functional_answer_simplex_gate_passed"],
            row["target_minus_max_control_budget"],
            row["target_simplex_budget_effect"],
            row["target_simplex_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_source_rows": len(best_rows),
        "n_complete_source_rows": len(complete),
        "n_functional_model_family_gate_passed_rows": len(passed),
        "n_layer_rows": len(rows),
        "complete_fraction": len(complete) / len(best_rows) if best_rows else 0.0,
        "replication_pass_fraction": len(passed) / len(best_rows) if best_rows else 0.0,
        "best_functional_answer_simplex_row": best,
        "best_rows_by_source": best_rows,
        "run_dirs": args.run_dirs,
        "stage24_matrix": args.stage24_matrix,
        "replication_model": args.replication_model,
        "replication_label": args.replication_label,
        "functional_layers": [part.strip() for part in args.functional_layers.split(",") if part.strip()],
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
            "Stage-25 can support only named functional answer-simplex transfer rows "
            "on the specified second model scale: the functional layer is selected "
            "on a deterministic selection item split, then the independent evaluation "
            "split must beat orthogonal, random-subspace, and wrong-channel controls."
        ),
        "forbidden_now": (
            "Do not claim broad model-family generality, broad internal belief control, "
            "non-final policy/query mediation, or complete writer localization from "
            "Stage-25."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-25 Functional Answer-Simplex Model-Family Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Replication model: `{decision['replication_model']}`",
        f"- Source rows: `{decision['n_source_rows']}`",
        f"- Complete source rows: `{decision['n_complete_source_rows']}`",
        f"- Gate-passed source rows: `{decision['n_functional_model_family_gate_passed_rows']}`",
        f"- Functional layers: `{', '.join(decision['functional_layers'])}`",
        "",
        "## Split-Half Selected Functional Layer Per Source Row",
        "",
        "| cell | ref layer | selected layer | ref budget | selection gap | eval budget | eval/ref | eval argmax | eval leak | eval max control | eval gap | eval gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decision["best_rows_by_source"]:
        lines.append(
            "| {candidate_cell_id} | {reference_layer} | {functional_layer} | "
            "{reference_stage24_target_budget:.4f} | {selection_target_minus_max_control_budget:.4f} | "
            "{target_simplex_budget_effect:.4f} | {target_to_reference_budget_ratio:.3f} | "
            "{target_simplex_argmax_success_rate:.3f} | {target_simplex_leak_rate:.3f} | "
            "{max_control_budget_effect:.4f} | {target_minus_max_control_budget:.4f} | "
            "{functional_answer_simplex_gate_passed} |".format(
                **row
            )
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
            "{target_simplex_budget_effect:.4f} | {target_simplex_argmax_success_rate:.3f} | "
            "{evaluation_wrong_channel_budget_effect:.4f} | "
            "{target_minus_max_control_budget:.4f} | {functional_answer_simplex_gate_passed} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit separates anatomical layer transfer from functional transfer. "
            "Stage-22 failed fixed-layer replication on Qwen2.5-1.5B; Stage-25 tests "
            "whether the same typed answer-simplex mechanism appears at a different "
            "pre-registered late readout layer. To prevent post-hoc layer picking, "
            "the best functional layer is selected on a deterministic split of items "
            "and promoted only if the independent evaluation split passes the gate.",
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
        description="Audit Stage-25 functional answer-simplex model-family runs."
    )
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage25_functional_answer_simplex_qwen25_15b_20260710"],
    )
    parser.add_argument(
        "--stage24-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_matrix.csv"
        ),
    )
    parser.add_argument("--replication-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--replication-label", default="qwen25_15b_functional_layer_sweep")
    parser.add_argument("--functional-layers", default="-16,-12,-10,-8,-6,-4,-2,-1")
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
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage25_functional_answer_simplex_model_family_matrix.csv", rows)
    _write_json(output_dir / "stage25_functional_answer_simplex_model_family_decision.json", decision)
    _write_text(
        output_dir / "stage25_functional_answer_simplex_model_family_audit.md",
        _markdown(decision, rows),
    )
    print(f"wrote Stage-25 functional answer-simplex model-family audit to {output_dir}")


if __name__ == "__main__":
    main()
