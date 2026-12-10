#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Iterable


PATCH_TYPES = [
    "target_readout_subspace",
    "orthogonal_residual",
    "random_readout_direction",
    "wrong_channel_readout_subspace",
]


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


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0.0)


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    frac = position - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def _effects_by_cell_layer(
    effect_paths: list[str],
) -> dict[tuple[str, str], dict[str, dict[str, dict[str, str]]]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, dict[str, str]]]] = {}
    for path in effect_paths:
        for row in _read_csv(path):
            patch_type = row.get("stage20_subspace_patch_type", "")
            if patch_type not in PATCH_TYPES:
                continue
            key = (row.get("candidate_cell_id", ""), row.get("layer", ""))
            item_id = row.get("item_id", "")
            grouped.setdefault(key, {}).setdefault(patch_type, {})[item_id] = row
    return grouped


def _stage20_matrix(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row.get("candidate_cell_id", ""), row.get("layer", "")): row
        for row in _read_csv(path)
    }


def _metrics_for_indices(
    arms: dict[str, dict[str, dict[str, str]]],
    items: list[str],
    indices: list[int],
) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    argmax: dict[str, list[float]] = {}
    target_leak: list[float] = []
    for patch_type in PATCH_TYPES:
        values[patch_type] = [
            _as_float(arms[patch_type][items[index]], "signed_budget_effect")
            for index in indices
        ]
        argmax[patch_type] = [
            _as_float(arms[patch_type][items[index]], "expected_argmax_success")
            for index in indices
        ]
    target_leak = [
        _as_float(arms["target_readout_subspace"][items[index]], "post_off_policy_leak")
        for index in indices
    ]
    target_budget = _mean(values["target_readout_subspace"])
    orthogonal_budget = _mean(values["orthogonal_residual"])
    random_budget = _mean(values["random_readout_direction"])
    wrong_budget = _mean(values["wrong_channel_readout_subspace"])
    target_argmax = _mean(argmax["target_readout_subspace"])
    orthogonal_argmax = _mean(argmax["orthogonal_residual"])
    random_argmax = _mean(argmax["random_readout_direction"])
    wrong_argmax = _mean(argmax["wrong_channel_readout_subspace"])
    max_control_budget = max(orthogonal_budget, random_budget, wrong_budget)
    max_control_argmax = max(orthogonal_argmax, random_argmax, wrong_argmax)
    return {
        "target_budget": target_budget,
        "orthogonal_budget": orthogonal_budget,
        "random_budget": random_budget,
        "wrong_channel_budget": wrong_budget,
        "max_control_budget": max_control_budget,
        "budget_gap": target_budget - max_control_budget,
        "target_argmax": target_argmax,
        "orthogonal_argmax": orthogonal_argmax,
        "random_argmax": random_argmax,
        "wrong_channel_argmax": wrong_argmax,
        "max_control_argmax": max_control_argmax,
        "argmax_gap": target_argmax - max_control_argmax,
        "target_leak": _mean(target_leak),
    }


def _stage20_gate(metrics: dict[str, float], stage19_effect: float, args: argparse.Namespace) -> int:
    reproduction = (
        metrics["target_budget"] >= args.min_subspace_budget_effect
        and _safe_ratio(metrics["target_budget"], stage19_effect) >= args.min_stage19_budget_ratio
    )
    argmax = metrics["target_argmax"] >= args.min_argmax_success_rate
    specificity = (
        metrics["budget_gap"] >= args.min_control_budget_gap
        and metrics["argmax_gap"] >= args.min_control_argmax_gap
    )
    orthogonal_collapse = (
        _safe_ratio(metrics["orthogonal_budget"], stage19_effect)
        <= args.max_orthogonal_stage19_ratio
        or metrics["target_budget"] >= metrics["orthogonal_budget"] + args.min_control_budget_gap
    )
    leak = metrics["target_leak"] <= args.max_off_policy_leak
    return int(all([reproduction, argmax, specificity, orthogonal_collapse, leak]))


def _max_single_item_abs_share(
    arms: dict[str, dict[str, dict[str, str]]],
    items: list[str],
) -> float:
    target_effects = [
        abs(_as_float(arms["target_readout_subspace"][item], "signed_budget_effect"))
        for item in items
    ]
    total = sum(target_effects)
    return max(target_effects) / total if total else 0.0


def _audit_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    matrix = _stage20_matrix(args.stage20_matrix)
    effects = _effects_by_cell_layer(args.effect_paths)
    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    for key in sorted(matrix, key=lambda value: (value[0], int(value[1]))):
        stage20_row = matrix[key]
        arms = effects.get(key, {})
        arm_item_sets = [
            set(arms.get(patch_type, {}))
            for patch_type in PATCH_TYPES
        ]
        items = sorted(set.intersection(*arm_item_sets)) if all(arm_item_sets) else []
        n_items = len(items)
        stage19_effect = _as_float(stage20_row, "stage19_budget_effect")
        original_gate = _as_int(stage20_row, "readout_subspace_gate_passed")
        coverage = int(n_items >= args.min_items_per_arm)

        if coverage:
            all_indices = list(range(n_items))
            original = _metrics_for_indices(arms, items, all_indices)
            bootstrap_metrics = [
                _metrics_for_indices(
                    arms,
                    items,
                    [rng.randrange(n_items) for _ in range(n_items)],
                )
                for _ in range(args.n_bootstrap)
            ]
            bootstrap_passes = [
                _stage20_gate(sample, stage19_effect, args)
                for sample in bootstrap_metrics
            ]
            leave_one_out_metrics = [
                _metrics_for_indices(
                    arms,
                    items,
                    [index for index in all_indices if index != dropped],
                )
                for dropped in all_indices
            ]
            leave_one_out_passes = [
                _stage20_gate(sample, stage19_effect, args)
                for sample in leave_one_out_metrics
            ]
            budget_gaps = [sample["budget_gap"] for sample in bootstrap_metrics]
            argmax_gaps = [sample["argmax_gap"] for sample in bootstrap_metrics]
            target_budgets = [sample["target_budget"] for sample in bootstrap_metrics]
            target_argmax = [sample["target_argmax"] for sample in bootstrap_metrics]
            leaks = [sample["target_leak"] for sample in bootstrap_metrics]
            leave_budget_gaps = [sample["budget_gap"] for sample in leave_one_out_metrics]
            bootstrap_pass_rate = _mean([float(value) for value in bootstrap_passes])
            leave_one_out_pass_fraction = _mean([float(value) for value in leave_one_out_passes])
            row = {
                "candidate_cell_id": key[0],
                "layer": key[1],
                "stage20_gate_passed": original_gate,
                "coverage_gate_passed": coverage,
                "n_items": n_items,
                "stage19_budget_effect": stage19_effect,
                "original_target_budget": original["target_budget"],
                "original_budget_gap": original["budget_gap"],
                "original_target_argmax": original["target_argmax"],
                "original_argmax_gap": original["argmax_gap"],
                "original_target_leak": original["target_leak"],
                "bootstrap_pass_rate": bootstrap_pass_rate,
                "bootstrap_budget_gap_p05": _quantile(budget_gaps, 0.05),
                "bootstrap_budget_gap_p50": _quantile(budget_gaps, 0.50),
                "bootstrap_budget_gap_p95": _quantile(budget_gaps, 0.95),
                "bootstrap_argmax_gap_p05": _quantile(argmax_gaps, 0.05),
                "bootstrap_argmax_gap_p50": _quantile(argmax_gaps, 0.50),
                "bootstrap_target_budget_p05": _quantile(target_budgets, 0.05),
                "bootstrap_target_argmax_p05": _quantile(target_argmax, 0.05),
                "bootstrap_target_leak_p95": _quantile(leaks, 0.95),
                "leave_one_out_pass_fraction": leave_one_out_pass_fraction,
                "leave_one_out_min_budget_gap": min(leave_budget_gaps) if leave_budget_gaps else 0.0,
                "max_single_item_abs_share": _max_single_item_abs_share(arms, items),
            }
        else:
            row = {
                "candidate_cell_id": key[0],
                "layer": key[1],
                "stage20_gate_passed": original_gate,
                "coverage_gate_passed": coverage,
                "n_items": n_items,
                "stage19_budget_effect": stage19_effect,
                "original_target_budget": _as_float(stage20_row, "target_subspace_budget_effect"),
                "original_budget_gap": _as_float(stage20_row, "target_minus_max_control_budget"),
                "original_target_argmax": _as_float(
                    stage20_row, "target_subspace_argmax_success_rate"
                ),
                "original_argmax_gap": _as_float(stage20_row, "target_minus_max_control_argmax"),
                "original_target_leak": _as_float(stage20_row, "target_subspace_leak_rate"),
                "bootstrap_pass_rate": 0.0,
                "bootstrap_budget_gap_p05": 0.0,
                "bootstrap_budget_gap_p50": 0.0,
                "bootstrap_budget_gap_p95": 0.0,
                "bootstrap_argmax_gap_p05": 0.0,
                "bootstrap_argmax_gap_p50": 0.0,
                "bootstrap_target_budget_p05": 0.0,
                "bootstrap_target_argmax_p05": 0.0,
                "bootstrap_target_leak_p95": 1.0,
                "leave_one_out_pass_fraction": 0.0,
                "leave_one_out_min_budget_gap": 0.0,
                "max_single_item_abs_share": 1.0,
            }
        row["bootstrap_gate_passed"] = int(
            original_gate
            and coverage
            and row["bootstrap_pass_rate"] >= args.min_bootstrap_pass_rate
            and row["bootstrap_budget_gap_p05"] >= args.min_budget_gap_p05
            and row["bootstrap_argmax_gap_p05"] >= args.min_argmax_gap_p05
            and row["bootstrap_target_budget_p05"] >= args.min_subspace_budget_effect
            and row["bootstrap_target_leak_p95"] <= args.max_off_policy_leak
            and row["leave_one_out_pass_fraction"] >= args.min_leave_one_out_pass_fraction
            and row["max_single_item_abs_share"] <= args.max_single_item_abs_share
        )
        rows.append(row)
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    stage20_passed = [row for row in rows if int(row["stage20_gate_passed"]) == 1]
    stable = [row for row in rows if int(row["bootstrap_gate_passed"]) == 1]
    if not rows:
        decision = "stage21_readout_subspace_stability_missing"
        readiness = "missing_stability_audit"
        paper_action = "run_stage21_before_using_stability_claims"
    elif not stage20_passed:
        decision = "stage21_not_applicable_no_stage20_candidates"
        readiness = "not_applicable_no_subspace_candidates"
        paper_action = "keep_stage20_negative_or_incomplete_boundary"
    elif len(stable) == len(stage20_passed):
        decision = "stage21_all_stage20_candidates_item_stable"
        readiness = "validated_no_gpu_item_stability_all_stage20_candidates"
        paper_action = "promote_stage20_named_rows_with_item_stability_caveat"
    elif stable:
        decision = "stage21_partial_item_stable_readout_subspace_candidates"
        readiness = "validated_no_gpu_item_stability_subset"
        paper_action = "promote_only_stage21_stable_named_subspace_rows"
    else:
        decision = "stage21_stage20_candidates_fragile_under_item_bootstrap"
        readiness = "validated_no_gpu_stability_boundary"
        paper_action = "keep_stage20_rows_as_partial_candidates_not_stable_claims"
    best = max(
        rows,
        key=lambda row: (
            row["bootstrap_gate_passed"],
            row["bootstrap_pass_rate"],
            row["bootstrap_budget_gap_p05"],
            row["original_budget_gap"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_cell_layer_rows": len(rows),
        "n_stage20_gate_passed_rows": len(stage20_passed),
        "n_bootstrap_stable_rows": len(stable),
        "stage20_passed_fraction": len(stage20_passed) / len(rows) if rows else 0.0,
        "bootstrap_stable_fraction_of_stage20_passed": (
            len(stable) / len(stage20_passed) if stage20_passed else 0.0
        ),
        "best_stability_row": best,
        "effect_paths": args.effect_paths,
        "stage20_matrix": args.stage20_matrix,
        "thresholds": {
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "min_items_per_arm": args.min_items_per_arm,
            "min_bootstrap_pass_rate": args.min_bootstrap_pass_rate,
            "min_budget_gap_p05": args.min_budget_gap_p05,
            "min_argmax_gap_p05": args.min_argmax_gap_p05,
            "min_leave_one_out_pass_fraction": args.min_leave_one_out_pass_fraction,
            "max_single_item_abs_share": args.max_single_item_abs_share,
            "min_subspace_budget_effect": args.min_subspace_budget_effect,
            "min_stage19_budget_ratio": args.min_stage19_budget_ratio,
            "min_argmax_success_rate": args.min_argmax_success_rate,
            "min_control_budget_gap": args.min_control_budget_gap,
            "min_control_argmax_gap": args.min_control_argmax_gap,
            "max_orthogonal_stage19_ratio": args.max_orthogonal_stage19_ratio,
            "max_off_policy_leak": args.max_off_policy_leak,
        },
        "allowed_now": (
            "Stage-21 can support only item-stable named Stage-20 readout-subspace "
            "rows whose bootstrap resamples and leave-one-out drops preserve the "
            "Stage-20 gate against orthogonal, random, and wrong-channel controls."
        ),
        "forbidden_now": (
            "Do not claim broad internal belief control, model-family generality, "
            "non-final policy/query mediation, or complete writer localization from "
            "Stage-21. It is a stability gate over Stage-20 rows, not new causal scope."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-21 Readout-Subspace Stability Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Stage-20 gate-passed rows: `{decision['n_stage20_gate_passed_rows']}`",
        f"- Bootstrap-stable rows: `{decision['n_bootstrap_stable_rows']}`",
        "",
        "## Stability Matrix",
        "",
        "| cell | layer | stage20 gate | n | pass rate | gap p05 | argmax gap p05 | loo pass | max item share | stable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {stage20_gate_passed} | {n_items} | "
            "{bootstrap_pass_rate:.3f} | {bootstrap_budget_gap_p05:.4f} | "
            "{bootstrap_argmax_gap_p05:.4f} | {leave_one_out_pass_fraction:.3f} | "
            "{max_single_item_abs_share:.3f} | {bootstrap_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This no-GPU audit resamples Stage-20 item-level effects to test whether "
            "the named readout-subspace candidates are stable rather than driven by "
            "a small number of items. It reuses the Stage-20 gate under bootstrap "
            "samples and leave-one-out drops.",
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
    parser = argparse.ArgumentParser(description="Audit item stability of Stage-20 subspace rows.")
    parser.add_argument(
        "--effect-paths",
        nargs="+",
        default=["runs/stage20_readout_subspace_full_20260710/stage20_readout_subspace_effects.csv"],
    )
    parser.add_argument(
        "--stage20-matrix",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_matrix.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--min-items-per-arm", type=int, default=30)
    parser.add_argument("--min-bootstrap-pass-rate", type=float, default=0.90)
    parser.add_argument("--min-budget-gap-p05", type=float, default=0.35)
    parser.add_argument("--min-argmax-gap-p05", type=float, default=0.0)
    parser.add_argument("--min-leave-one-out-pass-fraction", type=float, default=0.85)
    parser.add_argument("--max-single-item-abs-share", type=float, default=0.35)
    parser.add_argument("--min-subspace-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-stage19-budget-ratio", type=float, default=0.35)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.35)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-orthogonal-stage19-ratio", type=float, default=0.50)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _audit_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage21_readout_subspace_stability_matrix.csv", rows)
    _write_json(output_dir / "stage21_readout_subspace_stability_decision.json", decision)
    _write_text(output_dir / "stage21_readout_subspace_stability_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-21 readout-subspace stability audit to {output_dir}")


if __name__ == "__main__":
    main()
