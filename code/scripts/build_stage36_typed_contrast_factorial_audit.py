#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DELTA_SOURCES = ("target_checkpoint", "source_checkpoint")
CONTRAST_SOURCES = ("target_checkpoint", "source_checkpoint")


def _read_effects(run_dirs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "stage36_typed_contrast_effects.csv"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                copied = dict(row)
                copied["run_dir"] = run_dir
                rows.append(copied)
    return rows


def _mean(rows: list[dict[str, str]], field: str) -> float:
    return sum(float(row[field]) for row in rows) / len(rows) if rows else 0.0


def _arm(rows: list[dict[str, str]], delta: str, contrast: str, role: str) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["stage36_delta_source"] == delta
        and row["stage36_contrast_source"] == contrast
        and row["stage36_channel_role"] == role
    ]
    return {
        "n": len(selected),
        "budget": _mean(selected, "signed_budget_effect"),
        "argmax": _mean(selected, "expected_argmax_success"),
        "leak": _mean(selected, "post_off_policy_leak"),
        "target_logit_delta": (
            sum(float(row[f"delta_{row['target_channel']}_logprob"]) for row in selected) / len(selected)
            if selected
            else 0.0
        ),
    }


def _label(source: str) -> str:
    return "native" if source == "target_checkpoint" else "external"


def _matrix(effect_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in effect_rows:
        grouped[
            (
                row["stage34_transport_direction"],
                row["candidate_cell_id"],
                row["layer"],
                row["stage36_alpha"],
            )
        ].append(row)
    matrix: list[dict[str, Any]] = []
    for (direction, candidate_cell, layer, alpha), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "transport_direction": direction,
            "candidate_cell_id": candidate_cell,
            "layer": layer,
            "alpha": float(alpha),
        }
        arm_values: dict[tuple[str, str, str], dict[str, Any]] = {}
        for delta in DELTA_SOURCES:
            for contrast in CONTRAST_SOURCES:
                for role in ("target", "wrong"):
                    value = _arm(rows, delta, contrast, role)
                    arm_values[(delta, contrast, role)] = value
                    prefix = f"{_label(delta)}_delta_{_label(contrast)}_{role}"
                    for key, metric in value.items():
                        summary[f"{prefix}_{key}"] = metric
            random_value = _arm(rows, delta, "random", "random")
            arm_values[(delta, "random", "random")] = random_value
            for key, metric in random_value.items():
                summary[f"{_label(delta)}_delta_random_{key}"] = metric
        coverage = int(
            all(value["n"] >= args.min_rows_per_arm for value in arm_values.values())
        )
        summary["coverage_gate_passed"] = coverage
        selective_count = 0
        for delta in DELTA_SOURCES:
            for contrast in CONTRAST_SOURCES:
                target = arm_values[(delta, contrast, "target")]
                wrong = arm_values[(delta, contrast, "wrong")]
                random_control = arm_values[(delta, "random", "random")]
                max_control_budget = max(wrong["budget"], random_control["budget"])
                max_control_argmax = max(wrong["argmax"], random_control["argmax"])
                gate = int(
                    coverage
                    and target["budget"] >= args.min_budget_effect
                    and target["argmax"] >= args.min_argmax_success
                    and target["budget"] >= max_control_budget + args.min_control_budget_gap
                    and target["argmax"] >= max_control_argmax + args.min_control_argmax_gap
                    and target["leak"] <= args.max_leak
                )
                prefix = f"{_label(delta)}_delta_{_label(contrast)}_contrast"
                summary[f"{prefix}_target_minus_control_budget"] = target["budget"] - max_control_budget
                summary[f"{prefix}_target_minus_control_argmax"] = target["argmax"] - max_control_argmax
                summary[f"{prefix}_selective_gate_passed"] = gate
                selective_count += gate
        y00 = arm_values[("target_checkpoint", "target_checkpoint", "target")]["budget"]
        y01 = arm_values[("target_checkpoint", "source_checkpoint", "target")]["budget"]
        y10 = arm_values[("source_checkpoint", "target_checkpoint", "target")]["budget"]
        y11 = arm_values[("source_checkpoint", "source_checkpoint", "target")]["budget"]
        a00 = arm_values[("target_checkpoint", "target_checkpoint", "target")]["argmax"]
        a01 = arm_values[("target_checkpoint", "source_checkpoint", "target")]["argmax"]
        a10 = arm_values[("source_checkpoint", "target_checkpoint", "target")]["argmax"]
        a11 = arm_values[("source_checkpoint", "source_checkpoint", "target")]["argmax"]
        t00 = arm_values[("target_checkpoint", "target_checkpoint", "target")]["target_logit_delta"]
        t01 = arm_values[("target_checkpoint", "source_checkpoint", "target")]["target_logit_delta"]
        t10 = arm_values[("source_checkpoint", "target_checkpoint", "target")]["target_logit_delta"]
        t11 = arm_values[("source_checkpoint", "source_checkpoint", "target")]["target_logit_delta"]
        summary.update(
            {
                "n_selective_target_contrast_gates": selective_count,
                "delta_source_main_budget": ((y10 + y11) - (y00 + y01)) / 2.0,
                "contrast_source_main_budget": ((y01 + y11) - (y00 + y10)) / 2.0,
                "delta_contrast_interaction_budget": y11 - y10 - y01 + y00,
                "delta_source_main_argmax": ((a10 + a11) - (a00 + a01)) / 2.0,
                "contrast_source_main_argmax": ((a01 + a11) - (a00 + a10)) / 2.0,
                "delta_contrast_interaction_argmax": a11 - a10 - a01 + a00,
                "delta_source_main_target_logit": ((t10 + t11) - (t00 + t01)) / 2.0,
                "contrast_source_main_target_logit": ((t01 + t11) - (t00 + t10)) / 2.0,
                "delta_contrast_interaction_target_logit": t11 - t10 - t01 + t00,
            }
        )
        matrix.append(summary)
    by_named: dict[tuple[str, str, str], dict[float, dict[str, Any]]] = defaultdict(dict)
    for row in matrix:
        by_named[(row["transport_direction"], row["candidate_cell_id"], row["layer"])][row["alpha"]] = row
    for alpha_rows in by_named.values():
        low = alpha_rows.get(args.low_alpha)
        high = alpha_rows.get(args.high_alpha)
        if not low or not high:
            continue
        dose_candidates = []
        for delta in ("native", "external"):
            for contrast in ("native", "external"):
                prefix = f"{delta}_delta_{contrast}_target"
                dose_candidates.append(
                    high[f"{prefix}_target_logit_delta"]
                    >= low[f"{prefix}_target_logit_delta"] + args.min_dose_target_logit_gain
                    and high[f"{prefix}_argmax"] >= low[f"{prefix}_argmax"]
                    and high[f"{prefix}_leak"] <= low[f"{prefix}_leak"] + args.max_dose_leak_increase
                )
        high["dose_response_gate_passed"] = int(any(dose_candidates))
        low["dose_response_gate_passed"] = 0
    for row in matrix:
        row.setdefault("dose_response_gate_passed", 0)
        row["promotion_gate_passed"] = int(
            row["coverage_gate_passed"]
            and row["alpha"] == args.high_alpha
            and row["n_selective_target_contrast_gates"] > 0
            and row["dose_response_gate_passed"]
        )
        effects = {
            "activation_trajectory_rewiring": abs(row["delta_source_main_target_logit"]),
            "typed_contrast_rewiring": abs(row["contrast_source_main_target_logit"]),
            "joint_checkpoint_coadaptation": abs(row["delta_contrast_interaction_target_logit"]),
        }
        row["mechanism_class"] = (
            max(effects, key=effects.get)
            if row["promotion_gate_passed"] and max(effects.values()) >= args.min_mechanism_effect
            else "not_promoted"
        )
    return matrix


def _decision(matrix: list[dict[str, Any]], effects: list[dict[str, str]]) -> dict[str, Any]:
    all_mock = bool(effects) and all(row["evidence_tier"] == "mock_smoke_only" for row in effects)
    complete = [row for row in matrix if row["coverage_gate_passed"]]
    promoted = [row for row in matrix if row["promotion_gate_passed"]]
    directions = sorted({row["transport_direction"] for row in matrix})
    classes: dict[str, int] = defaultdict(int)
    for row in promoted:
        classes[row["mechanism_class"]] += 1
    if all_mock:
        verdict = "stage36_mock_typed_contrast_factorial_wiring_only"
        readiness = "mock_smoke_only"
        allowed = "Use only to validate Stage-36 same-delta specificity, dose, factorial, and mechanism-classification wiring."
    elif len(directions) < 2 or len(complete) < len(matrix):
        verdict = "stage36_typed_contrast_factorial_incomplete"
        readiness = "partial_or_running"
        allowed = "Report only completed directional diagnostics."
    elif promoted:
        verdict = "stage36_typed_contrast_mechanism_selectively_identified"
        readiness = "validated_real_typed_contrast_mechanism_candidate"
        allowed = "For promoted named rows only, report the typed contrast mechanism class under same-delta wrong/random controls and dose response."
    else:
        verdict = "stage36_typed_contrast_mechanism_not_supported"
        readiness = "validated_real_typed_contrast_negative_boundary"
        allowed = "The tested one-vs-rest typed contrasts do not selectively mediate answer control under the Stage-36 gates."
    return {
        "decision": verdict,
        "readiness": readiness,
        "n_effect_rows": len(effects),
        "n_matrix_rows": len(matrix),
        "n_complete_rows": len(complete),
        "n_promoted_rows": len(promoted),
        "directions": directions,
        "mechanism_class_counts": dict(sorted(classes.items())),
        "allowed_now": allowed,
        "forbidden_now": "Do not claim broad belief control, universal checkpoint transfer, or complete writer localization.",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-36 typed contrast factorial.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-rows-per-arm", type=int, default=20)
    parser.add_argument("--min-budget-effect", type=float, default=1.0)
    parser.add_argument("--min-argmax-success", type=float, default=0.5)
    parser.add_argument("--min-control-budget-gap", type=float, default=0.5)
    parser.add_argument("--min-control-argmax-gap", type=float, default=0.1)
    parser.add_argument("--max-leak", type=float, default=0.25)
    parser.add_argument("--low-alpha", type=float, default=1.0)
    parser.add_argument("--high-alpha", type=float, default=2.0)
    parser.add_argument("--min-dose-target-logit-gain", type=float, default=0.2)
    parser.add_argument("--max-dose-leak-increase", type=float, default=0.1)
    parser.add_argument("--min-mechanism-effect", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    effects = _read_effects(args.run_dirs)
    matrix = _matrix(effects, args)
    decision = _decision(matrix, effects)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage36_typed_contrast_factorial_matrix.csv", matrix)
    (output_dir / "stage36_typed_contrast_factorial_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = [
        "# Stage-36 Typed Contrast Factorial Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Complete rows: `{decision['n_complete_rows']}/{decision['n_matrix_rows']}`",
        f"- Promoted rows: `{decision['n_promoted_rows']}`",
        f"- Mechanism classes: `{decision['mechanism_class_counts']}`",
        "",
        decision["allowed_now"],
        "",
        decision["forbidden_now"],
        "",
    ]
    (output_dir / "stage36_typed_contrast_factorial_audit.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
