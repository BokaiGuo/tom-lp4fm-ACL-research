#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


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


def _csv_values(value: str) -> set[str]:
    return {part.strip() for part in value.split(",") if part.strip()}


def _stage19_summaries(run_dirs: list[str]) -> dict[tuple[str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for run_dir in run_dirs:
        for row in _read_csv(Path(run_dir) / "stage14_intervention_summary.csv"):
            key = (row.get("candidate_cell_id", ""), row.get("layer", ""), row.get("arm", ""))
            enriched = dict(row)
            enriched["run_dir"] = run_dir
            out[key] = enriched
    return out


def _stage16_reference(run_dir: str | Path) -> dict[str, dict[str, str]]:
    refs: dict[str, dict[str, str]] = {}
    for row in _read_csv(Path(run_dir) / "stage14_intervention_summary.csv"):
        if row.get("arm") != "final_token_only_policy_patch":
            continue
        cell = row["candidate_cell_id"]
        current = refs.get(cell)
        if current is None or (
            _as_float(row, "mean_signed_budget_effect"),
            _as_float(row, "expected_argmax_success_rate"),
        ) > (
            _as_float(current, "mean_signed_budget_effect"),
            _as_float(current, "expected_argmax_success_rate"),
        ):
            refs[cell] = row
    return refs


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    summaries = _stage19_summaries(args.run_dirs)
    refs = _stage16_reference(args.stage16_run_dir)
    cell_layers = sorted(
        {(cell, layer) for cell, layer, _arm in summaries},
        key=lambda value: (value[0], int(value[1])),
    )
    late_layers = _csv_values(args.late_layers)
    rows: list[dict[str, Any]] = []
    for cell, layer in cell_layers:
        candidate = summaries.get((cell, layer, "final_token_only_policy_patch"), {})
        wrong = summaries.get((cell, layer, "same_margin_wrong_channel_direction"), {})
        reference = refs.get(cell, {})
        candidate_n = _as_int(candidate, "n")
        wrong_n = _as_int(wrong, "n")
        candidate_effect = _as_float(candidate, "mean_signed_budget_effect")
        candidate_argmax = _as_float(candidate, "expected_argmax_success_rate")
        candidate_leak = _as_float(candidate, "off_policy_leak_rate")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        wrong_argmax = _as_float(wrong, "expected_argmax_success_rate")
        reference_effect = _as_float(reference, "mean_signed_budget_effect")
        reference_argmax = _as_float(reference, "expected_argmax_success_rate")
        coverage = int(
            candidate_n >= args.min_rows_per_gate and wrong_n >= args.min_rows_per_gate
        )
        budget = int(
            coverage
            and candidate_effect >= args.min_budget_effect
            and _safe_ratio(candidate_effect, reference_effect) >= args.min_stage16_budget_ratio
        )
        argmax = int(coverage and candidate_argmax >= args.min_argmax_success_rate)
        specificity = int(
            coverage
            and candidate_effect >= wrong_effect + args.min_wrong_channel_budget_gap
            and candidate_argmax >= wrong_argmax + args.min_wrong_channel_argmax_gap
        )
        leak = int(coverage and candidate_leak <= args.max_off_policy_leak)
        gate = int(all([coverage, budget, argmax, specificity, leak]))
        rows.append(
            {
                "candidate_cell_id": cell,
                "layer": layer,
                "is_late_layer": int(layer in late_layers),
                "coverage_gate_passed": coverage,
                "candidate_n": candidate_n,
                "candidate_budget_effect": candidate_effect,
                "candidate_argmax_success_rate": candidate_argmax,
                "candidate_leak_rate": candidate_leak,
                "wrong_channel_n": wrong_n,
                "wrong_channel_budget_effect": wrong_effect,
                "wrong_channel_argmax_success_rate": wrong_argmax,
                "stage16_reference_budget_effect": reference_effect,
                "stage16_reference_argmax_success_rate": reference_argmax,
                "stage19_to_stage16_budget_ratio": _safe_ratio(candidate_effect, reference_effect),
                "stage19_minus_wrong_channel_budget": candidate_effect - wrong_effect,
                "stage19_minus_wrong_channel_argmax": candidate_argmax - wrong_argmax,
                "budget_gate_passed": budget,
                "argmax_gate_passed": argmax,
                "specificity_gate_passed": specificity,
                "leak_gate_passed": leak,
                "readout_layer_gate_passed": gate,
                "late_readout_layer_gate_passed": int(gate and layer in late_layers),
                "evidence_tier": candidate.get("evidence_tier", wrong.get("evidence_tier", "")),
                "run_dir": candidate.get("run_dir", wrong.get("run_dir", "")),
            }
        )
    return rows


def _profile_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells = sorted({row["candidate_cell_id"] for row in rows})
    profiles: list[dict[str, Any]] = []
    for cell in cells:
        group = [row for row in rows if row["candidate_cell_id"] == cell]
        best = max(
            group,
            key=lambda row: (
                row["readout_layer_gate_passed"],
                row["stage19_minus_wrong_channel_budget"],
                row["candidate_budget_effect"],
                row["candidate_argmax_success_rate"],
            ),
            default={},
        )
        late = [
            row for row in group if int(row["is_late_layer"]) == 1
        ]
        best_late = max(
            late,
            key=lambda row: (
                row["late_readout_layer_gate_passed"],
                row["stage19_minus_wrong_channel_budget"],
                row["candidate_budget_effect"],
                row["candidate_argmax_success_rate"],
            ),
            default={},
        )
        profiles.append(
            {
                "candidate_cell_id": cell,
                "n_layers": len(group),
                "n_complete_layers": sum(int(row["coverage_gate_passed"]) for row in group),
                "n_readout_layer_gate_passed": sum(
                    int(row["readout_layer_gate_passed"]) for row in group
                ),
                "n_late_readout_layer_gate_passed": sum(
                    int(row["late_readout_layer_gate_passed"]) for row in group
                ),
                "best_layer": best.get("layer", ""),
                "best_budget_effect": best.get("candidate_budget_effect", ""),
                "best_argmax_success_rate": best.get("candidate_argmax_success_rate", ""),
                "best_wrong_channel_budget_effect": best.get("wrong_channel_budget_effect", ""),
                "best_specificity_budget_gap": best.get("stage19_minus_wrong_channel_budget", ""),
                "best_gate_passed": best.get("readout_layer_gate_passed", ""),
                "best_late_layer": best_late.get("layer", ""),
                "best_late_budget_effect": best_late.get("candidate_budget_effect", ""),
                "best_late_argmax_success_rate": best_late.get("candidate_argmax_success_rate", ""),
                "best_late_specificity_budget_gap": best_late.get(
                    "stage19_minus_wrong_channel_budget", ""
                ),
                "best_late_gate_passed": best_late.get("late_readout_layer_gate_passed", ""),
            }
        )
    return profiles


def _decision(rows: list[dict[str, Any]], profiles: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(rows)
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    passed = [row for row in rows if int(row["readout_layer_gate_passed"]) == 1]
    late_passed = [row for row in rows if int(row["late_readout_layer_gate_passed"]) == 1]
    cell_passes = {
        profile["candidate_cell_id"]
        for profile in profiles
        if int(profile.get("n_readout_layer_gate_passed", 0) or 0) > 0
    }
    late_cell_passes = {
        profile["candidate_cell_id"]
        for profile in profiles
        if int(profile.get("n_late_readout_layer_gate_passed", 0) or 0) > 0
    }
    all_mock = bool(rows) and all(row.get("evidence_tier") == "mock_smoke_only" for row in rows)
    if all_mock:
        decision = "stage19_mock_readout_layer_audit_passed_not_evidence"
        readiness = "mock_smoke_only"
        paper_action = "use_as_runner_wiring_only_not_mechanism_evidence"
    elif total and len(late_cell_passes) == len(profiles) and profiles:
        decision = "stage19_late_readout_path_generalized_candidate"
        readiness = "validated_real_late_readout_path_candidate"
        paper_action = "promote_named_late_readout_path_candidates_only"
    elif late_passed:
        decision = "stage19_late_readout_path_partial_candidate"
        readiness = "validated_real_late_readout_path_partial"
        paper_action = "promote_named_late_layer_rows_only"
    elif passed:
        decision = "stage19_readout_layer_path_partial_candidate"
        readiness = "validated_real_readout_layer_path_partial"
        paper_action = "promote_named_layer_rows_only_with_late_layer_caveat"
    elif total and len(complete) == total:
        decision = "stage19_readout_layer_path_not_found"
        readiness = "validated_real_negative_readout_layer_sweep"
        paper_action = "keep_final_readout_shortcut_boundary_and_pivot_to_logit_lens_subspace"
    else:
        decision = "stage19_readout_layer_sweep_incomplete"
        readiness = "partial_or_running_readout_layer_sweep"
        paper_action = "finish_layer_sweep_before_changing_mechanism_claims"
    best = max(
        rows,
        key=lambda row: (
            row["readout_layer_gate_passed"],
            row["late_readout_layer_gate_passed"],
            row["stage19_minus_wrong_channel_budget"],
            row["candidate_budget_effect"],
            row["candidate_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_cell_layer_rows": total,
        "n_complete_rows": len(complete),
        "n_readout_layer_gate_passed_rows": len(passed),
        "n_late_readout_layer_gate_passed_rows": len(late_passed),
        "n_cells": len(profiles),
        "n_cells_with_any_passed_layer": len(cell_passes),
        "n_cells_with_late_passed_layer": len(late_cell_passes),
        "complete_fraction": len(complete) / total if total else 0.0,
        "readout_layer_pass_fraction": len(passed) / total if total else 0.0,
        "late_readout_layer_pass_fraction": len(late_passed) / total if total else 0.0,
        "best_readout_layer_row": best,
        "run_dirs": args.run_dirs,
        "stage16_run_dir": args.stage16_run_dir,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_budget_effect": args.min_budget_effect,
            "min_stage16_budget_ratio": args.min_stage16_budget_ratio,
            "min_argmax_success_rate": args.min_argmax_success_rate,
            "min_wrong_channel_budget_gap": args.min_wrong_channel_budget_gap,
            "min_wrong_channel_argmax_gap": args.min_wrong_channel_argmax_gap,
            "max_off_policy_leak": args.max_off_policy_leak,
            "late_layers": args.late_layers,
        },
        "allowed_now": (
            "Stage-19 can support only named final-token readout layer candidates whose "
            "same-layer final-token patch reproduces the Stage-16 budget effect, crosses "
            "the typed argmax gate, stays low-leak, and beats same-layer wrong-channel "
            "final-token controls."
        ),
        "forbidden_now": (
            "Do not claim broad internal belief control, non-final policy/query mediation, "
            "or a complete writer localization from this layer sweep alone."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]], profiles: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-19 Readout Layer-Sweep Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Complete rows: `{decision['n_complete_rows']}`",
        f"- Readout-layer gate passed rows: `{decision['n_readout_layer_gate_passed_rows']}`",
        f"- Late-readout gate passed rows: `{decision['n_late_readout_layer_gate_passed_rows']}`",
        f"- Cells with any passed layer: `{decision['n_cells_with_any_passed_layer']}/{decision['n_cells']}`",
        f"- Cells with late passed layer: `{decision['n_cells_with_late_passed_layer']}/{decision['n_cells']}`",
        "",
        "## Cell Profiles",
        "",
        "| cell | complete layers | passed layers | late passed | best layer | best budget | best gap | best gate | best late layer | best late budget | best late gap | best late gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in profiles:
        lines.append(
            "| {candidate_cell_id} | {n_complete_layers} | {n_readout_layer_gate_passed} | "
            "{n_late_readout_layer_gate_passed} | {best_layer} | {best_budget_effect} | "
            "{best_specificity_budget_gap} | {best_gate_passed} | {best_late_layer} | "
            "{best_late_budget_effect} | {best_late_specificity_budget_gap} | "
            "{best_late_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Top Layer Rows",
            "",
            "| cell | layer | budget | argmax | leak | wrong budget | wrong argmax | stage16 ratio | budget gap | gate | late gate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    top_rows = sorted(
        rows,
        key=lambda row: (
            row["readout_layer_gate_passed"],
            row["late_readout_layer_gate_passed"],
            row["stage19_minus_wrong_channel_budget"],
            row["candidate_budget_effect"],
        ),
        reverse=True,
    )[:16]
    for row in top_rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {candidate_budget_effect:.4f} | "
            "{candidate_argmax_success_rate:.3f} | {candidate_leak_rate:.3f} | "
            "{wrong_channel_budget_effect:.4f} | {wrong_channel_argmax_success_rate:.3f} | "
            "{stage19_to_stage16_budget_ratio:.3f} | {stage19_minus_wrong_channel_budget:.4f} | "
            "{readout_layer_gate_passed} | {late_readout_layer_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit asks whether the Stage-16 final-readout shortcut has a selective "
            "layerwise final-token readout path. Passing rows must beat same-layer "
            "wrong-channel final-token controls; high raw final-token effects that fail "
            "this specificity gate remain shortcut evidence, not causal localization.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-19 readout layer-sweep runs.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage19_readout_layer_sweep_full_20260710"],
    )
    parser.add_argument(
        "--stage16-run-dir",
        default="runs/stage16_readout_shortcut_generalization_20260710",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-budget-effect", type=float, default=0.50)
    parser.add_argument("--min-stage16-budget-ratio", type=float, default=0.60)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.25)
    parser.add_argument("--min-wrong-channel-budget-gap", type=float, default=0.50)
    parser.add_argument("--min-wrong-channel-argmax-gap", type=float, default=0.10)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.25)
    parser.add_argument("--late-layers", default="-2,-1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    profiles = _profile_rows(rows)
    decision = _decision(rows, profiles, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage19_readout_layer_sweep_matrix.csv", rows)
    _write_csv(output_dir / "stage19_readout_layer_sweep_profiles.csv", profiles)
    _write_json(output_dir / "stage19_readout_layer_sweep_decision.json", decision)
    _write_text(output_dir / "stage19_readout_layer_sweep_audit.md", _markdown(decision, rows, profiles))
    print(f"wrote Stage-19 readout layer-sweep audit to {output_dir}")


if __name__ == "__main__":
    main()
