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


def _summary_rows(run_dirs: list[str]) -> dict[tuple[str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for run_dir in run_dirs:
        for row in _read_csv(Path(run_dir) / "stage14_intervention_summary.csv"):
            key = (row.get("candidate_cell_id", ""), row.get("layer", ""), row.get("arm", ""))
            enriched = dict(row)
            enriched["run_dir"] = run_dir
            out[key] = enriched
    return out


def _safe_ratio(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def _cell_layer_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    summaries = _summary_rows(args.run_dirs)
    cell_layers = sorted(
        {(cell, layer) for cell, layer, _arm in summaries},
        key=lambda value: (value[0], int(value[1])),
    )
    rows: list[dict[str, Any]] = []
    for cell, layer in cell_layers:
        raw = summaries.get((cell, layer, "multi_site_policy_final_synergy"), {})
        final = summaries.get((cell, layer, "final_token_only_policy_patch"), {})
        residual = summaries.get((cell, layer, "residualized_multisite_no_final"), {})
        wrong = summaries.get((cell, layer, "same_margin_wrong_channel_direction"), {})
        raw_effect = _as_float(raw, "mean_signed_budget_effect")
        raw_argmax = _as_float(raw, "expected_argmax_success_rate")
        final_effect = _as_float(final, "mean_signed_budget_effect")
        final_argmax = _as_float(final, "expected_argmax_success_rate")
        residual_effect = _as_float(residual, "mean_signed_budget_effect")
        residual_argmax = _as_float(residual, "expected_argmax_success_rate")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        wrong_argmax = _as_float(wrong, "expected_argmax_success_rate")
        coverage = int(
            all(
                _as_int(row, "n") >= args.min_rows_per_arm
                for row in (raw, final, residual, wrong)
            )
        )
        final_budget_ratio = _safe_ratio(final_effect, raw_effect)
        residual_budget_ratio = _safe_ratio(residual_effect, raw_effect)
        final_reproduces = int(
            coverage
            and final_effect >= args.min_raw_budget_effect
            and final_budget_ratio >= args.min_final_raw_budget_ratio
            and abs(final_argmax - raw_argmax) <= args.max_final_raw_argmax_gap
        )
        residual_budget_collapses = int(
            coverage and residual_budget_ratio <= args.max_residual_raw_budget_ratio
        )
        residual_argmax_collapses = int(
            coverage and residual_argmax <= args.max_residual_argmax_success_rate
        )
        residual_collapses = int(
            coverage
            and residual_budget_collapses
            and residual_argmax_collapses
        )
        final_beats_residual = int(
            coverage and final_effect >= residual_effect + args.min_final_residual_budget_gap
        )
        wrong_channel_active = int(
            coverage
            and (
                wrong_effect >= args.min_wrong_channel_budget_effect
                or wrong_argmax >= args.min_wrong_channel_argmax_success_rate
            )
        )
        shortcut_gate = int(
            coverage and final_reproduces and residual_collapses and final_beats_residual
        )
        budget_shortcut_gate = int(
            coverage
            and final_reproduces
            and residual_budget_collapses
            and final_beats_residual
        )
        residual_mediation_gate = int(
            coverage
            and residual_effect >= final_effect + args.min_final_residual_budget_gap
            and residual_argmax >= args.min_residual_mediation_argmax_success_rate
        )
        rows.append(
            {
                "candidate_cell_id": cell,
                "layer": layer,
                "coverage_gate_passed": coverage,
                "raw_multi_site_n": _as_int(raw, "n"),
                "raw_multi_site_budget_effect": raw_effect,
                "raw_multi_site_argmax_success_rate": raw_argmax,
                "raw_multi_site_leak_rate": _as_float(raw, "off_policy_leak_rate"),
                "final_token_only_n": _as_int(final, "n"),
                "final_token_only_budget_effect": final_effect,
                "final_token_only_argmax_success_rate": final_argmax,
                "final_token_only_leak_rate": _as_float(final, "off_policy_leak_rate"),
                "residualized_no_final_n": _as_int(residual, "n"),
                "residualized_no_final_budget_effect": residual_effect,
                "residualized_no_final_argmax_success_rate": residual_argmax,
                "residualized_no_final_leak_rate": _as_float(residual, "off_policy_leak_rate"),
                "wrong_channel_final_n": _as_int(wrong, "n"),
                "wrong_channel_final_budget_effect": wrong_effect,
                "wrong_channel_final_argmax_success_rate": wrong_argmax,
                "wrong_channel_final_leak_rate": _as_float(wrong, "off_policy_leak_rate"),
                "final_to_raw_budget_ratio": final_budget_ratio,
                "residual_to_raw_budget_ratio": residual_budget_ratio,
                "raw_minus_final_token_only_budget": raw_effect - final_effect,
                "final_minus_residualized_budget": final_effect - residual_effect,
                "final_reproduction_gate_passed": final_reproduces,
                "residual_budget_collapse_gate_passed": residual_budget_collapses,
                "residual_argmax_collapse_gate_passed": residual_argmax_collapses,
                "residual_collapse_gate_passed": residual_collapses,
                "final_beats_residual_gate_passed": final_beats_residual,
                "wrong_channel_diagnostic_active": wrong_channel_active,
                "budget_readout_shortcut_gate_passed": budget_shortcut_gate,
                "readout_shortcut_gate_passed": shortcut_gate,
                "residual_mediation_gate_passed": residual_mediation_gate,
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(rows)
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    shortcut = [row for row in rows if int(row["readout_shortcut_gate_passed"]) == 1]
    budget_shortcut = [
        row for row in rows if int(row["budget_readout_shortcut_gate_passed"]) == 1
    ]
    residual = [row for row in rows if int(row["residual_mediation_gate_passed"]) == 1]
    fraction = len(shortcut) / total if total else 0.0
    budget_fraction = len(budget_shortcut) / total if total else 0.0
    complete_fraction = len(complete) / total if total else 0.0
    if total and len(shortcut) == total:
        decision = "stage16_strict_readout_shortcut_generalized"
        readiness = "validated_real_strict_readout_shortcut_generalization"
        paper_action = "promote_final_readout_shortcut_as_mechanism_boundary"
    elif total and len(budget_shortcut) == total and not residual:
        decision = "stage16_budget_readout_shortcut_generalized_argmax_caveated"
        readiness = "validated_real_budget_shortcut_with_argmax_caveat"
        paper_action = "promote_bounded_final_readout_shortcut_boundary_with_argmax_caveat"
    elif total and fraction >= args.min_generalization_fraction and complete_fraction >= args.min_generalization_fraction:
        decision = "stage16_readout_shortcut_partial_generalization"
        readiness = "validated_real_readout_shortcut_partial"
        paper_action = "use_as_bounded_generalization_with_slice_caveats"
    else:
        decision = "stage16_readout_shortcut_incomplete"
        readiness = "partial_or_failed_readout_shortcut_evidence"
        paper_action = "keep_stage16_as_diagnostic_until_coverage_and_gates_pass"
    if residual:
        paper_action = "reopen_non_final_mediation_for_the_named_rows_only"
    best_shortcut = max(
        rows,
        key=lambda row: (
            row["readout_shortcut_gate_passed"],
            row["final_to_raw_budget_ratio"],
            -row["residual_to_raw_budget_ratio"],
            row["raw_multi_site_budget_effect"],
        ),
        default={},
    )
    best_residual = max(
        rows,
        key=lambda row: (
            row["residual_mediation_gate_passed"],
            row["residualized_no_final_argmax_success_rate"],
            row["residualized_no_final_budget_effect"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_cell_layer_rows": total,
        "n_complete_rows": len(complete),
        "n_shortcut_gate_passed_rows": len(shortcut),
        "n_budget_shortcut_gate_passed_rows": len(budget_shortcut),
        "n_residual_mediation_gate_passed_rows": len(residual),
        "shortcut_generalization_fraction": fraction,
        "budget_shortcut_generalization_fraction": budget_fraction,
        "complete_fraction": complete_fraction,
        "best_shortcut_row": best_shortcut,
        "best_residual_row": best_residual,
        "run_dirs": args.run_dirs,
        "thresholds": {
            "min_rows_per_arm": args.min_rows_per_arm,
            "min_final_raw_budget_ratio": args.min_final_raw_budget_ratio,
            "max_final_raw_argmax_gap": args.max_final_raw_argmax_gap,
            "max_residual_argmax_success_rate": args.max_residual_argmax_success_rate,
            "max_residual_raw_budget_ratio": args.max_residual_raw_budget_ratio,
            "min_generalization_fraction": args.min_generalization_fraction,
        },
        "allowed_now": (
            "Stage-16 can support a bounded final-readout shortcut mechanism boundary "
            "for rows with complete four-arm coverage, final-only reproduction, "
            "residualized budget collapse, and no residual mediation gate. Treat strict "
            "argmax-collapse as a stronger subclaim."
        ),
        "forbidden_now": (
            "Do not claim policy-channel mediation on rows where residualized no-final "
            "patching fails, and do not generalize the shortcut beyond covered cells/layers."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-16 Readout Shortcut Generalization Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Cell-layer rows: `{decision['n_cell_layer_rows']}`",
        f"- Complete four-arm rows: `{decision['n_complete_rows']}`",
        f"- Shortcut gate passed rows: `{decision['n_shortcut_gate_passed_rows']}`",
        f"- Budget shortcut gate passed rows: `{decision['n_budget_shortcut_gate_passed_rows']}`",
        f"- Residual mediation gate passed rows: `{decision['n_residual_mediation_gate_passed_rows']}`",
        f"- Shortcut generalization fraction: `{decision['shortcut_generalization_fraction']:.3f}`",
        f"- Budget shortcut generalization fraction: `{decision['budget_shortcut_generalization_fraction']:.3f}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | layer | raw budget | final-only budget | final/raw | residual budget | residual/raw | residual argmax | wrong budget | budget shortcut | strict shortcut | residual mediation |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {raw_multi_site_budget_effect:.4f} | "
            "{final_token_only_budget_effect:.4f} | {final_to_raw_budget_ratio:.3f} | "
            "{residualized_no_final_budget_effect:.4f} | {residual_to_raw_budget_ratio:.3f} | "
            "{residualized_no_final_argmax_success_rate:.3f} | {wrong_channel_final_budget_effect:.4f} | "
            "{budget_readout_shortcut_gate_passed} | {readout_shortcut_gate_passed} | "
            "{residual_mediation_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "A passed shortcut row means raw multi-site patching is reproduced by a "
            "final-token-only patch, while removing final-token patching collapses the "
            "residualized description/query intervention. This is a mechanism boundary: "
            "it explains why raw multi-site effects cannot be promoted as policy-channel "
            "mediation. The budget shortcut gate uses the typed flip-budget object; the "
            "strict shortcut gate additionally requires residualized argmax success to "
            "fall below the conservative threshold.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-16 readout-shortcut generalization run.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        default=["runs/stage16_readout_shortcut_generalization_20260710"],
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-arm", type=int, default=10)
    parser.add_argument("--min-raw-budget-effect", type=float, default=0.25)
    parser.add_argument("--min-final-raw-budget-ratio", type=float, default=0.90)
    parser.add_argument("--max-final-raw-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-residual-argmax-success-rate", type=float, default=0.10)
    parser.add_argument("--max-residual-raw-budget-ratio", type=float, default=0.20)
    parser.add_argument("--min-final-residual-budget-gap", type=float, default=0.50)
    parser.add_argument("--min-wrong-channel-budget-effect", type=float, default=1.00)
    parser.add_argument("--min-wrong-channel-argmax-success-rate", type=float, default=0.10)
    parser.add_argument("--min-residual-mediation-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--min-generalization-fraction", type=float, default=0.75)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _cell_layer_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage16_readout_shortcut_matrix.csv", rows)
    _write_json(output_dir / "stage16_readout_shortcut_decision.json", decision)
    _write_text(output_dir / "stage16_readout_shortcut_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-16 readout-shortcut audit to {output_dir}")


if __name__ == "__main__":
    main()
