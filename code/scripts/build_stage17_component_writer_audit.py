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


def _stage16_summaries(run_dir: str | Path) -> dict[tuple[str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in _read_csv(Path(run_dir) / "stage14_intervention_summary.csv"):
        out[(row["candidate_cell_id"], row["layer"], row["arm"])] = row
    return out


def _stage17_summaries(run_dir: str | Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    out: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in _read_csv(Path(run_dir) / "stage17_component_summary.csv"):
        out[
            (
                row["candidate_cell_id"],
                row["layer"],
                row.get("component", ""),
                row.get("control_role", ""),
            )
        ] = row
    return out


def _matrix_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    stage16 = _stage16_summaries(args.stage16_run_dir)
    stage17 = _stage17_summaries(args.component_run_dir)
    keys = sorted(
        {
            (cell, layer, component)
            for (cell, layer, component, role) in stage17
            if role == "component_writer_candidate"
        },
        key=lambda value: (value[0], int(value[1]), value[2]),
    )
    rows: list[dict[str, Any]] = []
    for cell, layer, component in keys:
        final = stage16.get((cell, layer, "final_token_only_policy_patch"), {})
        raw = stage16.get((cell, layer, "multi_site_policy_final_synergy"), {})
        candidate = stage17.get((cell, layer, component, "component_writer_candidate"), {})
        wrong = stage17.get((cell, layer, component, "component_writer_wrong_channel_control"), {})

        final_effect = _as_float(final, "mean_signed_budget_effect")
        final_argmax = _as_float(final, "expected_argmax_success_rate")
        raw_effect = _as_float(raw, "mean_signed_budget_effect")
        candidate_effect = _as_float(candidate, "mean_signed_budget_effect")
        candidate_argmax = _as_float(candidate, "expected_argmax_success_rate")
        candidate_leak = _as_float(candidate, "off_policy_leak_rate")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        wrong_argmax = _as_float(wrong, "expected_argmax_success_rate")
        wrong_leak = _as_float(wrong, "off_policy_leak_rate")

        candidate_n = _as_int(candidate, "n")
        wrong_n = _as_int(wrong, "n")
        final_n = _as_int(final, "n")
        coverage = int(
            candidate_n >= args.min_rows_per_gate
            and final_n >= args.min_rows_per_gate
            and wrong_n >= args.min_rows_per_gate
        )
        budget_reproduction = int(
            coverage
            and candidate_effect >= args.min_component_budget_effect
            and _safe_ratio(candidate_effect, final_effect) >= args.min_component_final_budget_ratio
        )
        argmax_reproduction = int(
            coverage
            and candidate_argmax >= args.min_component_argmax_success_rate
            and final_argmax - candidate_argmax <= args.max_final_component_argmax_gap
        )
        specificity = int(
            coverage
            and candidate_effect >= wrong_effect + args.min_component_control_budget_gap
            and candidate_argmax >= wrong_argmax + args.min_component_control_argmax_gap
        )
        leak = int(coverage and candidate_leak <= args.max_off_policy_leak)
        component_writer = int(
            coverage and budget_reproduction and argmax_reproduction and specificity and leak
        )
        rows.append(
            {
                "candidate_cell_id": cell,
                "layer": layer,
                "component": component,
                "coverage_gate_passed": coverage,
                "stage16_raw_multi_site_budget_effect": raw_effect,
                "stage16_final_token_only_n": final_n,
                "stage16_final_token_only_budget_effect": final_effect,
                "stage16_final_token_only_argmax_success_rate": final_argmax,
                "component_candidate_n": candidate_n,
                "component_candidate_budget_effect": candidate_effect,
                "component_candidate_argmax_success_rate": candidate_argmax,
                "component_candidate_leak_rate": candidate_leak,
                "component_wrong_channel_n": wrong_n,
                "component_wrong_channel_budget_effect": wrong_effect,
                "component_wrong_channel_argmax_success_rate": wrong_argmax,
                "component_wrong_channel_leak_rate": wrong_leak,
                "component_to_final_budget_ratio": _safe_ratio(candidate_effect, final_effect),
                "component_to_raw_budget_ratio": _safe_ratio(candidate_effect, raw_effect),
                "component_minus_wrong_channel_budget": candidate_effect - wrong_effect,
                "component_minus_wrong_channel_argmax": candidate_argmax - wrong_argmax,
                "budget_reproduction_gate_passed": budget_reproduction,
                "argmax_reproduction_gate_passed": argmax_reproduction,
                "specificity_control_gate_passed": specificity,
                "leak_gate_passed": leak,
                "component_writer_gate_passed": component_writer,
            }
        )
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    passed = [row for row in rows if int(row["component_writer_gate_passed"]) == 1]
    complete = [row for row in rows if int(row["coverage_gate_passed"]) == 1]
    total = len(rows)
    pass_fraction = len(passed) / total if total else 0.0
    complete_fraction = len(complete) / total if total else 0.0
    if total and pass_fraction >= args.min_generalization_fraction:
        decision = "stage17_component_writer_generalized_candidate"
        readiness = "validated_real_component_writer_candidate"
        paper_action = "promote_component_writer_candidate_with_strict_scope"
    elif passed:
        decision = "stage17_component_writer_partial_candidate"
        readiness = "validated_real_component_writer_partial"
        paper_action = "use_as_named_component_writer_candidate_only"
    elif complete:
        decision = "stage17_component_writer_not_localized"
        readiness = "validated_real_negative_component_writer_audit"
        paper_action = "keep_final_readout_shortcut_boundary_and_pivot_to_distributed_or_multilayer_writer"
    else:
        decision = "stage17_component_writer_incomplete"
        readiness = "partial_or_smoke_component_writer_outputs"
        paper_action = "finish_component coverage before mechanism claims"
    best = max(
        rows,
        key=lambda row: (
            row["component_writer_gate_passed"],
            row["component_to_final_budget_ratio"],
            row["component_minus_wrong_channel_budget"],
            row["component_candidate_argmax_success_rate"],
        ),
        default={},
    )
    return {
        "decision": decision,
        "readiness": readiness,
        "n_component_rows": total,
        "n_complete_component_rows": len(complete),
        "n_component_writer_gate_passed_rows": len(passed),
        "component_writer_pass_fraction": pass_fraction,
        "complete_fraction": complete_fraction,
        "best_component_writer_row": best,
        "stage16_run_dir": args.stage16_run_dir,
        "component_run_dir": args.component_run_dir,
        "thresholds": {
            "min_rows_per_gate": args.min_rows_per_gate,
            "min_component_budget_effect": args.min_component_budget_effect,
            "min_component_final_budget_ratio": args.min_component_final_budget_ratio,
            "min_component_argmax_success_rate": args.min_component_argmax_success_rate,
            "max_final_component_argmax_gap": args.max_final_component_argmax_gap,
            "min_component_control_budget_gap": args.min_component_control_budget_gap,
            "min_component_control_argmax_gap": args.min_component_control_argmax_gap,
            "max_off_policy_leak": args.max_off_policy_leak,
            "min_generalization_fraction": args.min_generalization_fraction,
        },
        "allowed_now": (
            "A passed row supports a named final-token component-writer candidate: "
            "that component reproduces a large fraction of Stage-16 final-token-only "
            "budget/argmax movement and beats matched wrong-channel component controls."
        ),
        "forbidden_now": (
            "Do not claim broad internal-causal belief control or non-final policy/query "
            "mediation from Stage-17. This audit only localizes the writer of the "
            "final-readout shortcut under covered cells/layers/components."
        ),
        "paper_action": paper_action,
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-17 Component-Writer Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Component rows: `{decision['n_component_rows']}`",
        f"- Complete component rows: `{decision['n_complete_component_rows']}`",
        f"- Component-writer gate passed rows: `{decision['n_component_writer_gate_passed_rows']}`",
        f"- Pass fraction: `{decision['component_writer_pass_fraction']:.3f}`",
        "",
        "## Gate Matrix",
        "",
        "| cell | layer | component | final budget | component budget | component/final | wrong budget | budget gap | component argmax | wrong argmax | writer gate |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {component} | "
            "{stage16_final_token_only_budget_effect:.4f} | "
            "{component_candidate_budget_effect:.4f} | {component_to_final_budget_ratio:.3f} | "
            "{component_wrong_channel_budget_effect:.4f} | {component_minus_wrong_channel_budget:.4f} | "
            "{component_candidate_argmax_success_rate:.3f} | "
            "{component_wrong_channel_argmax_success_rate:.3f} | "
            "{component_writer_gate_passed} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage-16 explains raw multi-site effects as a direct final-token readout "
            "shortcut. Stage-17 asks a narrower upstream question: whether the "
            "shortcut state is mainly written by the final-token self-attention branch "
            "or the final-token MLP branch at the same layer. The wrong-channel "
            "component control blocks promotion when component replacement is merely "
            "a nonspecific answer-state perturbation.",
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
    parser = argparse.ArgumentParser(description="Audit Stage-17 final-token component-writer outputs.")
    parser.add_argument("--component-run-dir", default="runs/stage17_component_writer_full_20260710")
    parser.add_argument("--stage16-run-dir", default="runs/stage16_readout_shortcut_generalization_20260710")
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-component-budget-effect", type=float, default=0.25)
    parser.add_argument("--min-component-final-budget-ratio", type=float, default=0.75)
    parser.add_argument("--min-component-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--max-final-component-argmax-gap", type=float, default=0.15)
    parser.add_argument("--min-component-control-budget-gap", type=float, default=0.25)
    parser.add_argument("--min-component-control-argmax-gap", type=float, default=0.05)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.25)
    parser.add_argument("--min-generalization-fraction", type=float, default=0.50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _matrix_rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage17_component_writer_matrix.csv", rows)
    _write_json(output_dir / "stage17_component_writer_decision.json", decision)
    _write_text(output_dir / "stage17_component_writer_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-17 component-writer audit to {output_dir}")


if __name__ == "__main__":
    main()
