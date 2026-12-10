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


def _summary(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (row.get("layer", ""), row.get("arm", "")): row
        for row in _read_csv(Path(path) / "stage14_intervention_summary.csv")
    }


def _rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    targeted: dict[tuple[str, str], dict[str, str]] = {}
    for path in args.targeted_run_dirs:
        targeted.update(_summary(path))
    final_only = _summary(args.final_token_only_run_dir)
    residual = _summary(args.residualized_run_dir)
    layers = sorted({layer for layer, _arm in residual}, key=lambda value: int(value))
    rows: list[dict[str, Any]] = []
    for layer in layers:
        multi = targeted.get((layer, "multi_site_policy_final_synergy"), {})
        wrong = targeted.get((layer, "same_margin_wrong_channel_direction"), {})
        random_row = targeted.get((layer, "random_site_patch"), {})
        final = final_only.get((layer, "final_token_only_policy_patch"), {})
        res = residual.get((layer, "residualized_multisite_no_final"), {})
        if not res:
            continue
        res_effect = _as_float(res, "mean_signed_budget_effect")
        final_effect = _as_float(final, "mean_signed_budget_effect")
        multi_effect = _as_float(multi, "mean_signed_budget_effect")
        wrong_effect = _as_float(wrong, "mean_signed_budget_effect")
        random_effect = _as_float(random_row, "p95_signed_budget_effect")
        rows.append(
            {
                "layer": layer,
                "candidate_cell_id": res.get("candidate_cell_id", ""),
                "residualized_n": _as_int(res, "n"),
                "residualized_budget_effect": res_effect,
                "residualized_argmax_success_rate": _as_float(
                    res, "expected_argmax_success_rate"
                ),
                "residualized_leak_rate": _as_float(res, "off_policy_leak_rate"),
                "raw_multi_site_budget_effect": multi_effect,
                "raw_multi_site_argmax_success_rate": _as_float(
                    multi, "expected_argmax_success_rate"
                ),
                "final_token_only_budget_effect": final_effect,
                "final_token_only_argmax_success_rate": _as_float(
                    final, "expected_argmax_success_rate"
                ),
                "wrong_channel_final_budget_effect": wrong_effect,
                "random_site_p95_effect": random_effect,
                "residual_minus_final_token_only": res_effect - final_effect,
                "residual_minus_wrong_channel_final": res_effect - wrong_effect,
                "residual_fraction_of_raw_multi_site": (
                    res_effect / multi_effect if multi_effect else 0.0
                ),
                "coverage_gate_passed": int(_as_int(res, "n") >= args.min_rows_per_gate),
                "random_gate_passed": int(res_effect >= random_effect + args.min_budget_gap),
                "final_token_only_gate_passed": int(
                    res_effect >= final_effect + args.min_residual_gap
                ),
                "wrong_channel_gate_passed": int(
                    res_effect >= wrong_effect + args.min_residual_gap
                ),
                "argmax_gate_passed": int(
                    _as_float(res, "expected_argmax_success_rate")
                    >= args.min_argmax_success_rate
                ),
                "leak_gate_passed": int(_as_float(res, "off_policy_leak_rate") <= args.max_leak),
            }
        )
    for row in rows:
        required = [
            "coverage_gate_passed",
            "random_gate_passed",
            "final_token_only_gate_passed",
            "wrong_channel_gate_passed",
            "argmax_gate_passed",
            "leak_gate_passed",
        ]
        row["all_required_gates_passed"] = int(all(int(row[key]) for key in required))
    return rows


def _decision(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    passed = [row for row in rows if int(row["all_required_gates_passed"]) == 1]
    best = max(
        rows,
        key=lambda row: (
            row["all_required_gates_passed"],
            row["residualized_argmax_success_rate"],
            row["residualized_budget_effect"],
        ),
        default={},
    )
    decision = (
        "stage15_residualized_multisite_candidate"
        if passed
        else "stage15_residualized_multisite_not_promoted"
    )
    return {
        "decision": decision,
        "readiness": "validated_real_residualized_intervention_outputs",
        "n_rows": len(rows),
        "n_passed_rows": len(passed),
        "best_residualized_signal": best,
        "residualized_run_dir": args.residualized_run_dir,
        "final_token_only_run_dir": args.final_token_only_run_dir,
        "targeted_run_dirs": args.targeted_run_dirs,
        "allowed_now": (
            "Use as residualized evidence about whether non-final policy/query sites "
            "survive removal of the direct final-token shortcut."
        ),
        "forbidden_now": (
            "Do not claim policy-channel mediation unless residualized multi-site beats "
            "final-token-only and wrong-channel final-token controls."
        ),
        "paper_action": (
            "promote_residualized_multisite_only_if_passed"
            if passed
            else "keep_mechanism_as_final_readout_shortcut_diagnosis"
        ),
    }


def _markdown(decision: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-15 Residualized Multi-Site Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Rows: `{decision['n_rows']}`",
        f"- Passed rows: `{decision['n_passed_rows']}`",
        "",
        "## Gate Matrix",
        "",
        "| layer | n | residual budget | residual argmax | final-only budget | wrong-final budget | residual/raw | all gates |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {layer} | {residualized_n} | {residualized_budget_effect:.4f} | "
            "{residualized_argmax_success_rate:.3f} | {final_token_only_budget_effect:.4f} | "
            "{wrong_channel_final_budget_effect:.4f} | {residual_fraction_of_raw_multi_site:.4f} | "
            "{all_required_gates_passed} |".format(**row)
        )
    lines.extend(
        [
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
    parser = argparse.ArgumentParser(description="Audit residualized no-final-token Stage-15 multi-site run.")
    parser.add_argument(
        "--targeted-run-dirs",
        nargs="+",
        default=[
            "runs/stage14_flip_budget_intervention_targeted_role1024_layer8_20260710",
            "runs/stage14_flip_budget_intervention_targeted_role1024_layer4_20260710",
        ],
    )
    parser.add_argument(
        "--final-token-only-run-dir",
        default="runs/stage14_final_token_decomposition_role1024_layers8_4_20260710",
    )
    parser.add_argument(
        "--residualized-run-dir",
        default="runs/stage15_residualized_multisite_role1024_layers8_4_20260710",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    parser.add_argument("--min-rows-per-gate", type=int, default=10)
    parser.add_argument("--min-budget-gap", type=float, default=0.05)
    parser.add_argument("--min-residual-gap", type=float, default=0.05)
    parser.add_argument("--min-argmax-success-rate", type=float, default=0.20)
    parser.add_argument("--max-leak", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = _rows(args)
    decision = _decision(rows, args)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage15_residualized_multisite_matrix.csv", rows)
    _write_json(output_dir / "stage15_residualized_multisite_decision.json", decision)
    _write_text(output_dir / "stage15_residualized_multisite_audit.md", _markdown(decision, rows))
    print(f"wrote Stage-15 residualized multi-site audit to {output_dir}")


if __name__ == "__main__":
    main()
