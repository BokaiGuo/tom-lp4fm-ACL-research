#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def _read_json(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    return json.loads(candidate.read_text(encoding="utf-8")) if candidate.exists() else {}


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


def _effect_count(paths: list[str]) -> int:
    return sum(len(_read_csv(Path(path) / "stage14_intervention_effects.csv")) for path in paths)


def _gate_count(paths: list[str], field: str) -> int:
    total = 0
    for path in paths:
        for row in _read_csv(Path(path) / "stage14_intervention_gate_results.csv"):
            total += _as_int(row, field)
    return total


def _best_gate(paths: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for row in _read_csv(Path(path) / "stage14_intervention_gate_results.csv"):
            if row.get("arm") != "multi_site_policy_final_synergy":
                continue
            enriched: dict[str, Any] = dict(row)
            enriched["run_dir"] = path
            rows.append(enriched)
    if not rows:
        return {}
    best = sorted(
        rows,
        key=lambda row: (
            _as_int(row, "all_required_gates_passed"),
            _as_int(row, "coverage_gate_passed")
            + _as_int(row, "budget_gate_passed")
            + _as_int(row, "argmax_gate_passed")
            + _as_int(row, "leak_gate_passed")
            + _as_int(row, "mismatched_policy_gate_passed")
            + _as_int(row, "synergy_gate_passed"),
            _as_float(row, "expected_argmax_success_rate"),
            _as_float(row, "mean_signed_budget_effect"),
        ),
        reverse=True,
    )[0]
    return {
        "run_dir": best["run_dir"],
        "candidate_cell_id": best.get("candidate_cell_id", ""),
        "layer": best.get("layer", ""),
        "arm": best.get("arm", ""),
        "n": _as_int(best, "n"),
        "mean_signed_budget_effect": _as_float(best, "mean_signed_budget_effect"),
        "expected_argmax_success_rate": _as_float(best, "expected_argmax_success_rate"),
        "off_policy_leak_rate": _as_float(best, "off_policy_leak_rate"),
        "max_wrong_control_budget": _as_float(best, "max_wrong_control_budget"),
        "max_wrong_control_argmax": _as_float(best, "max_wrong_control_argmax"),
        "budget_gate_passed": _as_int(best, "budget_gate_passed"),
        "argmax_gate_passed": _as_int(best, "argmax_gate_passed"),
        "leak_gate_passed": _as_int(best, "leak_gate_passed"),
        "coverage_gate_passed": _as_int(best, "coverage_gate_passed"),
        "mismatched_policy_gate_passed": _as_int(best, "mismatched_policy_gate_passed"),
        "synergy_gate_passed": _as_int(best, "synergy_gate_passed"),
        "all_required_gates_passed": _as_int(best, "all_required_gates_passed"),
    }


def _summary_by_arm(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = _read_csv(Path(path) / "stage14_intervention_summary.csv")
    return {(row.get("layer", ""), row.get("arm", "")): row for row in rows}


def _decomposition_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    decomp = _summary_by_arm(args.decomposition_run_dir)
    out = []
    for path in args.targeted_run_dirs:
        summary = _summary_by_arm(path)
        layers = sorted(
            {layer for layer, arm in summary if arm == "multi_site_policy_final_synergy"},
            key=lambda value: int(value),
        )
        for layer in layers:
            multi = summary.get((layer, "multi_site_policy_final_synergy"), {})
            wrong = summary.get((layer, "same_margin_wrong_channel_direction"), {})
            final_only = decomp.get((layer, "final_token_only_policy_patch"), {})
            if not multi:
                continue
            multi_effect = _as_float(multi, "mean_signed_budget_effect")
            final_effect = _as_float(final_only, "mean_signed_budget_effect") if final_only else 0.0
            wrong_effect = _as_float(wrong, "mean_signed_budget_effect") if wrong else 0.0
            out.append(
                {
                    "layer": layer,
                    "candidate_cell_id": multi.get("candidate_cell_id", ""),
                    "multi_site_n": _as_int(multi, "n"),
                    "multi_site_budget_effect": multi_effect,
                    "multi_site_argmax_success_rate": _as_float(
                        multi, "expected_argmax_success_rate"
                    ),
                    "multi_site_leak_rate": _as_float(multi, "off_policy_leak_rate"),
                    "final_token_only_n": _as_int(final_only, "n") if final_only else 0,
                    "final_token_only_budget_effect": final_effect,
                    "final_token_only_argmax_success_rate": (
                        _as_float(final_only, "expected_argmax_success_rate")
                        if final_only
                        else 0.0
                    ),
                    "final_token_only_leak_rate": (
                        _as_float(final_only, "off_policy_leak_rate") if final_only else 0.0
                    ),
                    "wrong_channel_final_budget_effect": wrong_effect,
                    "wrong_channel_final_argmax_success_rate": (
                        _as_float(wrong, "expected_argmax_success_rate") if wrong else 0.0
                    ),
                    "multi_minus_final_token_only": multi_effect - final_effect,
                    "multi_minus_wrong_channel_final": multi_effect - wrong_effect,
                    "interpretation": (
                        "multi_site_exceeds_final_token_only_but_wrong_channel_remains_active"
                        if final_only and multi_effect > final_effect and wrong_effect > 1.0
                        else "decomposition_incomplete_or_noisy"
                    ),
                }
            )
    return out


def _decision(
    args: argparse.Namespace,
    best_gate: dict[str, Any],
    decomposition: list[dict[str, Any]],
) -> dict[str, Any]:
    n_targeted_effect_rows = _effect_count(args.targeted_run_dirs)
    n_decomposition_effect_rows = len(_read_csv(Path(args.decomposition_run_dir) / "stage14_intervention_effects.csv"))
    n_passed_gate_rows = _gate_count(args.targeted_run_dirs, "all_required_gates_passed")
    all_except_mismatch = bool(
        best_gate
        and best_gate["coverage_gate_passed"]
        and best_gate["budget_gate_passed"]
        and best_gate["argmax_gate_passed"]
        and best_gate["leak_gate_passed"]
        and best_gate["synergy_gate_passed"]
        and not best_gate["mismatched_policy_gate_passed"]
    )
    final_shortcut_active = any(
        row["wrong_channel_final_budget_effect"] > 1.0
        or row["final_token_only_budget_effect"] > 1.0
        for row in decomposition
    )
    if n_passed_gate_rows > 0:
        decision = "stage14_targeted_causal_candidate"
        readiness = "targeted_real_intervention_candidate"
        paper_action = "promote_only_the_named_cell_layer_after_full_protocol_replication"
    elif all_except_mismatch and final_shortcut_active:
        decision = "stage14_targeted_not_promoted_final_token_shortcut"
        readiness = "validated_real_intervention_negative_control_blocked"
        paper_action = "use_as_failure_diagnosis_and_design_residualized_multisite_gate"
    else:
        decision = "stage14_targeted_not_promoted"
        readiness = "validated_real_intervention_outputs"
        paper_action = "keep_internal_causal_claim_blocked"
    return {
        "decision": decision,
        "readiness": readiness,
        "targeted_run_dirs": args.targeted_run_dirs,
        "decomposition_run_dir": args.decomposition_run_dir,
        "n_targeted_effect_rows": n_targeted_effect_rows,
        "n_decomposition_effect_rows": n_decomposition_effect_rows,
        "n_total_real_effect_rows": n_targeted_effect_rows + n_decomposition_effect_rows,
        "n_passed_gate_rows": n_passed_gate_rows,
        "best_targeted_signal": best_gate,
        "decomposition": decomposition,
        "paper_action": paper_action,
        "allowed_now": (
            "Stage-14 now has coverage-valid real evidence for the named cell/layers; "
            "the strongest multi-site signal is a mechanism diagnostic, not a promoted causal claim."
        ),
        "forbidden_now": (
            "Do not claim policy-channel mediation or multi-site controller causality while "
            "wrong-channel/final-token controls remain active."
        ),
        "next_action": (
            "Design Stage-15 as a residualized multi-site controller gate that beats "
            "same-source final-token-only and wrong-channel final-token controls, or demote "
            "the mechanism section to a structured shortcut diagnosis."
        ),
    }


def _matrix_rows(decision: dict[str, Any], decomposition: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best = decision.get("best_targeted_signal", {})
    rows = [
        {
            "surface": "targeted_real_expansion",
            "status": decision["decision"],
            "evidence_tier": decision["readiness"],
            "key_number": decision["n_targeted_effect_rows"],
            "allowed_claim": "Coverage-valid Stage-14 rows were run for the named role-object other-agent cell at layers -8 and -4.",
            "blocked_claim": "Targeted rows prove policy-channel mediation.",
            "next_action": decision["next_action"],
        },
        {
            "surface": "best_multisite_gate",
            "status": "blocked_by_mismatched_policy_gate"
            if best and not best.get("all_required_gates_passed")
            else "missing_or_passed",
            "evidence_tier": "real_intervention_output",
            "key_number": best.get("expected_argmax_success_rate", "NA"),
            "allowed_claim": (
                f"Best multi-site row: layer {best.get('layer', 'NA')}, n={best.get('n', 'NA')}, "
                f"budget={best.get('mean_signed_budget_effect', 'NA')}, "
                f"argmax={best.get('expected_argmax_success_rate', 'NA')}, "
                f"leak={best.get('off_policy_leak_rate', 'NA')}."
            ),
            "blocked_claim": "Passing budget/argmax/leak/synergy without mismatched-policy control is a causal mechanism.",
            "next_action": "Residualize or remove the final-token shortcut and rerun matched controls.",
        },
    ]
    for row in decomposition:
        rows.append(
            {
                "surface": f"final_token_decomposition_layer_{row['layer']}",
                "status": row["interpretation"],
                "evidence_tier": "real_intervention_output",
                "key_number": row["multi_minus_final_token_only"],
                "allowed_claim": (
                    "Final-token-only decomposition quantifies how much of the multi-site "
                    "effect survives after isolating the direct readout patch."
                ),
                "blocked_claim": "A large multi-site effect is selective policy mediation without final-token-only controls.",
                "next_action": "Require multi-site to beat final-token-only and wrong-channel final-token controls before promotion.",
            }
        )
    return rows


def _markdown(decision: dict[str, Any], matrix: list[dict[str, Any]]) -> str:
    best = decision.get("best_targeted_signal", {})
    lines = [
        "# Stage-14 Targeted Expansion Audit",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Targeted real effect rows: `{decision['n_targeted_effect_rows']}`",
        f"- Decomposition real effect rows: `{decision['n_decomposition_effect_rows']}`",
        f"- Total new real effect rows: `{decision['n_total_real_effect_rows']}`",
        f"- Passed targeted gate rows: `{decision['n_passed_gate_rows']}`",
        "",
        "## Best Targeted Signal",
        "",
        f"- Cell: `{best.get('candidate_cell_id', 'NA')}`",
        f"- Layer: `{best.get('layer', 'NA')}`",
        f"- Arm: `{best.get('arm', 'NA')}`",
        f"- n: `{best.get('n', 'NA')}`",
        f"- Mean signed budget effect: `{best.get('mean_signed_budget_effect', 'NA')}`",
        f"- Expected argmax success rate: `{best.get('expected_argmax_success_rate', 'NA')}`",
        f"- Off-policy leak rate: `{best.get('off_policy_leak_rate', 'NA')}`",
        f"- Wrong-control budget: `{best.get('max_wrong_control_budget', 'NA')}`",
        f"- Wrong-control argmax: `{best.get('max_wrong_control_argmax', 'NA')}`",
        "",
        "## Matrix",
        "",
        "| surface | status | tier | key number | allowed | blocked | next |",
        "| --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for row in matrix:
        lines.append(
            "| {surface} | {status} | {evidence_tier} | {key_number} | {allowed_claim} | "
            "{blocked_claim} | {next_action} |".format(**row)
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
            "## Next Mechanism Object",
            "",
            decision["next_action"],
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Stage-14 coverage-valid targeted expansion.")
    parser.add_argument(
        "--targeted-run-dirs",
        nargs="+",
        default=[
            "runs/stage14_flip_budget_intervention_targeted_role1024_layer8_20260710",
            "runs/stage14_flip_budget_intervention_targeted_role1024_layer4_20260710",
        ],
    )
    parser.add_argument(
        "--decomposition-run-dir",
        default="runs/stage14_final_token_decomposition_role1024_layers8_4_20260710",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decomposition = _decomposition_rows(args)
    best = _best_gate(args.targeted_run_dirs)
    decision = _decision(args, best, decomposition)
    matrix = _matrix_rows(decision, decomposition)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage14_targeted_expansion_matrix.csv", matrix)
    _write_json(output_dir / "stage14_targeted_expansion_decision.json", decision)
    _write_text(output_dir / "stage14_targeted_expansion_audit.md", _markdown(decision, matrix))
    print(f"wrote Stage-14 targeted expansion audit to {output_dir}")


if __name__ == "__main__":
    main()
