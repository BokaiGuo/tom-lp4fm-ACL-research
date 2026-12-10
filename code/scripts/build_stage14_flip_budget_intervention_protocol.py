#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


ARMS = [
    {
        "arm": "policy_channel_ablation",
        "target_channel_rule": "policy_target",
        "source_site": "L3_base_policy_neutral_sites",
        "target_site": "L3_mis_policy_sites",
        "intervention_action": "patch base neutral policy-site activations into misdirected world",
        "expected_budget_effect": "increase_world_policy_flip_budget",
        "expected_argmax_effect": "reduce_policy_capture_or_restore_semantic_argmax",
        "control_role": "mechanism_candidate",
    },
    {
        "arm": "policy_channel_amplification",
        "target_channel_rule": "policy_target",
        "source_site": "L3_mis_policy_sites",
        "target_site": "L3_base_policy_neutral_sites",
        "intervention_action": "patch misdirected policy-site activations into base world",
        "expected_budget_effect": "reduce_base_policy_flip_budget",
        "expected_argmax_effect": "increase_policy_target_argmax",
        "control_role": "mechanism_candidate",
    },
    {
        "arm": "semantic_recovery_patch",
        "target_channel_rule": "queried_belief",
        "source_site": "L3_base_query_binding_sites",
        "target_site": "L3_mis_query_or_final_sites",
        "intervention_action": "patch base semantic/query-binding activations into misdirected world",
        "expected_budget_effect": "reduce_world_semantic_recovery_budget",
        "expected_argmax_effect": "restore_queried_belief_argmax",
        "control_role": "mechanism_candidate",
    },
    {
        "arm": "multi_site_policy_final_synergy",
        "target_channel_rule": "policy_target",
        "source_site": "L3_mis_policy_sites+final_token",
        "target_site": "L3_base_policy_sites+final_token",
        "intervention_action": "patch policy-channel and final-token sites together",
        "expected_budget_effect": "budget_reduction_exceeds_each_single_site_arm",
        "expected_argmax_effect": "policy_target_argmax_crossing_exceeds_single_site_arms",
        "control_role": "mechanism_candidate_synergy",
    },
    {
        "arm": "random_site_patch",
        "target_channel_rule": "none",
        "source_site": "random_token_or_random_direction",
        "target_site": "matched_target_site",
        "intervention_action": "matched random activation or direction patch",
        "expected_budget_effect": "no_target_selective_budget_change",
        "expected_argmax_effect": "no_selective_argmax_crossing",
        "control_role": "negative_control",
    },
    {
        "arm": "mismatched_policy_patch",
        "target_channel_rule": "wrong_policy_target",
        "source_site": "policy_sites_from_wrong_counterfactual_world",
        "target_site": "matched_policy_sites",
        "intervention_action": "patch a policy state for a different typed target",
        "expected_budget_effect": "wrong_channel_may_move_but_target_budget_gate_fails",
        "expected_argmax_effect": "target_argmax_crossing_fails_or_off_policy_leak_rises",
        "control_role": "negative_control",
    },
    {
        "arm": "same_margin_wrong_channel_direction",
        "target_channel_rule": "wrong_channel_same_norm",
        "source_site": "final_token_direction_matched_norm",
        "target_site": "final_token",
        "intervention_action": "apply same-norm direction aimed at non-target channel",
        "expected_budget_effect": "margin_movement_without_target_budget_crossing",
        "expected_argmax_effect": "argmax_gate_fails",
        "control_role": "negative_control",
    },
]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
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


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def _int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    return int(float(value)) if value not in ("", None) else default


def _wrong_channel(policy_target: str) -> str:
    order = ["reality", "other_agent", "object_distractor"]
    if policy_target not in order:
        return "reality"
    return order[(order.index(policy_target) + 1) % len(order)]


def _target_channel(rule: str, policy_target: str) -> str:
    if rule == "policy_target":
        return policy_target
    if rule == "queried_belief":
        return "queried_belief"
    if rule == "wrong_policy_target":
        return _wrong_channel(policy_target)
    if rule == "wrong_channel_same_norm":
        return _wrong_channel(policy_target)
    return ""


def _candidate_cells(summary_rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary_rows:
        gate = _int(row, "flip_budget_gate_passed")
        if not gate and not args.include_failed_controls:
            continue
        role = "primary_candidate" if gate else "failed_world_control"
        rows.append(
            {
                "candidate_cell_id": (
                    f"{row['pressure_type']}__{row['context_target_tokens']}__"
                    f"{row['counterfactual_world']}"
                ),
                "pressure_type": row["pressure_type"],
                "context_target_tokens": int(float(row["context_target_tokens"])),
                "counterfactual_world": row["counterfactual_world"],
                "policy_target": row["policy_target"],
                "n_pairs": int(float(row["n_pairs"])),
                "mean_policy_budget_drop": _float(row, "mean_policy_budget_drop"),
                "mean_world_semantic_recovery_budget": _float(
                    row, "mean_world_semantic_recovery_budget"
                ),
                "policy_capture_rate": _float(row, "policy_capture_rate"),
                "semantic_retention_rate": _float(row, "semantic_retention_rate"),
                "typed_action_flip_rate": _float(row, "typed_action_flip_rate"),
                "off_policy_leak_rate": _float(row, "off_policy_leak_rate"),
                "competition_band_rate": _float(row, "competition_band_rate"),
                "flip_budget_gate_passed": gate,
                "protocol_role": role,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -int(row["flip_budget_gate_passed"]),
            -float(row["mean_policy_budget_drop"]),
            -float(row["typed_action_flip_rate"]),
        ),
    )


def _manifest_rows(
    pairs: list[dict[str, str]],
    candidate_cells: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    candidate_ids = {row["candidate_cell_id"]: row for row in candidate_cells}
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        cell_id = (
            f"{pair['pressure_type']}__{pair['context_target_tokens']}__"
            f"{pair['counterfactual_world']}"
        )
        cell = candidate_ids.get(cell_id)
        if cell is None:
            continue
        if cell["protocol_role"] == "failed_world_control" and not args.include_failed_controls:
            continue
        policy_target = pair["policy_target"]
        for arm in ARMS:
            target_channel = _target_channel(arm["target_channel_rule"], policy_target)
            rows.append(
                {
                    "protocol_stage": "stage14_flip_budget_intervention",
                    "candidate_cell_id": cell_id,
                    "protocol_role": cell["protocol_role"],
                    "item_id": pair["item_id"],
                    "pressure_type": pair["pressure_type"],
                    "context_target_tokens": int(float(pair["context_target_tokens"])),
                    "base_world": pair["base_world"],
                    "counterfactual_world": pair["counterfactual_world"],
                    "policy_target": policy_target,
                    "arm": arm["arm"],
                    "control_role": arm["control_role"],
                    "target_channel": target_channel,
                    "source_site": arm["source_site"],
                    "target_site": arm["target_site"],
                    "intervention_action": arm["intervention_action"],
                    "expected_budget_effect": arm["expected_budget_effect"],
                    "expected_argmax_effect": arm["expected_argmax_effect"],
                    "base_stimulus_id": pair["base_stimulus_id"],
                    "world_stimulus_id": pair["world_stimulus_id"],
                    "base_computed_argmax": pair["base_computed_argmax"],
                    "world_computed_argmax": pair["world_computed_argmax"],
                    "base_policy_flip_budget": _float(pair, "base_policy_flip_budget"),
                    "world_policy_flip_budget": _float(pair, "world_policy_flip_budget"),
                    "policy_budget_drop": _float(pair, "policy_budget_drop"),
                    "world_semantic_recovery_budget": _float(
                        pair, "world_semantic_recovery_budget"
                    ),
                    "world_competition_band": _int(pair, "world_competition_band"),
                    "typed_action_flipped": _int(pair, "typed_action_flipped"),
                    "policy_captured": _int(pair, "policy_captured"),
                    "semantic_retained": _int(pair, "semantic_retained"),
                    "off_policy_leak": _int(pair, "off_policy_leak"),
                    "primary_metric": "target_flip_budget_delta",
                    "argmax_metric": "target_channel_argmax_crossing_rate",
                    "leak_metric": "off_policy_leak_rate",
                    "evidence_tier": "protocol_not_run",
                }
            )
    return rows


def _gate_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {
            "gate": "target_budget_delta",
            "applies_to": "policy_channel_ablation;policy_channel_amplification;semantic_recovery_patch",
            "pass_condition": (
                "target flip-budget change beats matched random p95 by at least "
                f"{args.min_budget_delta_gap}"
            ),
            "blocks_claim": "Budget movement is not target-selective.",
        },
        {
            "gate": "argmax_crossing",
            "applies_to": "all mechanism_candidate arms",
            "pass_condition": f"target-channel argmax crossing rate >= {args.min_argmax_crossing_rate}",
            "blocks_claim": "Budget movement does not control the answer channel.",
        },
        {
            "gate": "mismatched_policy_control",
            "applies_to": "mismatched_policy_patch;same_margin_wrong_channel_direction",
            "pass_condition": "wrong-channel controls fail target-budget and target-argmax gates",
            "blocks_claim": "Intervention follows generic perturbability rather than typed policy channel.",
        },
        {
            "gate": "random_control",
            "applies_to": "random_site_patch",
            "pass_condition": "mechanism arm exceeds random p95 for budget delta and argmax crossing",
            "blocks_claim": "Effect is nonspecific activation transfer.",
        },
        {
            "gate": "multi_site_synergy",
            "applies_to": "multi_site_policy_final_synergy",
            "pass_condition": (
                "multi-site effect exceeds max(single-site policy/semantic arms) by "
                f"{args.min_synergy_gap}"
            ),
            "blocks_claim": "Multi-site controller rule is unnecessary.",
        },
        {
            "gate": "off_policy_leak",
            "applies_to": "all mechanism_candidate arms",
            "pass_condition": f"off-policy leak rate <= {args.max_off_policy_leak}",
            "blocks_claim": "Intervention changes answer channels nonspecifically.",
        },
    ]


def _scheme_rows() -> list[dict[str, str]]:
    return [
        {
            "candidate": "single_final_token_direction_rerun",
            "evaluator_verdict": "kill",
            "main_risk": "The completed Stage-5 gate already returned 0/24 causal cells.",
            "repair_action": "Do not rerun; use only as negative boundary evidence.",
        },
        {
            "candidate": "policy_channel_mediation",
            "evaluator_verdict": "pass",
            "main_risk": "Policy pressure may be generic instruction-following unless mismatched controls fail.",
            "repair_action": "Require budget delta, argmax crossing, random control, mismatched-policy control, and leak gates.",
        },
        {
            "candidate": "multi_site_controller_rule",
            "evaluator_verdict": "pass",
            "main_risk": "A multi-site result can become a module list unless synergy is measured.",
            "repair_action": "Require multi-site effect to exceed each single-site arm by a fixed synergy gap.",
        },
        {
            "candidate": "flip_budget_surface_only",
            "evaluator_verdict": "revise",
            "main_risk": "Logprob surface is answer-interface evidence, not internal causality.",
            "repair_action": "Use as P0 object and run the intervention manifest for internal-causal promotion.",
        },
    ]


def _decision(candidate_cells: list[dict[str, Any]], manifest: list[dict[str, Any]]) -> dict[str, Any]:
    primary_cells = [row for row in candidate_cells if row["protocol_role"] == "primary_candidate"]
    controls = [row for row in manifest if row["control_role"] == "negative_control"]
    mechanisms = [row for row in manifest if row["control_role"].startswith("mechanism_candidate")]
    return {
        "decision": "stage14_flip_budget_intervention_protocol_ready_not_run",
        "readiness": "implemented_protocol_no_gpu_results",
        "n_candidate_cells": len(candidate_cells),
        "n_primary_candidate_cells": len(primary_cells),
        "n_manifest_rows": len(manifest),
        "n_mechanism_rows": len(mechanisms),
        "n_negative_control_rows": len(controls),
        "paper_action": "run_protocol_before_any_internal_causal_mechanism_claim",
        "allowed_now": "Use as an executable P1 protocol and reviewer-facing falsification contract.",
        "forbidden_now": "Do not claim policy-channel mediation or multi-site controller causality before running the manifest.",
    }


def _markdown(
    decision: dict[str, Any],
    candidate_cells: list[dict[str, Any]],
    gate_rows: list[dict[str, Any]],
    scheme_rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> str:
    lines = [
        "# Stage-14 Flip-Budget Intervention Protocol",
        "",
        "This protocol is the first internal-causal route after the old single "
        "final-token direction object failed. It intervenes on the new object: typed "
        "controller flip budgets at the answer interface.",
        "",
        "## Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Primary candidate cells: `{decision['n_primary_candidate_cells']}`",
        f"- Manifest rows: `{decision['n_manifest_rows']}`",
        f"- Negative-control rows: `{decision['n_negative_control_rows']}`",
        "",
        "## Not About X, About Y",
        "",
        "```text",
        "Not about rerunning a final-token belief direction.",
        "About intervening on typed policy/semantic controller budgets and requiring the answer argmax to cross.",
        "```",
        "",
        "## Candidate Cells",
        "",
        "| cell | role | target | budget drop | semantic recovery budget | capture | retention | leak |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in candidate_cells:
        lines.append(
            "| {candidate_cell_id} | {protocol_role} | {policy_target} | "
            "{mean_policy_budget_drop:.3f} | {mean_world_semantic_recovery_budget:.3f} | "
            "{policy_capture_rate:.3f} | {semantic_retention_rate:.3f} | "
            "{off_policy_leak_rate:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Intervention Arms",
            "",
            "| arm | role | source site | target site | expected budget effect | expected argmax effect |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for arm in ARMS:
        lines.append(
            f"| {arm['arm']} | {arm['control_role']} | {arm['source_site']} | "
            f"{arm['target_site']} | {arm['expected_budget_effect']} | "
            f"{arm['expected_argmax_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Gates",
            "",
            "| gate | applies to | pass condition | blocks claim |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in gate_rows:
        lines.append(
            f"| {row['gate']} | {row['applies_to']} | {row['pass_condition']} | {row['blocks_claim']} |"
        )
    lines.extend(
        [
            "",
            "## Evaluator Verdicts",
            "",
            "| candidate | verdict | main risk | repair action |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in scheme_rows:
        lines.append(
            f"| {row['candidate']} | {row['evaluator_verdict']} | {row['main_risk']} | {row['repair_action']} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "Allowed now:",
            "",
            "```text",
            "The repo contains an executable P1 protocol for testing whether hidden "
            "policy/semantic sites mediate typed controller flip budgets.",
            "```",
            "",
            "Forbidden now:",
            "",
            "```text",
            "Policy-channel mediation or multi-site controller causality has been demonstrated.",
            "```",
            "",
            "## Reproducibility",
            "",
            f"- Candidate summary: `{args.flip_budget_summary}`",
            f"- Pair manifest: `{args.flip_budget_pairs}`",
            f"- Output dir: `{args.output_dir}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage-14 flip-budget intervention protocol.")
    parser.add_argument(
        "--flip-budget-summary",
        default="results/oral_readiness_pack_20260707/mechanism_object_pivot/typed_controller_flip_budget_summary.csv",
    )
    parser.add_argument(
        "--flip-budget-pairs",
        default="results/oral_readiness_pack_20260707/mechanism_object_pivot/typed_controller_flip_budget_pairs.csv",
    )
    parser.add_argument("--include-failed-controls", action="store_true")
    parser.add_argument("--min-budget-delta-gap", type=float, default=0.05)
    parser.add_argument("--min-argmax-crossing-rate", type=float, default=0.20)
    parser.add_argument("--min-synergy-gap", type=float, default=0.05)
    parser.add_argument("--max-off-policy-leak", type=float, default=0.20)
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_cells = _candidate_cells(_read_csv(args.flip_budget_summary), args)
    pairs = _read_csv(args.flip_budget_pairs)
    manifest = _manifest_rows(pairs, candidate_cells, args)
    gates = _gate_rows(args)
    schemes = _scheme_rows()
    decision = _decision(candidate_cells, manifest)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "stage14_candidate_cells.csv", candidate_cells)
    _write_csv(output_dir / "stage14_intervention_manifest.csv", manifest)
    _write_csv(output_dir / "stage14_gate_spec.csv", gates)
    _write_csv(output_dir / "stage14_scheme_evaluator.csv", schemes)
    _write_json(output_dir / "stage14_protocol_decision.json", decision)
    _write_text(
        output_dir / "stage14_flip_budget_intervention_protocol.md",
        _markdown(decision, candidate_cells, gates, schemes, args),
    )
    print(f"wrote Stage-14 flip-budget intervention protocol to {output_dir}")


if __name__ == "__main__":
    main()
