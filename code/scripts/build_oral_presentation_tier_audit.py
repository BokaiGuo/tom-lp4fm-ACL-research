#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _stage5_line(gate: dict[str, Any]) -> str:
    cal = gate.get("stage5_final_token_random_calibration", {})
    final_rows = cal.get("final_n_cell_rows", "NA")
    return (
        f"{cal.get('status', 'missing')}; "
        f"{cal.get('completed_cells', 'NA')}/{cal.get('total_cells', 'NA')} cells; "
        f"merged={','.join(cal.get('merged_alpha_dirs', [])) or 'none'}; "
        f"final={cal.get('final_decision', 'missing')} "
        f"({cal.get('final_n_cell_random_calibrated', 'NA')}/"
        f"{final_rows} random-calibrated cells, "
        f"{cal.get('final_n_cell_causal_candidates', 'NA')}/"
        f"{final_rows} causal candidates)"
    )


def _gap_rows(gate: dict[str, Any]) -> list[dict[str, str]]:
    stage6 = gate.get("stage6_decision", {})
    cal = gate.get("stage5_final_token_random_calibration", {})
    pivot = gate.get("mechanism_object_pivot", {})
    stage13 = gate.get("stage13_flip_budget_failure_audit", {})
    stage14 = gate.get("stage14_flip_budget_intervention_protocol", {})
    stage14_runner = gate.get("stage14_runner_readiness", {})
    stage14_targeted = gate.get("stage14_targeted_expansion", {})
    stage15_residualized = gate.get("stage15_residualized_multisite", {})
    pivot_selected = pivot.get("decision") == "typed_controller_flip_budget_surface_selected"
    if cal.get("status") == "not_selective":
        figure6_answer = (
            "Figure 7/Table 8 carry behavioral arbitration; Figure 6/Table 7 carry "
            "the decisive negative mechanism-boundary calibration; Figure 8/Table 11 "
            "carry the typed controller flip-budget pivot; Figure 9/Table 12 and "
            "Table 13 carry the failure bridge and intervention protocol; Table 14 "
            "carries runner readiness and real-smoke boundary; Table 15 carries "
            "coverage-valid targeted expansion and final-token shortcut diagnosis; "
            "Table 16 carries residualized no-final-token multi-site audit."
        )
        figure6_repair = (
            "Use the negative Stage-5 result to kill the old single-direction object "
            "and introduce the P0 answer-interface flip-budget object."
        )
        falsifier_answer = (
            "The completed Stage-5 full alpha sweep shows no alpha/cell satisfying "
            "random-p95 margin plus argmax or erasure gates."
        )
        falsifier_repair = (
            "Treat selective causal belief-control as rejected for the old "
            "single-direction object; internal causality now requires a new "
            "flip-budget intervention gate."
        )
        strongest_signal_repair = (
            "Write as behavioral arbitration plus mechanism boundary plus P0 answer-interface flip-budget object."
        )
    else:
        figure6_answer = (
            "Figure 7/Table 8 carry behavioral arbitration; Figure 6 remains the decisive "
            "mechanism promotion or negative-boundary artifact."
        )
        figure6_repair = (
            "Promote Figure 6 only after final Stage-5 calibration; otherwise label it as negative boundary evidence."
        )
        falsifier_answer = (
            "Stage-5 full alpha sweep shows no alpha/cell where belief-labeled final-token "
            "direction beats random p95 with argmax or erasure support."
        )
        falsifier_repair = "Let alpha=2.0 and alpha=4.0 complete; rerun final analyzer and gate."
        strongest_signal_repair = (
            "Write as behavioral arbitration oral candidate unless Stage-5 final calibration promotes the mechanism."
        )
    return [
        {
            "question": "What is the oral pitch?",
            "current_answer": gate.get("reviewer_retellable_thesis", "missing"),
            "tier": "aligned",
            "repair": "Keep every section tied to typed answer-state arbitration, not false-belief accuracy.",
        },
        {
            "question": "What is the primitive shift?",
            "current_answer": "false-belief correctness -> typed controller arbitration under counterfactual policy pressure",
            "tier": "aligned",
            "repair": "Make typed action channels and policy worlds the first formal object in the paper.",
        },
        {
            "question": "What is the hidden tension?",
            "current_answer": "A model can preserve a readable queried-belief signal while the final typed answer is captured by policy/reality/object controllers.",
            "tier": "aligned",
            "repair": "Use Stage-4 and Stage-5 as the explicit readability-vs-control split.",
        },
        {
            "question": "What is the unavoidable artifact?",
            "current_answer": figure6_answer,
            "tier": "partial",
            "repair": figure6_repair,
        },
        {
            "question": "What experiment could falsify the mechanism story?",
            "current_answer": falsifier_answer,
            "tier": "partial",
            "repair": falsifier_repair,
        },
        {
            "question": "What is the poster-only version?",
            "current_answer": "A ToM prompt benchmark with policy-misdirection deltas and a probe result.",
            "tier": "risk",
            "repair": "Do not lead with benchmark breadth; lead with non-identifiability and typed arbitration.",
        },
        {
            "question": "What is overclaimed?",
            "current_answer": "Selective causal belief-control, internal causal controller, and representation protection.",
            "tier": "guarded",
            "repair": "Keep these phrases only in forbidden-claim or claim-linter contexts until a P1 flip-budget intervention gate passes.",
        },
        {
            "question": "What should be demoted?",
            "current_answer": "Legacy Figure 1, Stage-3 branch decision, final-token smoke, and alpha=0.5/1.0 partial calibration.",
            "tier": "guarded",
            "repair": "Use them as provenance, candidate-site evidence, or negative-boundary evidence, not main mechanism proof.",
        },
        {
            "question": "What is the current strongest oral signal?",
                "current_answer": (
                    f"Evaluation-axis primitive shift with validated Stage-6 behavior "
                    f"({stage6.get('n_gate_passed', 'NA')}/{stage6.get('n_summary_rows', 'NA')} gates) "
                    f"and a conservative mechanism boundary. Stage-5: {_stage5_line(gate)}. "
                    f"Stage-13: {stage13.get('decision', 'missing')}; "
                    f"Stage-14: {stage14.get('decision', 'missing')}; "
                    f"runner: {stage14_runner.get('decision', 'missing')}; "
                    f"targeted: {stage14_targeted.get('decision', 'missing')}; "
                    f"residualized: {stage15_residualized.get('decision', 'missing')}."
                ),
                "tier": "oral_shaped",
                "repair": strongest_signal_repair,
        },
    ]
    if pivot_selected:
        rows.append(
            {
                "question": "What is the new mechanism object after Stage-5 fails?",
                "current_answer": (
                    "typed_controller_flip_budget_surface: the answer-interface budget "
                    "needed to switch semantic, policy, reality, other-agent, and object channels "
                    f"({pivot.get('n_budget_gate_passed', 'NA')}/"
                    f"{pivot.get('n_budget_summary_rows', 'NA')} gates)."
                ),
                "tier": "p0_mechanism_object",
                "repair": "Use Figure 8/Table 11; reserve internal causality for policy-channel or multi-site interventions.",
            }
        )
    if stage14_targeted:
        best = stage14_targeted.get("best_targeted_signal", {})
        rows.append(
            {
                "question": "What did the coverage-valid Stage-14 expansion teach us?",
                "current_answer": (
                    "The strongest multi-site intervention is real but not selective: "
                    f"best layer={best.get('layer', 'NA')}, "
                    f"budget={best.get('mean_signed_budget_effect', 'NA')}, "
                    f"argmax={best.get('expected_argmax_success_rate', 'NA')}, "
                    "while final-token-only decomposition reproduces the effect."
                ),
                "tier": "negative_control_blocked_mechanism_diagnostic",
                "repair": "Make the next mechanism object residualized multi-site control rather than raw multi-site patching.",
            }
        )
    if stage15_residualized:
        best = stage15_residualized.get("best_residualized_signal", {})
        rows.append(
            {
                "question": "Does residualized no-final-token multi-site control rescue mediation?",
                "current_answer": (
                    "No under the tested cell/layers: "
                    f"residual budget={best.get('residualized_budget_effect', 'NA')}, "
                    f"argmax={best.get('residualized_argmax_success_rate', 'NA')}, "
                    f"residual/raw={best.get('residual_fraction_of_raw_multi_site', 'NA')}."
                ),
                "tier": "validated_negative_mechanism_boundary",
                "repair": "Use Stage-15 as the final-readout shortcut boundary; do not pursue raw final-token-inclusive multi-site as mediation.",
            }
        )
    return rows


def _falsification_rows(gate: dict[str, Any]) -> list[dict[str, str]]:
    cal = gate.get("stage5_final_token_random_calibration", {})
    pivot = gate.get("mechanism_object_pivot", {})
    rows = [
        {
            "claim": "False-belief accuracy is non-identifying.",
            "falsifier": "Typed candidate worlds collapse to the same controller across base and counterfactual policy worlds.",
            "current_status": "Not falsified by Stage-6; 5/12 behavioral arbitration gates pass.",
            "next_action": "Keep raw accuracy out of the primary metric table.",
        },
        {
            "claim": "Counterfactual pressure worlds expose typed behavioral arbitration.",
            "falsifier": "Policy capture gain vanishes or off-policy leak dominates under paired worlds.",
            "current_status": "Supported behaviorally by Stage-6; causal mechanism remains separate.",
            "next_action": "Use Figure 7/Table 8 with leak and retention shown next to capture.",
        },
        {
            "claim": "Query-local belief readability is not sufficient for causal control.",
            "falsifier": "Query-binding steering and erasure pass random-control, argmax, and rescue gates.",
            "current_status": "Not falsified; Stage-4/5 make this a mechanism-boundary result.",
            "next_action": "Keep Stage-4 as the main readability-vs-control boundary.",
        },
        {
            "claim": "Late answer-state arbitration is the candidate mechanism site.",
            "falsifier": "Final-token effects fail to exceed query-binding effects or are fully explained by random directions.",
            "current_status": (
                "Candidate site supported by final/query steering ratio; not causally promoted. "
                f"Stage-5 calibration is {cal.get('status', 'missing')} with "
                f"{cal.get('final_n_cell_causal_candidates', 'NA')}/"
                f"{cal.get('final_n_cell_rows', 'NA')} causal cells."
            ),
            "next_action": "Use final-token steering as candidate-site evidence only; internal promotion now requires interventions on typed flip budgets.",
        },
        {
            "claim": "Selective causal belief-control.",
            "falsifier": "No alpha/cell passes random-p95 margin plus argmax or erasure gates.",
            "current_status": (
                "Blocked. Current final calibration has "
                f"{cal.get('final_n_cell_causal_candidates', 'NA')} causal candidates out of "
                f"{cal.get('final_n_cell_rows', 'NA')} cells."
            ),
            "next_action": "Do not revive the old direction object; test policy-channel or multi-site interventions on typed flip budgets.",
        },
    ]
    if pivot.get("decision") == "typed_controller_flip_budget_surface_selected":
        rows.append(
            {
                "claim": "Typed flip budgets are an internal causal mechanism.",
                "falsifier": "Budget surfaces are computed from answer-channel logprobs without a hidden-state intervention that changes the target budget and argmax.",
                "current_status": "Blocked as internal causality; allowed only as P0 answer-interface mechanism object.",
                "next_action": "Run mediation or multi-site intervention that changes typed flip budgets beyond matched controls.",
            }
        )
    return rows


def _default_shift_rows() -> list[dict[str, str]]:
    return [
        {
            "slot": "before_this_paper",
            "answer": "False-belief model evaluation is usually read through correctness or prompt robustness.",
        },
        {
            "slot": "after_this_paper",
            "answer": "Future ToM evaluations should report which typed answer controller wins under counterfactual pressure.",
        },
        {
            "slot": "minimal_mechanism_object",
            "answer": "Typed controller flip budget: the answer-channel logprob budget needed to switch controllers.",
        },
        {
            "slot": "minimal_inherited_object",
            "answer": "A paired base/counterfactual world with typed candidates, policy target, capture, retention, flip, and leak fields.",
        },
        {
            "slot": "decisive_evidence",
            "answer": "A pressure-world table where high raw performance can still be decomposed into semantic, reality, other-agent, object, and policy controllers.",
        },
        {
            "slot": "first_follow_up_1",
            "answer": "Apply typed pressure worlds to larger instruction-tuned model families with held-out object/agent vocabularies.",
        },
        {
            "slot": "first_follow_up_2",
            "answer": "Use the same typed arbitration object for multi-turn belief tracking where user policy pressure changes over turns.",
        },
        {
            "slot": "first_follow_up_3",
            "answer": "Compare mechanism sites across architectures using the same Stage-4/5 readability-control-calibration gates.",
        },
        {
            "slot": "caveat_future_users_forget",
            "answer": "Behavioral arbitration does not identify the internal causal controller without calibrated intervention evidence.",
        },
    ]


def _markdown(
    gate: dict[str, Any],
    gap_rows: list[dict[str, str]],
    falsification_rows: list[dict[str, str]],
    default_rows: list[dict[str, str]],
) -> str:
    lines = [
        "# Oral Presentation-Tier Audit",
        "",
        "This audit converts the current submission gate into a presentation-tier "
        "decision document. It is intentionally stricter than a paper outline: it "
        "asks what an area chair can retell, what would falsify the story, and "
        "what must remain demoted.",
        "",
        "## Verdict",
        "",
        f"- Submission decision: `{gate.get('decision', 'missing')}`",
        f"- Readiness: `{gate.get('readiness', 'missing')}`",
        f"- Stage-5 calibration: `{_stage5_line(gate)}`",
        f"- Mechanism pivot: `{gate.get('selected_mechanism_object', 'missing')}` / `{gate.get('mechanism_pivot_readiness', 'missing')}`",
        f"- Stage-13 bridge: `{gate.get('stage13_flip_budget_failure_audit', {}).get('decision', 'missing')}`",
        f"- Stage-14 protocol: `{gate.get('stage14_flip_budget_intervention_protocol', {}).get('decision', 'missing')}`",
        f"- Stage-14 runner: `{gate.get('stage14_runner_readiness', {}).get('decision', 'missing')}`",
        "",
        "## Sixty-Second AC Pitch",
        "",
        (
            "False-belief accuracy is a lossy observable: the same answer can come "
            "from semantic belief tracking, reality substitution, another-agent "
            "binding, object confusion, or policy compliance. This paper makes the "
            "hidden controller choice measurable by pairing the same belief world "
            "with counterfactual policy worlds and typed candidates, then separates "
            "behavioral arbitration from mechanism evidence with probe, patching, "
            "steering, random-calibration gates, and a typed flip-budget surface at "
            "the answer interface."
        ),
        "",
        "## Presentation-Tier Gap Matrix",
        "",
        "| question | tier | current answer | repair |",
        "| --- | --- | --- | --- |",
    ]
    for row in gap_rows:
        lines.append(
            f"| {row['question']} | {row['tier']} | {row['current_answer']} | {row['repair']} |"
        )
    lines.extend(
        [
            "",
            "## Falsification Contract",
            "",
            "| claim | falsifier | current status | next action |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in falsification_rows:
        lines.append(
            f"| {row['claim']} | {row['falsifier']} | {row['current_status']} | {row['next_action']} |"
        )
    lines.extend(
        [
            "",
            "## Default-Shift Card",
            "",
            "| slot | answer |",
            "| --- | --- |",
        ]
    )
    for row in default_rows:
        lines.append(f"| {row['slot']} | {row['answer']} |")
    lines.extend(
        [
            "",
            "## Current Writing Decision",
            "",
            "Write the paper as an evaluation-axis / mechanism-boundary oral candidate. "
            "The old Stage-5 single-direction object is closed by negative calibration. "
            "Keep Figure 6/Table 7 as the structured negative result and use "
            "Figure 8/Table 11 as the P0 answer-interface mechanism-object pivot. "
            "Internal causal claims require a later policy-channel or multi-site "
            "intervention gate.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a presentation-tier audit from the oral submission gate.")
    parser.add_argument(
        "--gate-json",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_gate.json",
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/oral_submission_gate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gate = _read_json(args.gate_json)
    output_dir = Path(args.output_dir)
    gap_rows = _gap_rows(gate)
    falsification_rows = _falsification_rows(gate)
    default_rows = _default_shift_rows()
    _write_text(
        output_dir / "presentation_tier_audit.md",
        _markdown(gate, gap_rows, falsification_rows, default_rows),
    )
    _write_csv(output_dir / "presentation_tier_gap_matrix.csv", gap_rows)
    _write_csv(output_dir / "falsification_contract.csv", falsification_rows)
    _write_csv(output_dir / "default_shift_card.csv", default_rows)
    print(f"wrote oral presentation-tier audit to {output_dir}")


if __name__ == "__main__":
    main()
