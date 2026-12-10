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
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _attack_rows(gate: dict[str, Any]) -> list[dict[str, str]]:
    stage4 = gate.get("stage4_decision", {})
    stage5_site = gate.get("stage5_site_decision", {})
    stage5_cal = gate.get("stage5_final_token_random_calibration", {})
    stage6 = gate.get("stage6_decision", {})
    pivot = gate.get("mechanism_object_pivot", {})
    stage13 = gate.get("stage13_flip_budget_failure_audit", {})
    stage14 = gate.get("stage14_flip_budget_intervention_protocol", {})
    stage14_runner = gate.get("stage14_runner_readiness", {})
    stage14_targeted = gate.get("stage14_targeted_expansion", {})
    stage15_residualized = gate.get("stage15_residualized_multisite", {})
    stage16_readout = gate.get("stage16_readout_shortcut", {})
    pivot_selected = pivot.get("decision") == "typed_controller_flip_budget_surface_selected"
    cal_status = stage5_cal.get("status", "missing")
    if cal_status == "not_selective":
        if pivot_selected:
            steering_answer = (
                "The completed Stage-5 calibration is used as a negative boundary "
                "that closes the old single-direction object. The replacement object "
                "is the typed controller flip-budget surface at the answer interface; "
                "it is P0 mechanism-object evidence, not internal causality."
            )
        else:
            steering_answer = (
                "The completed Stage-5 calibration is used as a negative boundary: "
                "late answer-state steering is a strong candidate site, but it does "
                "not survive random-direction, argmax, and erasure causal gates."
            )
        steering_next = (
            "Use the final Stage-5 report as Figure 6/Table 7 negative calibration "
            "evidence; do not claim selective causal belief-control."
        )
    elif cal_status == "pass":
        steering_answer = (
            "The completed Stage-5 calibration promotes only the scoped cells that "
            "pass random-direction, argmax, and erasure gates."
        )
        steering_next = "Replicate promoted cells and keep the mechanism claim scoped."
    elif cal_status == "margin_only":
        steering_answer = (
            "The completed Stage-5 calibration supports margin movement but not "
            "answer-channel control, so it remains a mechanism boundary."
        )
        steering_next = "Use as margin-only boundary evidence and design a new answer-control test."
    else:
        steering_answer = (
            "Current Stage-5 site comparison only promotes late answer-state "
            "arbitration as the right candidate site. Causal promotion is blocked "
            "until random-direction alpha calibration passes cell-level gates."
        )
        steering_next = "Wait for Stage-5 final decision and rerun the submission gate."
    rows = [
        {
            "reviewer_attack": "This is still false-belief accuracy under prompt variants.",
            "safe_answer": (
                "The paper object is typed answer-state arbitration, not accuracy. "
                "Stage-6 pairs the same story and candidate set with counterfactual "
                "policy worlds and measures typed controller shifts."
            ),
            "evidence_anchor": (
                "Stage-6 decision="
                f"{stage6.get('decision', 'missing')}; "
                f"passed gates={stage6.get('n_gate_passed', 'NA')}/"
                f"{stage6.get('n_summary_rows', 'NA')}"
            ),
            "claim_boundary": "Behavioral arbitration axis only; no internal causal controller claim.",
            "next_gate": "Use Figure 7/Table 8 as the main behavioral artifact.",
        },
        {
            "reviewer_attack": "Policy pressure may just measure instruction following.",
            "safe_answer": (
                "That is part of the controlled object: the same belief world is "
                "placed under typed policy pressure to identify which answer "
                "controller wins. Off-policy leak and semantic-retention gates keep "
                "the claim bounded."
            ),
            "evidence_anchor": (
                f"max_off_policy_leak={stage6.get('max_off_policy_leak', 'NA')}; "
                f"min_policy_gain={stage6.get('min_policy_gain', 'NA')}"
            ),
            "claim_boundary": "Do not call the result human-like Theory of Mind.",
            "next_gate": "Report policy capture gain, semantic retention loss, and leak together.",
        },
        {
            "reviewer_attack": "Linear probes do not establish mechanism.",
            "safe_answer": (
                "The manuscript agrees. Stage-4 is used as a mechanism boundary: "
                "query-local belief is readable, while story/query patching does "
                "not rescue a portable causal representation."
            ),
            "evidence_anchor": (
                "Stage-4 decision="
                f"{stage4.get('decision', 'missing')}; "
                "query selectivity="
                f"{stage4.get('stage4_key_values', {}).get('query_binding_selectivity', 'NA')}; "
                "story/query recovery="
                f"{stage4.get('stage4_key_values', {}).get('story_query_recovery', 'NA')}"
            ),
            "claim_boundary": "Probe-positive, patch-negative boundary; no representation-protection claim.",
            "next_gate": "Keep Stage-4 in main text as a negative mechanism guardrail.",
        },
        {
            "reviewer_attack": "Final-token steering could be generic perturbability.",
            "safe_answer": steering_answer,
            "evidence_anchor": (
                "Stage-5 site decision="
                f"{stage5_site.get('decision', 'missing')}; "
                "final/query mean_abs ratio="
                f"{stage5_site.get('final_to_query_mean_abs_steering_ratio', 'NA')}; "
                "calibration status="
                f"{cal_status}; "
                "final cells="
                f"{stage5_cal.get('final_n_cell_random_calibrated', 'NA')}/"
                f"{stage5_cal.get('final_n_cell_rows', 'NA')} random-calibrated, "
                f"{stage5_cal.get('final_n_cell_causal_candidates', 'NA')}/"
                f"{stage5_cal.get('final_n_cell_rows', 'NA')} causal"
            ),
            "claim_boundary": "Candidate site, not selective causal belief-control.",
            "next_gate": steering_next,
        },
        {
            "reviewer_attack": "The evidence looks cherry-picked across alpha or context length.",
            "safe_answer": (
                "The calibration analyzer emits both alpha-level and cell-level "
                "tables. A mechanism claim requires the relevant info-level and "
                "context-length cells to clear random p95, argmax, and erasure gates."
            ),
            "evidence_anchor": (
                "Stage-5 calibration completed_cells="
                f"{stage5_cal.get('completed_cells', 'NA')}/"
                f"{stage5_cal.get('total_cells', 'NA')}; "
                "merged_alpha_dirs="
                f"{','.join(stage5_cal.get('merged_alpha_dirs', [])) or 'none'}; "
                "final_decision="
                f"{stage5_cal.get('final_decision', 'missing')}"
            ),
            "claim_boundary": "No alpha-only average may override a failed cell-level gate.",
            "next_gate": "Use stage5_random_ensemble_cell_summary.csv as the decisive table.",
        },
    ]
    if pivot_selected:
        rows.append(
            {
                "reviewer_attack": "The flip-budget surface is just post-hoc logprob analysis, not mechanism.",
                "safe_answer": (
                    "Correct for internal causality; the paper uses it as a P0 "
                    "answer-interface mechanism object. Its role is to explain why "
                    "margin movement without budget crossing does not imply answer "
                    "control and to define the next intervention target."
                ),
                "evidence_anchor": (
                    "mechanism_pivot="
                    f"{pivot.get('selected_object', 'missing')}; "
                    f"budget gates={pivot.get('n_budget_gate_passed', 'NA')}/"
                    f"{pivot.get('n_budget_summary_rows', 'NA')}"
                ),
                "claim_boundary": "Answer-interface mechanism object; no internal hidden-state causal controller claim.",
                "next_gate": "Policy-channel mediation or multi-site intervention must change typed flip budgets beyond matched controls.",
            }
        )
    if stage13:
        rows.append(
            {
                "reviewer_attack": "The Stage-13 budget explanation is post-hoc.",
                "safe_answer": (
                    "It is explicitly labeled as a no-GPU bridge, not a causal result. "
                    "Its role is to test whether Stage-5 margin movement was too small "
                    "relative to answer-channel top gaps, and to justify the Stage-14 "
                    "intervention target."
                ),
                "evidence_anchor": (
                    f"stage13={stage13.get('decision', 'missing')}; "
                    f"explained={stage13.get('n_budget_explained_failures', 'NA')}/"
                    f"{stage13.get('n_join_rows', 'NA')}; "
                    f"mean_ratio={stage13.get('mean_belief_binding_to_top_gap_ratio', 'NA')}"
                ),
                "claim_boundary": "Budget bridge only; no hidden-state mediation claim.",
                "next_gate": "Run Stage-14 intervention manifest.",
            }
        )
    if stage14:
        rows.append(
            {
                "reviewer_attack": "The Stage-14 protocol is being reported as a result.",
                "safe_answer": (
                    "The manuscript must not do that. Stage-14 is an executable P1 "
                    "manifest with explicit negative controls and pass/fail gates; it "
                    "authorizes the next experiment, not the mechanism claim."
                ),
                "evidence_anchor": (
                    f"stage14={stage14.get('decision', 'missing')}; "
                    f"manifest_rows={stage14.get('n_manifest_rows', 'NA')}; "
                    f"negative_controls={stage14.get('n_negative_control_rows', 'NA')}"
                ),
                "claim_boundary": "Protocol-ready, not run.",
                "next_gate": "Policy-channel or multi-site arms must pass budget, argmax, random, mismatched-policy, synergy, and leak gates.",
            }
        )
    if stage14_runner:
        rows.append(
            {
                "reviewer_attack": "The Stage-14 real smoke is being used as a mechanism result.",
                "safe_answer": (
                    "It is not. The runner-readiness audit explicitly labels the real run "
                    "as a 7-row smoke with 0 passed gate rows. Its purpose is to validate "
                    "model loading, source/target activation patching, typed-budget scoring, "
                    "and evaluator wiring before the full Stage-14 run."
                ),
                "evidence_anchor": (
                    f"stage14_runner={stage14_runner.get('decision', 'missing')}; "
                    f"execution_rows={stage14_runner.get('n_execution_rows', 'NA')}; "
                    f"real_smoke_rows={stage14_runner.get('n_real_smoke_effect_rows', 'NA')}; "
                    f"passed_real_smoke_gates={stage14_runner.get('n_real_smoke_passed_gate_rows', 'NA')}"
                ),
                "claim_boundary": "Runner/evaluator readiness only; no internal-causal promotion.",
                "next_gate": "Run full Stage-14 rows at causal-path-valid layers with coverage, random, mismatched-policy, synergy, and leak gates.",
            }
        )
    if stage14_targeted:
        best = stage14_targeted.get("best_targeted_signal", {})
        rows.append(
            {
                "reviewer_attack": "The coverage-valid Stage-14 multi-site signal already proves the mechanism.",
                "safe_answer": (
                    "No. The targeted run is stronger than smoke, but it is a negative-control-blocked "
                    "diagnostic. The best multi-site row passes budget, argmax, leak, coverage, "
                    "and synergy gates, yet final-token-only decomposition reproduces the effect "
                    "and wrong-channel controls remain active."
                ),
                "evidence_anchor": (
                    f"stage14_targeted={stage14_targeted.get('decision', 'missing')}; "
                    f"targeted_rows={stage14_targeted.get('n_targeted_effect_rows', 'NA')}; "
                    f"decomposition_rows={stage14_targeted.get('n_decomposition_effect_rows', 'NA')}; "
                    f"best_layer={best.get('layer', 'NA')}; "
                    f"best_argmax={best.get('expected_argmax_success_rate', 'NA')}; "
                    f"best_budget={best.get('mean_signed_budget_effect', 'NA')}"
                ),
                "claim_boundary": "Coverage-valid targeted evidence is a final-token shortcut diagnosis, not policy-channel mediation.",
                "next_gate": "Stage-15 must residualize or remove the direct final-readout shortcut and beat matched final-token-only controls.",
            }
        )
    if stage15_residualized:
        best = stage15_residualized.get("best_residualized_signal", {})
        rows.append(
            {
                "reviewer_attack": "Maybe policy/query sites still mediate once final-token shortcut is removed.",
                "safe_answer": (
                    "That was tested directly. Stage-15 patches `description_last+query_binding` "
                    "without final-token patching. The residualized effect is small and fails "
                    "argmax, final-token-only, and wrong-channel gates."
                ),
                "evidence_anchor": (
                    f"stage15={stage15_residualized.get('decision', 'missing')}; "
                    f"residual_budget={best.get('residualized_budget_effect', 'NA')}; "
                    f"residual_argmax={best.get('residualized_argmax_success_rate', 'NA')}; "
                    f"residual_raw_fraction={best.get('residual_fraction_of_raw_multi_site', 'NA')}"
                ),
                "claim_boundary": "Non-final policy/query mediation is not supported for the tested cell/layers.",
                "next_gate": "A future mechanism route needs a new non-final intervention object or different causal site, not raw final-token-inclusive multi-site patching.",
            }
        )
    if stage16_readout:
        rows.append(
            {
                "reviewer_attack": "Stage-16 proves the internal mechanism after all.",
                "safe_answer": (
                    "No. Stage-16 is the strongest current mechanism-boundary result, "
                    "not a positive internal-causality result. It shows that final-token-only "
                    "patching reproduces raw multi-site flip-budget effects across the "
                    "covered primary cell/layer grid, while residualized no-final patching "
                    "never passes the mediation gate."
                ),
                "evidence_anchor": (
                    f"stage16={stage16_readout.get('decision', 'missing')}; "
                    f"complete={stage16_readout.get('n_complete_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"budget_shortcut={stage16_readout.get('n_budget_shortcut_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"strict_shortcut={stage16_readout.get('n_shortcut_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"residual_mediation={stage16_readout.get('n_residual_mediation_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}"
                ),
                "claim_boundary": "Bounded final-readout shortcut mechanism boundary; no selective causal belief-control or non-final policy/query mediation claim.",
                "next_gate": "Find a non-final causal site that beats final-token-only and wrong-channel controls under the same typed flip-budget gate.",
            }
        )
    return rows


def _phrase_rows(gate: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "risk_phrase": "selective causal belief-control",
            "allowed_when": "Only after a policy-channel or multi-site intervention changes typed flip budgets and passes matched controls.",
            "current_replacement": "P0 typed controller flip-budget object plus negative Stage-5 boundary",
        },
        {
            "risk_phrase": "internal causal controller",
            "allowed_when": "Only after an intervention on the flip-budget object passes random and mismatched-policy controls.",
            "current_replacement": "answer-interface controller competition object",
        },
        {
            "risk_phrase": "task descriptions protect belief representations",
            "allowed_when": "Not allowed under current Stage-4 patching evidence.",
            "current_replacement": "query-local belief readability without portable story/query causal rescue",
        },
        {
            "risk_phrase": "proves Theory of Mind",
            "allowed_when": "Not allowed; the object is model behavior under typed pressure.",
            "current_replacement": "exposes typed answer-state arbitration that raw accuracy hides",
        },
        {
            "risk_phrase": "final-token steering proves mechanism",
            "allowed_when": "Only if random p95, argmax, erasure, and cell-level gates pass.",
            "current_replacement": "final-token steering identifies a stronger candidate intervention site",
        },
        {
            "risk_phrase": "flip-budget proves internal mechanism",
            "allowed_when": "Not allowed under current P0 evidence.",
            "current_replacement": "typed flip budgets quantify answer-interface controller competition",
        },
        {
            "risk_phrase": "Stage-14 smoke proves mediation",
            "allowed_when": "Not allowed; the real smoke has 7 rows and 0 passed gate rows.",
            "current_replacement": "Stage-14 runner/evaluator readiness with real-path smoke only",
        },
        {
            "risk_phrase": "Stage-14 multi-site proves mediation",
            "allowed_when": "Not allowed while final-token-only and wrong-channel controls reproduce or approach the effect.",
            "current_replacement": "coverage-valid Stage-14 shortcut diagnosis and residualized Stage-15 target",
        },
        {
            "risk_phrase": "residualized multi-site proves mediation",
            "allowed_when": "Not allowed unless it beats final-token-only and wrong-channel controls with argmax crossing and bounded leak.",
            "current_replacement": "Stage-15 residualized no-final-token negative result",
        },
        {
            "risk_phrase": "Stage-16 proves internal causality",
            "allowed_when": "Not allowed; Stage-16 is a bounded final-readout shortcut boundary with strict argmax-collapse caveat.",
            "current_replacement": "Stage-16 budget-level final-readout shortcut boundary, not non-final mediation",
        },
    ]


def _markdown(gate: dict[str, Any], attack_rows: list[dict[str, str]], phrase_rows: list[dict[str, str]]) -> str:
    stage5_cal = gate.get("stage5_final_token_random_calibration", {})
    current_cell = stage5_cal.get("running_or_waiting_cell", "")
    current_clause = f", current=`{current_cell}`" if current_cell else ""
    lines = [
        "# Oral Reviewer Defense Pack",
        "",
        "This pack is generated from `oral_submission_gate.json`. It is a defense "
        "artifact, not a license to expand the claim beyond the gate.",
        "",
        "## Current Verdict",
        "",
        f"- Decision: `{gate.get('decision', 'missing')}`",
        f"- Readiness: `{gate.get('readiness', 'missing')}`",
        f"- Paper action: `{gate.get('paper_action', 'missing')}`",
        f"- Main blocker: `{gate.get('main_blocker', 'missing')}`",
        (
            "- Stage-5 calibration: "
            f"`{stage5_cal.get('status', 'missing')}`, "
            f"{stage5_cal.get('completed_cells', 'NA')}/"
            f"{stage5_cal.get('total_cells', 'NA')} cells"
            f"{current_clause}"
        ),
        "",
        "## Oral Defense Matrix",
        "",
        "| reviewer attack | safe answer | evidence anchor | claim boundary | next gate |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in attack_rows:
        lines.append(
            "| {reviewer_attack} | {safe_answer} | {evidence_anchor} | "
            "{claim_boundary} | {next_gate} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Claim-Linter Phrases",
            "",
            "| risk phrase | allowed when | current replacement |",
            "| --- | --- | --- |",
        ]
    )
    for row in phrase_rows:
        lines.append(
            f"| {row['risk_phrase']} | {row['allowed_when']} | {row['current_replacement']} |"
        )
    lines.extend(
        [
            "",
            "## Closing Rule",
            "",
            gate.get("promotion_rule", "Missing promotion rule."),
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an oral reviewer defense pack from the submission gate.")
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
    attack_rows = _attack_rows(gate)
    phrase_rows = _phrase_rows(gate)
    output_dir = Path(args.output_dir)
    _write_text(output_dir / "reviewer_defense_pack.md", _markdown(gate, attack_rows, phrase_rows))
    _write_csv(output_dir / "reviewer_defense_matrix.csv", attack_rows)
    _write_csv(output_dir / "claim_linter_phrases.csv", phrase_rows)
    print(f"wrote oral reviewer defense pack to {output_dir}")


if __name__ == "__main__":
    main()
