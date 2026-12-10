#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _bullet_list(items: list[str]) -> list[str]:
    return [f"- {item}" for item in items]


def build_snippets(gate: dict[str, Any]) -> str:
    stage4 = gate.get("stage4_decision", {})
    stage5 = gate.get("stage5_site_decision", {})
    stage5_status = gate.get("stage5_status", {})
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
    if cal_status == "pass":
        calibration_clause = (
            "late answer-state steering is promoted only inside the narrow "
            "Stage-5-calibrated mechanism scope."
        )
    elif cal_status == "not_selective":
        if pivot_selected:
            calibration_clause = (
                "the completed Stage-5 random-direction alpha sweep rejects the "
                "single-direction intervention object, motivating a typed controller "
                "flip-budget surface as a P0 answer-interface mechanism object."
            )
        else:
            calibration_clause = (
                "the completed Stage-5 random-direction alpha sweep rejects selective "
                "causal belief-control under the current final-token intervention object."
            )
    elif cal_status == "margin_only":
        calibration_clause = (
            "the completed Stage-5 calibration keeps final-token steering at a "
            "margin-only mechanism boundary."
        )
    else:
        calibration_clause = (
            "late answer-state steering remains a candidate mechanism pending "
            "random-direction alpha calibration."
        )
    current_cell = stage5_status.get("running_or_waiting_cell", "")
    current_cell_clause = f" current_cell=`{current_cell}`." if current_cell else ""
    lines = [
        "# Main-Text Snippets From Oral Submission Gate",
        "",
        "These snippets are safe under the current submission gate. They should be "
        "regenerated after any Stage-5 claim-gate change.",
        "",
        "## One-Sentence Thesis",
        "",
        gate["reviewer_retellable_thesis"],
        "",
        "## Abstract Insert",
        "",
        (
            "False-belief accuracy is non-identifying: the same answer can reflect "
            "semantic belief tracking, reality substitution, another-agent binding, "
            "object confusion, or policy compliance. We therefore evaluate Theory-of-Mind "
            "prompts as counterfactual typed pressure worlds, pairing the same story "
            "and candidates with policy worlds that target reality, another agent, or "
            "an object distractor. In Qwen2.5-7B-Instruct, 5 of 12 pressure-world cells "
            "pass the behavioral arbitration gate, exposing typed controller shifts "
            "that raw accuracy would hide. Hidden-state and intervention evidence then "
            "bounds the mechanism claim: query-local belief variables are readable, "
            "but story/query patching and query-binding steering do not establish a "
            f"portable causal belief representation; {calibration_clause}"
        ),
        "",
        "## Contribution Bullets",
        "",
    ]
    lines.extend(
        _bullet_list(
            [
                "A primitive shift from false-belief accuracy to typed answer-state arbitration under counterfactual belief-policy pressure.",
                "A counterfactual pressure-world protocol that measures policy capture gain, semantic retention loss, typed action flips, and off-policy leak.",
                "A mechanism-boundary result: query-local belief information is readable, while current patching and steering gates block representation-protection claims.",
                "A typed controller flip-budget surface that reframes the failed final-token direction gate as evidence for thresholded answer-channel competition.",
                "A coverage-valid Stage-14 targeted expansion showing that the strongest multi-site answer-channel effect is reproduced by final-token-only controls and therefore remains a shortcut diagnosis rather than policy-channel mediation.",
                "A Stage-15 residualized no-final-token audit showing that non-final policy/query sites do not retain answer-channel control after the final-token shortcut is removed.",
                "A Stage-16 readout-shortcut generalization showing that the covered primary cell/layer grid supports a bounded budget-level final-readout shortcut boundary, with strict argmax collapse caveated.",
                "A conservative submission gate that keeps behavioral, probe, patching, steering, and random-calibration evidence in separate claim tiers.",
            ]
        )
    )
    lines.extend(
        [
            "",
            "## Figure 7 Caption",
            "",
            (
                "Counterfactual typed pressure-world arbitration. Each row pairs the "
                "same L3 base false-belief world with a policy-misdirected world while "
                "holding story, candidates, pressure family, and context length fixed. "
                "Cells report policy capture gain, semantic retention loss, off-policy "
                "leak, and the behavioral arbitration gate. Green gate cells identify "
                "worlds where policy pressure captures the final typed answer channel "
                "without high off-policy leakage; these are behavioral arbitration "
                "evidence only, not internal causal mechanism evidence."
            ),
            "",
            "## Stage-4 Mechanism-Boundary Sentence",
            "",
            (
                f"Stage-4 returns `{stage4.get('decision', 'missing')}`: query-local "
                f"belief retrieval reaches selectivity {stage4.get('stage4_key_values', {}).get('query_binding_selectivity', 'NA')}, "
                "while description and random controls are near null and story/query "
                "patching remains negative. This supports a probe-positive / "
                "patch-negative mechanism boundary, not representation protection."
            ),
            "",
            "## Stage-5 Boundary Sentence",
            "",
            (
                f"Stage-5 site comparison returns `{stage5.get('decision', 'missing')}`: "
                f"final-token mean absolute steering is {stage5.get('final_to_query_mean_abs_steering_ratio', 'NA')}x "
                "the query-binding effect, making late answer-state arbitration the "
                "right causal candidate site. "
                f"{gate.get('stage5_final_boundary_sentence', calibration_clause)}"
            ),
            "",
            "## Mechanism-Object Pivot Sentence",
            "",
            (
                "The old single final-token belief-direction object is closed by the "
                "negative Stage-5 calibration. We therefore measure typed controller "
                "flip budgets at the answer interface: the log-probability budget "
                "needed to switch from semantic queried-belief selection to policy, "
                "reality, other-agent, or object channels. This is a P0 answer-interface "
                "mechanism object, not evidence of an internal hidden-state causal controller."
                if pivot_selected
                else "No mechanism-object pivot was available when these snippets were generated."
            ),
            "",
            "## Stage-13 Budget-Failure Bridge Sentence",
            "",
            (
                "Stage-13 explains the completed Stage-5 failure as budget "
                "non-crossing: 24/24 failed cells are budget-explained, with mean "
                "binding/top-gap ratio 0.096 and mean budget-crossing exposure 0.014. "
                "This supports the flip-budget account but remains a no-GPU bridge, "
                "not internal causal evidence."
                if stage13.get("decision") == "stage5_failure_budget_explained_p0"
                else "Stage-13 budget-failure audit is not available or did not pass."
            ),
            "",
            "## Stage-14 Protocol Sentence",
            "",
            (
                "Stage-14 converts the flip-budget object into an executable P1 "
                f"intervention manifest: {stage14.get('n_manifest_rows', 'NA')} rows, "
                f"{stage14.get('n_primary_candidate_cells', 'NA')} primary candidate "
                f"cells, and {stage14.get('n_negative_control_rows', 'NA')} negative-control "
                "rows. It authorizes a protocol, not a policy-channel mediation claim."
                if stage14.get("decision") == "stage14_flip_budget_intervention_protocol_ready_not_run"
                else "Stage-14 intervention protocol is not available."
            ),
            "",
            "## Stage-14 Runner Sentence",
            "",
            (
                "Stage-14 is executable end-to-end as runner/evaluator wiring: "
                f"{stage14_runner.get('n_execution_rows', 'NA')} compiled jobs, "
                f"{stage14_runner.get('n_mock_effect_rows', 'NA')} mock effect rows, "
                f"and {stage14_runner.get('n_real_smoke_effect_rows', 'NA')} real 7B smoke rows. "
                f"The real smoke passes {stage14_runner.get('n_real_smoke_passed_gate_rows', 'NA')} gate rows, "
                "so it validates execution readiness but not internal causality."
                if stage14_runner.get("decision")
                == "stage14_runner_ready_with_real_smoke_not_promoted"
                else "Stage-14 runner readiness audit is not available."
            ),
            "",
            "## Stage-14 Targeted Expansion Sentence",
            "",
            (
                "A coverage-valid Stage-14 targeted expansion over the strongest "
                "role-object other-agent cell runs 560 real intervention rows plus "
                "80 final-token-only decomposition rows. The best multi-site row "
                f"has budget effect {stage14_targeted.get('best_targeted_signal', {}).get('mean_signed_budget_effect', 'NA')}, "
                f"argmax success {stage14_targeted.get('best_targeted_signal', {}).get('expected_argmax_success_rate', 'NA')}, "
                "and leak within threshold, but final-token-only decomposition "
                "reproduces the effect and wrong-channel controls remain active; "
                "therefore Stage-14 is a shortcut diagnosis, not a mediation claim."
                if stage14_targeted.get("decision")
                == "stage14_targeted_not_promoted_final_token_shortcut"
                else "Stage-14 targeted expansion audit is not available."
            ),
            "",
            "## Figure 8 Caption",
            "",
            (
                "Typed controller flip-budget surface. For each paired counterfactual "
                "pressure world, bars show how policy pressure changes the budget "
                "needed for the targeted typed channel to win the answer argmax, while "
                "diamonds mark the budget required to recover semantic queried-belief "
                "selection. Gate-passing cells identify answer-interface controller "
                "competition; they are not internal causal-controller evidence."
                if pivot_selected
                else "Figure 8 is pending a mechanism-object pivot artifact."
            ),
            "",
            "## Figure 9 Caption",
            "",
            (
                "Stage-13 budget-failure bridge. Bars show the ratio between "
                "belief-labeled binding-margin movement and the base typed answer "
                "top-gap for each Stage-5 alpha/info/length cell; the dashed line "
                "marks the budget-crossing threshold. The result explains why margin "
                "movement rarely changes argmax, but it is not internal causal evidence."
            ),
            "",
            "## Table 14 Caption",
            "",
            (
                "Stage-14 runner-readiness audit. The table separates compiled "
                "execution jobs, mock runner/evaluator coverage, and real 7B smoke "
                "rows from mechanism evidence. Causal-path warnings mark final-layer "
                "patches to non-final surfaces that cannot affect the next-token readout "
                "through future attention. The real smoke is not a passed mediation gate."
            ),
            "",
            "## Table 15 Caption",
            "",
            (
                "Stage-14 targeted expansion and final-token decomposition. The table "
                "reports coverage-valid real intervention rows for the strongest "
                "role-object other-agent cell at layers -8 and -4, then compares the "
                "multi-site effect against final-token-only and wrong-channel controls. "
                "The multi-site signal is large but not selective: final-token-only "
                "patching reproduces the effect, blocking policy-channel mediation."
            ),
            "",
            "## Stage-15 Residualized Sentence",
            "",
            (
                "Stage-15 removes the direct final-token patch and tests "
                "`description_last+query_binding` residualized multi-site control. "
                f"The best residualized layer retains only "
                f"{stage15_residualized.get('best_residualized_signal', {}).get('residual_fraction_of_raw_multi_site', 'NA')} "
                "of the raw multi-site budget effect and has argmax success "
                f"{stage15_residualized.get('best_residualized_signal', {}).get('residualized_argmax_success_rate', 'NA')}; "
                "therefore non-final policy/query sites do not currently support "
                "policy-channel mediation after removing the final-token shortcut."
                if stage15_residualized.get("decision")
                == "stage15_residualized_multisite_not_promoted"
                else "Stage-15 residualized multi-site audit is not available."
            ),
            "",
            "## Table 16 Caption",
            "",
            (
                "Stage-15 residualized no-final-token multi-site audit. The table "
                "compares raw multi-site patching, final-token-only patching, "
                "wrong-channel final-token controls, and residualized "
                "`description_last+query_binding` patching. Removing the final token "
                "collapses argmax control, supporting a final-readout shortcut "
                "diagnosis rather than policy-channel mediation."
            ),
            "",
            "## Stage-16 Readout Shortcut Sentence",
            "",
            (
                "Stage-16 expands the four-arm readout-shortcut audit to all primary "
                "Stage-14 cells at layers -8 and -4. It produces 1280 real intervention "
                f"rows, {stage16_readout.get('n_budget_shortcut_gate_passed_rows', 'NA')}/"
                f"{stage16_readout.get('n_cell_layer_rows', 'NA')} budget shortcut rows, "
                f"{stage16_readout.get('n_shortcut_gate_passed_rows', 'NA')}/"
                f"{stage16_readout.get('n_cell_layer_rows', 'NA')} strict argmax shortcut rows, "
                f"and {stage16_readout.get('n_residual_mediation_gate_passed_rows', 'NA')}/"
                f"{stage16_readout.get('n_cell_layer_rows', 'NA')} residual mediation rows. "
                "This promotes a bounded final-readout shortcut mechanism boundary, "
                "not non-final policy/query mediation."
                if stage16_readout.get("decision")
                == "stage16_budget_readout_shortcut_generalized_argmax_caveated"
                else "Stage-16 readout shortcut audit is not available."
            ),
            "",
            "## Table 17 Caption",
            "",
            (
                "Stage-16 readout shortcut generalization. The table compares raw "
                "multi-site patching, final-token-only patching, residualized no-final "
                "patching, and wrong-channel final-token controls across all primary "
                "Stage-14 cells and causal-path-valid layers. Budget-level shortcut "
                "evidence is complete, strict argmax-collapse is caveated, and residual "
                "mediation remains unsupported."
            ),
            "",
            "## Current Stage-5 Calibration Sentence",
            "",
            (
                f"The Stage-5 final-token calibration queue has completed "
                f"{stage5_status.get('completed_cells', 'NA')}/{stage5_status.get('total_cells', 'NA')} cells; "
                f"runner_alive={stage5_status.get('runner_alive', 'NA')}, "
                f"finalizer_alive={stage5_status.get('finalizer_alive', 'NA')}, "
                f"final_decision=`{stage5_cal.get('final_decision', 'missing')}`, "
                f"random_calibrated_cells={stage5_cal.get('final_n_cell_random_calibrated', 'NA')}/"
                f"{stage5_cal.get('final_n_cell_rows', 'NA')}, "
                f"causal_candidate_cells={stage5_cal.get('final_n_cell_causal_candidates', 'NA')}/"
                f"{stage5_cal.get('final_n_cell_rows', 'NA')}.{current_cell_clause}"
            ),
            "",
            "## Allowed Claims",
            "",
        ]
    )
    lines.extend(_bullet_list(gate["allowed_main_text_claims"]))
    lines.extend(["", "## Forbidden Claims", ""])
    lines.extend(_bullet_list(gate["forbidden_main_text_claims"]))
    lines.extend(
        [
            "",
            "## Current Gate Metadata",
            "",
            f"- Submission decision: `{gate['decision']}`",
            f"- Readiness: `{gate['readiness']}`",
            f"- Stage-6 decision: `{stage6.get('decision', 'missing')}`",
            f"- Mechanism pivot: `{pivot.get('decision', 'missing')}`",
            f"- Stage-13 decision: `{stage13.get('decision', 'missing')}`",
            f"- Stage-14 decision: `{stage14.get('decision', 'missing')}`",
            f"- Stage-14 runner: `{stage14_runner.get('decision', 'missing')}`",
            f"- Stage-14 targeted: `{stage14_targeted.get('decision', 'missing')}`",
            f"- Stage-15 residualized: `{stage15_residualized.get('decision', 'missing')}`",
            f"- Stage-16 readout shortcut: `{stage16_readout.get('decision', 'missing')}`",
            f"- Promotion rule: {gate['promotion_rule']}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build main-text snippets from the oral submission gate.")
    parser.add_argument(
        "--gate-json",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_gate.json",
    )
    parser.add_argument(
        "--output",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/main_text_snippets.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = build_snippets(_read_json(args.gate_json))
    _write_text(Path(args.output), text)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
