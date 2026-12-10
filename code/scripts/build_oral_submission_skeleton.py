#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_text_if_exists(path: str | Path) -> str:
    p = Path(path)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _section(title: str, bullets: list[str]) -> list[str]:
    lines = [f"## {title}", ""]
    lines.extend(f"- {bullet}" for bullet in bullets)
    lines.append("")
    return lines


def build_skeleton(gate: dict[str, Any], calibration_report_present: bool) -> str:
    stage5_cal = gate.get("stage5_final_token_random_calibration", {})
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
        stage5_role = (
            "Use Stage-5 as narrow calibrated answer-state mechanism evidence only "
            "for the promoted cells."
        )
        figure6_status = "final positive but scoped"
        figure6_must_not = "do not generalize beyond promoted cells"
        stage5_section = (
            "Use the final Stage-5 report as a scoped positive mechanism artifact; "
            "the claim must name the passing alpha/info/length cells."
        )
    elif cal_status == "not_selective":
        if pivot_selected:
            stage5_role = (
                "Use Stage-5 as a structured negative mechanism-boundary result that "
                "kills the old single-direction object and motivates the typed "
                "controller flip-budget surface as a P0 answer-interface mechanism object."
            )
        else:
            stage5_role = (
                "Use Stage-5 as a structured negative mechanism-boundary result: the "
                "current final-token intervention object does not establish selective "
                "causal belief-control."
            )
        figure6_status = "final negative calibration"
        figure6_must_not = "do not claim selective causal belief-control"
        stage5_section = (
            "Use the final alpha sweep as negative mechanism-boundary evidence: "
            f"{stage5_cal.get('final_n_cell_random_calibrated', 'NA')}/"
            f"{stage5_cal.get('final_n_cell_rows', 'NA')} cells clear random-p95 "
            "margin calibration, but "
            f"{stage5_cal.get('final_n_cell_causal_candidates', 'NA')}/"
            f"{stage5_cal.get('final_n_cell_rows', 'NA')} clear all causal gates. "
            "The next mechanism object is typed controller flip budget, not another "
            "rerun of the same final-token direction gate."
        )
    elif cal_status == "margin_only":
        stage5_role = (
            "Use Stage-5 as margin-only mechanism-boundary evidence, not answer "
            "control."
        )
        figure6_status = "final margin-only calibration"
        figure6_must_not = "do not equate margin movement with answer control"
        stage5_section = (
            "Use the final Stage-5 report as margin-only boundary evidence: "
            "belief-labeled directions move margins but do not pass answer-channel gates."
        )
    else:
        stage5_role = "Use Stage-5 as candidate-site evidence pending full random-direction alpha calibration."
        figure6_status = "partial if using alpha0p5+alpha1p0; final pending"
        figure6_must_not = "do not claim selective causal belief-control"
        stage5_section = (
            "Use the alpha=0.5 and alpha=1.0 partial report as a negative mechanism-boundary "
            "artifact: bidirectional margin steering exists, but random-p95, argmax, and erasure "
            "gates do not justify causal promotion."
        )
    lines: list[str] = [
        "# Oral Submission Skeleton",
        "",
        "This skeleton is generated from the current oral submission gate. It is "
        "claim-bounded: it drafts the paper as behavioral arbitration plus a "
        "mechanism boundary and, when available, a P0 answer-interface mechanism "
        "object. Internal causal control still requires a later passed gate.",
        "",
        "## Working Title",
        "",
        "Typed Answer-State Arbitration in False-Belief Language Models",
        "",
        "## One-Sentence Thesis",
        "",
        gate.get("reviewer_retellable_thesis", "Missing thesis."),
        "",
        "## Paper Contract",
        "",
        f"- Mother object: `{gate.get('mother_object', 'missing')}`",
        f"- Not about: {gate.get('not_about', 'missing')}.",
        f"- About: {gate.get('about', 'missing')}.",
        f"- Current decision: `{gate.get('decision', 'missing')}`",
        f"- Current readiness: `{gate.get('readiness', 'missing')}`",
        f"- Stage-5 calibration: `{stage5_cal.get('status', 'missing')}`, "
        f"{stage5_cal.get('completed_cells', 'NA')}/{stage5_cal.get('total_cells', 'NA')} cells, "
        f"merged={','.join(stage5_cal.get('merged_alpha_dirs', [])) or 'none'}",
        f"- Mechanism pivot: `{pivot.get('selected_object', 'missing')}` / `{pivot.get('readiness', 'missing')}`",
        f"- Stage-13 bridge: `{stage13.get('decision', 'missing')}`",
        f"- Stage-14 protocol: `{stage14.get('decision', 'missing')}`",
        f"- Stage-14 runner: `{stage14_runner.get('decision', 'missing')}`",
        f"- Stage-14 targeted: `{stage14_targeted.get('decision', 'missing')}`",
        f"- Stage-15 residualized: `{stage15_residualized.get('decision', 'missing')}`",
        f"- Stage-16 readout shortcut: `{stage16_readout.get('decision', 'missing')}`",
        "",
    ]
    lines.extend(
        _section(
            "Abstract Shape",
            [
                "Open with the non-identifiability of false-belief accuracy.",
                "Introduce typed candidates and counterfactual policy worlds as the new evaluation object.",
                "Report Stage-6 behavioral arbitration: 5/12 pressure-world cells pass.",
                "Use Stage-4 as mechanism-boundary evidence: readable query-local belief without portable story/query rescue.",
                stage5_role,
                "Introduce typed controller flip budgets as the answer-interface mechanism object that explains why margin movement is insufficient without argmax-budget crossing.",
                "Use Stage-13 to show the negative Stage-5 result is budget-explained, then keep Stage-14 as the P1 internal-causal protocol with runner-ready real-smoke boundary.",
                "Report the coverage-valid Stage-14 targeted expansion as a final-token shortcut diagnosis: the strongest multi-site effect is reproduced by final-token-only controls.",
                "Report Stage-15 residualized no-final-token patching as a negative mechanism-boundary result: non-final policy/query sites do not retain answer-channel control after removing the final-token shortcut.",
                "Report Stage-16 as the full primary-grid shortcut boundary: 8/8 budget shortcut rows, 5/8 strict argmax shortcut rows, and 0/8 residual mediation rows.",
                "End with a bounded claim: behavioral arbitration is oral-shaped; selective causal answer control remains gated.",
            ],
        )
    )
    lines.extend(
        _section(
            "Main Contributions",
            [
                "Primitive shift: from binary false-belief correctness to typed answer-state arbitration under policy pressure.",
                "Benchmark object: paired base and counterfactual pressure worlds with typed action flips, policy capture, semantic retention loss, and off-policy leak.",
                "Mechanism boundary: probe-positive but patch/steering-constrained evidence separates readability from control.",
                "Mechanism-object pivot: typed controller flip budgets quantify answer-interface controller competition after the old single-direction object fails calibration.",
                "Budget-failure bridge: Stage-13 links Stage-5 negative calibration to budget non-crossing rather than treating it as a dead end.",
                "Executable P1 protocol: Stage-14 specifies policy-channel and multi-site intervention gates plus random and mismatched-policy controls.",
                "Runner-readiness bridge: Stage-14 compiles to concrete execution jobs and has real 7B smoke evidence, but 0 smoke gate rows pass.",
                "Targeted-expansion guardrail: 560 coverage-valid real rows plus 80 final-token-only decomposition rows show the strongest multi-site signal is not selective policy-channel mediation.",
                "Residualized mechanism guardrail: 80 no-final-token multi-site rows show the non-final policy/query contribution is too small to promote mediation.",
                "Readout-shortcut generalization: 1280 real four-arm intervention rows show a bounded final-readout shortcut mechanism boundary across all primary Stage-14 cells and layers, with strict argmax collapse caveated.",
                "Claim-control machinery: a submission gate and claim linter prevent random-calibration gaps from becoming causal claims.",
            ],
        )
    )
    lines.extend(
        _section(
            "Section Plan",
            [
                "Introduction: false-belief accuracy is non-identifying; define the typed arbitration problem.",
                "Related Work: false-belief evaluation, mechanistic probing/intervention, instruction-following pressure, and calibration controls.",
                "Typed Pressure Worlds: construction, typed candidates, paired policy worlds, and behavioral gates.",
                "Behavioral Arbitration Evidence: Figure 7/Table 8 as the unavoidable artifact.",
                "Mechanism Boundary: Stage-4 probe-site dissociation and why readability is not causal control.",
                "Answer-State Calibration: Stage-5 site comparison and random-direction alpha sweep; keep final calibration outcome explicit.",
                "Typed Controller Flip Budgets: define the answer-interface budget surface and show which policy worlds cross the controller boundary.",
                "Why Stage-5 Fails: Stage-13 budget-failure bridge from margin movement to non-crossing.",
                "Internal Causality Protocol: Stage-14 policy-channel mediation and multi-site controller intervention design plus runner-readiness audit.",
                "Targeted Mechanism Diagnosis: coverage-valid Stage-14 expansion and final-token-only decomposition motivate residualized multi-site control.",
                "Residualized Multi-Site Audit: Stage-15 removes the final-token shortcut and tests whether policy/query sites still control typed answer selection.",
                "Readout Shortcut Generalization: Stage-16 expands the four-arm shortcut audit across all primary cells/layers and sets the next positive-mechanism promotion rule.",
                "Discussion: what the result changes, what it does not prove, and the promotion boundary.",
            ],
        )
    )
    lines.extend(
        [
            "## Figure And Table Spine",
            "",
            "| artifact | role | current status | must-not-say |",
            "| --- | --- | --- | --- |",
            "| Figure 1 | pressure-stable binding overview / legacy refreshed pack | generated, needs final main-figure decision | do not use legacy panels as final mechanism proof |",
            "| Figure 3 | Stage-4 probe-site dissociation | validated mechanism boundary | do not claim representation protection |",
            f"| Figure 6 | Stage-5 final-token calibration | {figure6_status} | {figure6_must_not} |",
            "| Figure 7 | counterfactual typed pressure-world arbitration | validated behavioral artifact | do not claim internal causal controller |",
            "| Figure 8 | typed controller flip-budget surface | P0 answer-interface mechanism object | do not claim internal hidden-state causality |",
            "| Figure 9 | Stage-13 budget-failure bridge | validated no-GPU bridge | do not claim hidden-state causality |",
            "| Table 8 | Stage-6 behavioral arbitration summary | validated | do not collapse leak/retention/capture into raw accuracy |",
            "| Table 9 | oral submission gate | validated | do not promote forbidden claims |",
            "| Table 11 | typed controller flip-budget summary | P0 validated mechanism-object table | do not use as causal proof |",
            "| Table 12 | Stage-13 failure-budget join | validated no-GPU bridge | do not replace intervention evidence |",
            "| Table 13 | Stage-14 intervention manifest and gates | protocol ready, not run | do not report as result |",
            "| Table 14 | Stage-14 runner readiness | runner ready, real smoke not promoted | do not report as mediation evidence |",
            "| Table 15 | Stage-14 targeted expansion and final-token decomposition | coverage-valid negative-control-blocked result | do not report as policy-channel mediation |",
            "| Table 16 | Stage-15 residualized no-final-token multi-site audit | validated negative mechanism-boundary result | do not report as non-final policy mediation |",
            "| Table 17 | Stage-16 readout shortcut generalization | validated budget shortcut with argmax caveat | do not report as internal causal mediation |",
            "",
            "## Stage-5 Calibration Role",
            "",
        ]
    )
    if calibration_report_present:
        lines.extend([stage5_section, ""])
    else:
        lines.extend(["No calibration report was found at generation time.", ""])
    lines.extend(
        [
            "## Reviewer Defense Contract",
            "",
            "The paper should answer reviewer attacks using the defense matrix, not by "
            "broadening the claim. The default response pattern is: yes, the concern is "
            "why the paper separates behavior, readability, steering, and calibrated "
            "answer control into different evidence tiers.",
            "",
            "## Submission Gate",
            "",
            gate.get("promotion_rule", "Missing promotion rule."),
            "",
            "## Required Regeneration Commands",
            "",
            "```bash",
            "python scripts/build_oral_submission_gate.py",
            "python scripts/build_oral_main_text_snippets.py",
            "python scripts/build_oral_reviewer_defense_pack.py",
            "python scripts/build_oral_submission_skeleton.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a claim-bounded oral submission skeleton.")
    parser.add_argument(
        "--gate-json",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_gate.json",
    )
    parser.add_argument(
        "--calibration-report",
        default=(
            "results/oral_readiness_pack_20260707/"
            "stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_report.md"
        ),
    )
    parser.add_argument(
        "--output",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_skeleton.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gate = _read_json(args.gate_json)
    calibration_report_present = bool(_read_text_if_exists(args.calibration_report))
    _write_text(Path(args.output), build_skeleton(gate, calibration_report_present))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
