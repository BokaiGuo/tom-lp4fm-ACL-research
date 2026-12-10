#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_OUT_DIR = Path(
    "results/oral_readiness_pack_20260707/lp4fm_language_binding_20260801"
)
DEFAULT_DOC_PATH = Path("docs/proposals/psb_lp4fm_language_binding_spine_20260801.md")
COMPANION_PROPOSAL = Path("docs/proposals/lp4fm_pressure_stable_belief_binding_20260801.md")
DEFAULT_STAGE44_DIR = Path(
    "results/oral_readiness_pack_20260707/stage44_linguistic_pressure_manifest_20260801"
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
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


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def _stage44_status(stage44: dict[str, Any], axis: str, ready: str, missing: str) -> str:
    axes = set(stage44.get("axes", []))
    return ready if axis in axes else missing


def linguistic_axes(stage44: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "axis_id": "A1",
            "priority": "P0",
            "axis": "description_order",
            "levels": "controller_before_story; story_before_controller; query_local_reminder",
            "linguistic_principle": "Discourse order, recency, and instruction scope.",
            "binding_question": "Does placing the role-state rule before, after, or next to the query change which typed answer controller wins?",
            "primary_typed_risk": "queried_belief versus reality",
            "secondary_typed_risk": "queried_belief versus other_agent under role_object pressure",
            "primary_gate": "paired typed argmax shift with bounded off-policy leak",
            "current_status": _stage44_status(
                stage44,
                "description_order",
                "stage44_manifest_ready_scoring_pending",
                "specified_not_run",
            ),
            "paper_role": "Mandatory for full paper; acceptable as one of two short-paper axes.",
        },
        {
            "axis_id": "A2",
            "priority": "P0",
            "axis": "coreference_pronoun_ambiguity",
            "levels": "names_repeated; unambiguous_pronouns; ambiguous_pronouns; definite_descriptions",
            "linguistic_principle": "Reference resolution and discourse salience.",
            "binding_question": "Does weakening explicit name repetition destabilize role-indexed belief binding while the story world and answer candidates stay fixed?",
            "primary_typed_risk": "queried_belief versus other_agent",
            "secondary_typed_risk": "queried_belief versus object_distractor",
            "primary_gate": "other-agent capture increases only in ambiguous reference cells and stays typed rather than leaking broadly",
            "current_status": _stage44_status(
                stage44,
                "coreference_pronoun_ambiguity",
                "stage44_manifest_ready_scoring_pending",
                "specified_not_run",
            ),
            "paper_role": "Mandatory LP4FM axis because it makes the work visibly linguistic rather than a generic prompt-robustness benchmark.",
        },
        {
            "axis_id": "A3",
            "priority": "P0",
            "axis": "negation_evidential_wording",
            "levels": "affirmative_belief_rule; negated_reality_rule; hearsay_evidential; direct_observation_evidential",
            "linguistic_principle": "Negation, evidentiality, modality, and pragmatic licensing.",
            "binding_question": "Does the model bind the queried belief more stably when the controller is asserted directly than when the same controller is licensed through negation or evidential wording?",
            "primary_typed_risk": "queried_belief versus reality",
            "secondary_typed_risk": "queried_belief versus other_agent",
            "primary_gate": "typed controller shift tracks evidential wording, not only description length or answer token frequency",
            "current_status": _stage44_status(
                stage44,
                "negation_evidential_wording",
                "stage44_manifest_ready_scoring_pending",
                "specified_not_run",
            ),
            "paper_role": "Mandatory for full paper; second strongest short-paper axis if time is limited.",
        },
        {
            "axis_id": "A4",
            "priority": "P1",
            "axis": "role_label_vs_name",
            "levels": "proper_names; role_labels; name_role_conflict; label_swap_control",
            "linguistic_principle": "Role semantics versus lexical name anchoring.",
            "binding_question": "Does a linguistic role label such as holder, mover, witness, or queried character override or compete with proper-name binding?",
            "primary_typed_risk": "queried_belief versus other_agent",
            "secondary_typed_risk": "queried_belief versus object_distractor",
            "primary_gate": "role-label manipulations produce typed role switches without changing object/reality answers",
            "current_status": _stage44_status(
                stage44,
                "role_label_vs_name",
                "stage44_manifest_ready_optional_scoring_pending",
                "optional_specified_not_run",
            ),
            "paper_role": "Optional full-paper strengthening axis; omit from short paper unless it is cheap to run.",
        },
    ]


def submission_gate_rows(stage44: dict[str, Any]) -> list[dict[str, str]]:
    if stage44:
        required_axes = {"description_order", "coreference_pronoun_ambiguity", "negation_evidential_wording"}
        linguistic_status = "complete_manifest_ready_pending_scoring" if required_axes <= set(stage44.get("axes", [])) else "partial_manifest_ready_pending_scoring"
        linguistic_source = (
            "Stage-44 manifest ready: "
            f"{stage44.get('n_manifest_rows', 'NA')} rows over axes "
            f"{', '.join(stage44.get('axes', []))}."
        )
        linguistic_allowed = "Score the complete Stage-44 paired manifest with parent-item typed arbitration gates."
    else:
        linguistic_status = "specified_pending_runs"
        linguistic_source = "A1-A4 intervention spec generated in this pack."
        linguistic_allowed = "Use as the immediate experiment plan for LP4FM fit."
    return [
        {
            "gate": "lp4fm_fit",
            "status": "pass",
            "source": "LP4FM CFP topics include language representation design, semantics/pragmatics, probing, and linguistically grounded evaluation.",
            "allowed": "Frame the project as language instructions that control typed belief binding.",
            "blocked": "Do not frame it as a generic Theory-of-Mind benchmark.",
        },
        {
            "gate": "typed_binding_candidates",
            "status": "implemented",
            "source": "README and stimulus/scoring interface expose queried_belief, reality, other_agent, and object_distractor candidates.",
            "allowed": "Use typed arbitration as the measurement primitive.",
            "blocked": "Do not collapse typed errors into right/wrong accuracy.",
        },
        {
            "gate": "current_behavioral_evidence",
            "status": "available_bounded",
            "source": "Description-sufficiency ledger, policy crossing, and Stage-6 typed pressure worlds.",
            "allowed": "Claim bounded language-description sufficiency effects and typed arbitration under pressure.",
            "blocked": "Do not claim language descriptions protect an internal belief representation.",
        },
        {
            "gate": "linguistic_axes",
            "status": linguistic_status,
            "source": linguistic_source,
            "allowed": linguistic_allowed,
            "blocked": "Do not advertise these axes as results before scoring.",
        },
        {
            "gate": "mechanism_boundary",
            "status": "pass_boundary_only",
            "source": "Stage-13/14/16 evidence supports final-readout shortcut boundary with 0 residual mediation rows.",
            "allowed": "Mechanism wording may say final-readout shortcut boundary.",
            "blocked": "Do not claim broad hidden-state causal mediation or non-final policy/query mediation.",
        },
        {
            "gate": "full_paper_path",
            "status": "conditional",
            "source": "Needs 2-3 linguistic axes plus at least one cross-model or cross-checkpoint boundary before main submission.",
            "allowed": "Target Full Paper when cross-model evidence is ready.",
            "blocked": "Do not submit as full if the only new evidence is a single-model one-axis prompt screen.",
        },
        {
            "gate": "short_paper_fallback",
            "status": "available",
            "source": "Short path needs two clean linguistic axes on the main model plus explicit boundary claims.",
            "allowed": "Fallback to Short Paper if cross-model replication is not ready before deadline.",
            "blocked": "Do not hide missing cross-model support behind broad language.",
        },
    ]


def claim_rows() -> list[dict[str, str]]:
    return [
        {
            "claim_type": "main_claim",
            "allowed_wording": "Linguistic description sufficiency changes typed belief/reality/other-agent/object-distractor arbitration under role, object, and context pressure.",
            "forbidden_wording": "The model has or lacks human-like Theory of Mind.",
            "evidence_status": "bounded_available_plus_axes_pending",
        },
        {
            "claim_type": "mechanism_claim",
            "allowed_wording": "The current mechanism evidence supports a final-readout shortcut boundary for typed answer arbitration.",
            "forbidden_wording": "Language instructions causally mediate belief binding through broad hidden-state policy/query sites.",
            "evidence_status": "stage16_boundary_pass",
        },
        {
            "claim_type": "benchmark_claim",
            "allowed_wording": "The reusable benchmark object is typed role-state arbitration under linguistic pressure.",
            "forbidden_wording": "This is a standard false-belief accuracy benchmark.",
            "evidence_status": "interface_implemented",
        },
        {
            "claim_type": "scope_claim",
            "allowed_wording": "Full-paper strength requires cross-model or cross-checkpoint boundary evidence; otherwise the safe submission type is short.",
            "forbidden_wording": "The result broadly transfers across foundation model families.",
            "evidence_status": "conditional",
        },
    ]


def section_rows() -> list[dict[str, str]]:
    return [
        {
            "section": "Abstract",
            "purpose": "State language descriptions as belief-binding controllers, not ToM accuracy.",
            "must_include": "typed candidates; linguistic pressure axes; final-readout boundary.",
            "must_avoid": "broad hidden-state mediation.",
        },
        {
            "section": "Introduction",
            "purpose": "Motivate role-indexed belief binding as a linguistic control problem.",
            "must_include": "description order, reference, negation/evidential wording as manipulable language structure.",
            "must_avoid": "opening with benchmark leaderboard language.",
        },
        {
            "section": "Task And Typed Binding Interface",
            "purpose": "Define queried_belief, reality, other_agent, object_distractor as answer controllers.",
            "must_include": "paired worlds and typed argmax metrics.",
            "must_avoid": "binary correct/incorrect as the main primitive.",
        },
        {
            "section": "Linguistic Pressure Design",
            "purpose": "Present A1-A4 as linguistic interventions over the same belief world.",
            "must_include": "order, coreference, negation/evidentiality, role label versus name.",
            "must_avoid": "uncontrolled prompt paraphrase sweeps.",
        },
        {
            "section": "Behavioral Arbitration Results",
            "purpose": "Report description sufficiency and typed pressure-world evidence.",
            "must_include": "typed capture, retention loss, flip rate, and leak.",
            "must_avoid": "claiming internal belief protection.",
        },
        {
            "section": "Mechanism Boundary",
            "purpose": "Use Stage-13/14/16 to bound mechanism interpretation.",
            "must_include": "final-token-only reproduction and 0 residual mediation rows.",
            "must_avoid": "policy-channel mediation or broad hidden-state causality.",
        },
        {
            "section": "Discussion",
            "purpose": "Connect to LP4FM topics: semantics/pragmatics, probing, and linguistically grounded evaluation.",
            "must_include": "why language form is the control interface.",
            "must_avoid": "universal claims about all foundation models.",
        },
    ]


def decision(stage44: dict[str, Any]) -> dict[str, Any]:
    required_axes = {"description_order", "coreference_pronoun_ambiguity", "negation_evidential_wording"}
    covered_axes = set(stage44.get("axes", []))
    readiness = (
        "lp4fm_spine_and_complete_manifest_ready_scoring_pending"
        if stage44 and required_axes <= covered_axes
        else "lp4fm_spine_and_partial_manifest_ready_scoring_pending"
        if stage44
        else "lp4fm_spine_ready_experiments_pending"
    )
    return {
        "title": "When Descriptions Bind Beliefs: Typed Role-State Arbitration Under Linguistic Pressure in Foundation Models",
        "target": "NeurIPS 2026 Workshop on Linguistic Principles for Foundation Models (LP4FM)",
        "cfp_checked": "2026-08-01",
        "cfp_url": "https://lp4fm.github.io/",
        "submission_language": "English",
        "non_archival": True,
        "submission_deadline": "2026-08-29",
        "full_paper_main_text_pages": 9,
        "short_paper_main_text_pages": 4,
        "primary_submission_type": "Full Paper",
        "fallback_submission_type": "Short Paper",
        "current_readiness": readiness,
        "mother_object": "language instructions as belief-binding controllers",
        "main_claim": "Linguistic description sufficiency affects typed belief/reality/other-agent/object-distractor arbitration under role, object, and context pressure.",
        "mechanism_boundary": "Only final-readout shortcut boundary is currently allowed; broad hidden-state causal mediation is not supported.",
        "full_paper_gate": "Run 2-3 linguistic axes and add at least one cross-model or cross-checkpoint boundary.",
        "short_paper_gate": "Run two clean linguistic axes on the main model and foreground the mechanism boundary.",
        "stage44_manifest": {
            "present": bool(stage44),
            "decision": stage44.get("decision", ""),
            "n_parent_rows": stage44.get("n_parent_rows", 0),
            "n_manifest_rows": stage44.get("n_manifest_rows", 0),
            "axes": stage44.get("axes", []),
        },
    }


def spine_markdown(
    decision_data: dict[str, Any],
    axes: list[dict[str, str]],
    gates: list[dict[str, str]],
    claims: list[dict[str, str]],
    sections: list[dict[str, str]],
) -> str:
    lines = [
        "# LP4FM Language-Binding Submission Spine",
        "",
        f"Working title: {decision_data['title']}",
        "",
        "## Target And Format",
        "",
        f"- Venue target: {decision_data['target']}",
        f"- CFP checked: {decision_data['cfp_checked']} from {decision_data['cfp_url']}",
        f"- Primary type: {decision_data['primary_submission_type']} ({decision_data['full_paper_main_text_pages']} main-text pages)",
        f"- Fallback: {decision_data['fallback_submission_type']} ({decision_data['short_paper_main_text_pages']} main-text pages)",
        f"- Deadline: {decision_data['submission_deadline']}",
        f"- Non-archival: {decision_data['non_archival']}",
        f"- Companion Chinese proposal: `{COMPANION_PROPOSAL}`",
        "",
        "## Paper Object",
        "",
        "Do not write this as a regular false-belief benchmark. The submission object is:",
        "",
        f"`{decision_data['mother_object']}`",
        "",
        "The paper asks how language descriptions, role markers, object reference, and context pressure stabilize or perturb foundation-model role-indexed belief binding.",
        "",
        "## Reviewer-Retellable Thesis",
        "",
        "Language descriptions act as a control interface for typed belief binding: changing description sufficiency and linguistic form can shift the answer controller among queried belief, reality, another agent, and object distractors, while the current mechanism evidence only licenses a final-readout shortcut boundary.",
        "",
        "## Main Claim Boundary",
        "",
        f"- Main claim: {decision_data['main_claim']}",
        f"- Mechanism boundary: {decision_data['mechanism_boundary']}",
        "- Current typed candidates: `queried_belief`, `reality`, `other_agent`, `object_distractor`.",
        "- Existing evidence to keep: paper-level gate, typed binding candidates, Stage-13/14/16 mechanism-boundary evidence.",
        "- Existing evidence to narrow: no broad hidden-state mediation, no universal model-family transfer unless the new gate passes.",
        "",
        "## Linguistic Intervention Axes",
        "",
        _markdown_table(
            axes,
            [
                "axis_id",
                "priority",
                "axis",
                "levels",
                "linguistic_principle",
                "primary_typed_risk",
                "current_status",
            ],
        ),
        "",
    ]
    stage44 = decision_data.get("stage44_manifest", {})
    if stage44.get("present"):
        lines.extend(
            [
                "## Existing Executable Manifest",
                "",
                "- Stage-44 linguistic-pressure manifest is already ready.",
                f"- Parent rows: `{stage44.get('n_parent_rows')}`",
                f"- Manifest rows: `{stage44.get('n_manifest_rows')}`",
                f"- Covered axes: `{', '.join(stage44.get('axes', []))}`",
                "- Status: manifest readiness only. It is not a linguistic effect result and not mechanism evidence.",
                "- Immediate gap: score the three complete P0 axes; no additional prompt-surface axis is required before smoke.",
                "",
            ]
        )
    if stage44.get("present"):
        next_steps = [
            "1. Run the queued Stage-44 smoke over description order, coreference/pronoun ambiguity, and negation/evidential wording.",
            "2. Score paired typed margins, controller swaps, capture, and off-policy leak under Qwen2.5-7B-Instruct.",
            "3. Release the full 880-row matrix only after smoke coverage and finite-score gates pass.",
            "4. Run one cross-model or cross-checkpoint boundary before keeping Full Paper as the target submission type.",
        ]
    else:
        next_steps = [
            "1. Generate the paired linguistic-pressure manifest for A1 description_order and A3 evidential/negation wording over the existing typed candidate interface.",
            "2. Implement A2 coreference_pronoun_ambiguity as the missing P0 paired prompt-surface variant.",
            "3. Score typed argmax, capture, retention loss, flip rate, and off-policy leak under Qwen2.5-7B-Instruct.",
            "4. Run one cross-model or cross-checkpoint boundary before keeping Full Paper as the target submission type.",
        ]
    lines.extend(
        [
        "## Submission Gate",
        "",
        _markdown_table(gates, ["gate", "status", "allowed", "blocked"]),
        "",
        "## Claim Control",
        "",
        _markdown_table(
            claims,
            ["claim_type", "allowed_wording", "forbidden_wording", "evidence_status"],
        ),
        "",
        "## Section Spine",
        "",
        _markdown_table(sections, ["section", "purpose", "must_include", "must_avoid"]),
        "",
        "## Full Versus Short Decision",
        "",
        "Use Full Paper if at least two high-signal linguistic axes are run on the main model and one cross-model or cross-checkpoint boundary is ready. Use Short Paper if cross-model evidence is not ready: keep the story on two clean linguistic axes, typed arbitration, and final-readout shortcut boundary.",
        "",
        "## Next Experiment Queue",
        "",
        *next_steps,
        "",
        ]
    )
    return "\n".join(lines)


def confirmed_contribution(decision_data: dict[str, Any]) -> str:
    stage44 = decision_data.get("stage44_manifest", {})
    stage44_text = (
        f" Stage-44 also has a manifest-ready linguistic-pressure pack with {stage44.get('n_manifest_rows')} rows."
        if stage44.get("present")
        else ""
    )
    pending_text = (
        "Scoring of the complete Stage-44 linguistic manifest and a cross-model or cross-checkpoint boundary if submitting full."
        if stage44.get("present")
        else "Generation/scoring of the LP4FM linguistic manifest and a cross-model or cross-checkpoint boundary if submitting full."
    )
    return "\n".join(
        [
            "# Confirmed Contribution: LP4FM Language-Binding Spine",
            "",
            "| Field | Content |",
            "| --- | --- |",
            f"| Main contribution statement | {decision_data['main_claim']} |",
            "| Contribution type | Linguistically grounded evaluation with bounded mechanism interpretation. |",
            "| Reviewer payoff | The paper replaces false-belief accuracy with typed role-state arbitration under controlled linguistic pressure. |",
            "| Why needed | Existing ToM-style evaluations blur belief, reality, other-agent, and object-distractor controllers and rarely treat linguistic form as the manipulated control interface. |",
            f"| Evidence available | Typed candidate interface, description-sufficiency screen, policy-crossing typed arbitration, paper-level gate, and Stage-13/14/16 final-readout shortcut boundary.{stage44_text} |",
            f"| Evidence pending | {pending_text} |",
            f"| Claim boundary | {decision_data['mechanism_boundary']} |",
            "",
        ]
    )


def results_validation(stage44: dict[str, Any]) -> str:
    stage44_status = "manifest_ready_scoring_pending" if stage44 else "pending"
    rows = [
        {
            "result_unit": "Description sufficiency",
            "validates": "Language descriptions can alter typed binding sufficiency.",
            "status": "available_bounded",
            "claim_limit": "Not internal belief protection.",
        },
        {
            "result_unit": "Typed pressure worlds",
            "validates": "Controllers can shift among typed answer candidates under pressure.",
            "status": "available_bounded",
            "claim_limit": "Behavioral arbitration only.",
        },
        {
            "result_unit": "A1-A3 linguistic axes",
            "validates": "LP4FM-specific language form intervention.",
            "status": stage44_status,
            "claim_limit": "Cannot be stated as result before scoring.",
        },
        {
            "result_unit": "Stage-16 readout shortcut",
            "validates": "Mechanism boundary against broad hidden-state mediation.",
            "status": "available_boundary",
            "claim_limit": "Final-readout shortcut only.",
        },
    ]
    return "\n".join(
        [
            "# Results Validation: LP4FM Language-Binding Spine",
            "",
            _markdown_table(rows, ["result_unit", "validates", "status", "claim_limit"]),
            "",
        ]
    )


def reviewer_audit(stage44: dict[str, Any]) -> str:
    manifest_response = (
        "Stage-44 already emits paired manifest rows; scoring must still prove typed effects."
        if stage44
        else "The axis spec is ready; manifest generation remains pending."
    )
    rows = [
        {
            "reviewer_objection": "This is just another ToM benchmark.",
            "response": "The paper object is typed role-state arbitration under linguistic pressure, with language form as the manipulated controller.",
            "artifact": "linguistic_intervention_axes.csv",
        },
        {
            "reviewer_objection": "Prompt variants are uncontrolled.",
            "response": f"Each axis is paired over the same story world and answer candidates, with typed capture, retention, flip, and leak gates. {manifest_response}",
            "artifact": "submission_gate.csv",
        },
        {
            "reviewer_objection": "The mechanism claim is too strong.",
            "response": "The claim boundary explicitly permits only a final-readout shortcut boundary and blocks broad hidden-state mediation.",
            "artifact": "claim_boundary.csv",
        },
        {
            "reviewer_objection": "Single-model evidence is too narrow for full paper.",
            "response": "The full-paper gate requires one cross-model or cross-checkpoint boundary; otherwise the pack selects a short-paper fallback.",
            "artifact": "lp4fm_submission_decision.json",
        },
    ]
    return "\n".join(
        [
            "# Reviewer Audit: LP4FM Language-Binding Spine",
            "",
            _markdown_table(rows, ["reviewer_objection", "response", "artifact"]),
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--doc-path", default=str(DEFAULT_DOC_PATH))
    parser.add_argument("--stage44-dir", default=str(DEFAULT_STAGE44_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    doc_path = Path(args.doc_path)
    stage44 = _read_optional_json(
        Path(args.stage44_dir) / "stage44_linguistic_pressure_decision.json"
    )

    axes = linguistic_axes(stage44)
    gates = submission_gate_rows(stage44)
    claims = claim_rows()
    sections = section_rows()
    decision_data = decision(stage44)
    spine = spine_markdown(decision_data, axes, gates, claims, sections)

    _write_text(out_dir / "lp4fm_language_binding_spine.md", spine)
    _write_text(doc_path, spine)
    _write_csv(out_dir / "linguistic_intervention_axes.csv", axes)
    _write_csv(out_dir / "submission_gate.csv", gates)
    _write_csv(out_dir / "claim_boundary.csv", claims)
    _write_csv(out_dir / "section_plan.csv", sections)
    _write_json(out_dir / "lp4fm_submission_decision.json", decision_data)
    _write_text(out_dir / "confirmed_contribution.md", confirmed_contribution(decision_data))
    _write_text(out_dir / "results_validation.md", results_validation(stage44))
    _write_text(out_dir / "reviewer_audit.md", reviewer_audit(stage44))

    print(f"wrote {out_dir / 'lp4fm_language_binding_spine.md'}")
    print(f"wrote {doc_path}")
    print(f"wrote {len(axes)} linguistic axes")
    print(f"wrote {len(gates)} submission gates")


if __name__ == "__main__":
    main()
