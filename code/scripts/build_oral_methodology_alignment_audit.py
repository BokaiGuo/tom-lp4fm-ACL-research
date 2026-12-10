#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0.0)


def _stage5_digest(alpha_rows: list[dict[str, str]], cell_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    n_alpha = len(alpha_rows)
    n_cell = len(cell_rows)
    random_by_info: dict[str, int] = {}
    causal_by_info: dict[str, int] = {}
    total_by_info: dict[str, int] = {}
    for row in cell_rows:
        info = row.get("info_level", "")
        total_by_info[info] = total_by_info.get(info, 0) + 1
        random_by_info[info] = random_by_info.get(info, 0) + _as_int(row, "random_ensemble_passed")
        causal_by_info[info] = causal_by_info.get(info, 0) + _as_int(row, "causal_candidate_passed")
    min_alpha_margin_over_random = min(
        (
            _as_float(row, "belief_mean_abs_steering") - _as_float(row, "random_abs_p95")
            for row in alpha_rows
        ),
        default=0.0,
    )
    max_alpha_margin_over_random = max(
        (
            _as_float(row, "belief_mean_abs_steering") - _as_float(row, "random_abs_p95")
            for row in alpha_rows
        ),
        default=0.0,
    )
    max_argmax = max((_as_float(row, "mean_argmax_change") for row in cell_rows), default=0.0)
    max_erasure_abs = max((abs(_as_float(row, "erase_belief_delta_binding")) for row in cell_rows), default=0.0)
    return [
        {
            "diagnostic": "alpha_bidirectional_margin_sign",
            "status": "pass" if sum(_as_int(row, "bidirectional_sign_passed") for row in alpha_rows) == n_alpha else "fail",
            "value": f"{sum(_as_int(row, 'bidirectional_sign_passed') for row in alpha_rows)}/{n_alpha}",
            "interpretation": "Belief-labeled source and target directions move binding margins in opposite signs.",
        },
        {
            "diagnostic": "alpha_random_margin_calibration",
            "status": "fail",
            "value": f"{sum(_as_int(row, 'random_ensemble_passed') for row in alpha_rows)}/{n_alpha}; margin_minus_random_p95_range=[{min_alpha_margin_over_random:.6f},{max_alpha_margin_over_random:.6f}]",
            "interpretation": "Alpha-level belief-direction magnitude does not exceed the orthogonal random-direction p95.",
        },
        {
            "diagnostic": "cell_random_margin_calibration",
            "status": "partial",
            "value": "; ".join(
                f"{info}={random_by_info.get(info, 0)}/{total_by_info.get(info, 0)}"
                for info in sorted(total_by_info)
            ),
            "interpretation": "Random calibration is localized and cannot support a global causal claim.",
        },
        {
            "diagnostic": "cell_causal_candidate",
            "status": "fail",
            "value": f"{sum(_as_int(row, 'causal_candidate_passed') for row in cell_rows)}/{n_cell}",
            "interpretation": "No cell clears random-p95, argmax, and erasure gates together.",
        },
        {
            "diagnostic": "answer_channel_control",
            "status": "fail",
            "value": f"max_cell_argmax_change={max_argmax:.6f}; max_cell_erasure_abs={max_erasure_abs:.6f}",
            "interpretation": "The intervention moves margins but not the final answer channel strongly enough.",
        },
    ]


def _alignment_rows(gate: dict[str, Any], stage5_digest: list[dict[str, Any]]) -> list[dict[str, str]]:
    cal = gate.get("stage5_final_token_random_calibration", {})
    mechanism_pivot = gate.get("mechanism_object_pivot", {})
    stage13 = gate.get("stage13_flip_budget_failure_audit", {})
    stage14 = gate.get("stage14_flip_budget_intervention_protocol", {})
    stage14_runner = gate.get("stage14_runner_readiness", {})
    stage14_targeted = gate.get("stage14_targeted_expansion", {})
    stage15_residualized = gate.get("stage15_residualized_multisite", {})
    stage16_readout = gate.get("stage16_readout_shortcut", {})
    rows = [
        {
            "level": "concept",
            "status": "aligned",
            "oral_question": "Is there one mother object rather than a module list?",
            "repo_evidence": gate.get("mother_object", "missing"),
            "claim_boundary": "Write the paper around typed answer-state arbitration, not generic false-belief accuracy.",
            "repair": "Keep the not-about/about sentence in the introduction and abstract.",
        },
        {
            "level": "interface",
            "status": "aligned",
            "oral_question": "Do benchmark rows expose typed state, action, and pressure-world fields?",
            "repo_evidence": "typed_arbitration_benchmark_spec plus Stage-6 paired world manifests",
            "claim_boundary": "Interface supports behavioral arbitration and adoption; it does not identify internal causality.",
            "repair": "Use the typed schema as the public benchmark contract.",
        },
        {
            "level": "behavioral_evidence",
            "status": "aligned",
            "oral_question": "Does an intervention family force typed policy flips rather than only improve average accuracy?",
            "repo_evidence": "Stage-6 counterfactual worlds: 5/12 pressure-world cells pass the behavioral arbitration gate.",
            "claim_boundary": "Behavioral arbitration is validated for the reported Qwen2.5-7B cells.",
            "repair": "Main text should use policy capture, semantic retention, and leak together.",
        },
        {
            "level": "mechanism_readability",
            "status": "aligned_boundary",
            "oral_question": "Is readable belief information separated from causal control?",
            "repo_evidence": "Stage-4 probe-positive / patch-negative dissociation and Stage-5 query-binding intervention-weak result.",
            "claim_boundary": "Readable query-local belief state is not a portable causal rescue path.",
            "repair": "Use this as a negative mechanism guardrail, not a representation-protection claim.",
        },
        {
            "level": "mechanism_causality",
            "status": "blocked_by_validated_negative_calibration",
            "oral_question": "Does final-token answer-state steering pass random, argmax, and erasure gates?",
            "repo_evidence": (
                f"Stage-5 final decision={cal.get('final_decision', 'missing')}; "
                f"{cal.get('final_n_cell_random_calibrated', 'NA')}/"
                f"{cal.get('final_n_cell_rows', 'NA')} cells random-calibrated; "
                f"{cal.get('final_n_cell_causal_candidates', 'NA')}/"
                f"{cal.get('final_n_cell_rows', 'NA')} causal cells."
            ),
            "claim_boundary": "Selective causal belief-control is rejected for the current intervention object.",
            "repair": "If mechanism is still the target, define a new intervention object instead of rerunning the same gate.",
        },
    ]
    if mechanism_pivot.get("decision") == "typed_controller_flip_budget_surface_selected":
        rows.append(
            {
                "level": "answer_interface_mechanism_object",
                "status": "p0_validated_not_internal_causal",
                "oral_question": "Did the project replace the killed single-direction object with a measurable mechanism object?",
                "repo_evidence": (
                    "typed_controller_flip_budget_surface: "
                    f"{mechanism_pivot.get('n_budget_gate_passed', 'NA')}/"
                    f"{mechanism_pivot.get('n_budget_summary_rows', 'NA')} budget gates pass."
                ),
                "claim_boundary": "Flip budgets explain answer-interface controller competition; they do not prove an internal hidden-state causal controller.",
                "repair": "Use Figure 8/Table 11 as P0 mechanism-object evidence and reserve internal causality for policy-channel or multi-site interventions.",
            }
        )
    if stage13:
        rows.append(
            {
                "level": "budget_failure_bridge",
                "status": "validated_no_gpu_bridge",
                "oral_question": "Does the new object explain why the old Stage-5 intervention failed?",
                "repo_evidence": (
                    f"Stage-13 decision={stage13.get('decision', 'missing')}; "
                    f"{stage13.get('n_budget_explained_failures', 'NA')}/"
                    f"{stage13.get('n_join_rows', 'NA')} failed cells are budget-explained."
                ),
                "claim_boundary": "Explains margin-vs-argmax failure at the answer interface; not hidden-state causal mediation.",
                "repair": "Use Figure 9/Table 12 as bridge evidence and require Stage-14 before internal-causal claims.",
            }
        )
    if stage14:
        rows.append(
            {
                "level": "intervention_protocol",
                "status": "implemented_protocol_not_run",
                "oral_question": "Is there an executable P1 gate for internal causality?",
                "repo_evidence": (
                    f"Stage-14 manifest rows={stage14.get('n_manifest_rows', 'NA')}; "
                    f"negative controls={stage14.get('n_negative_control_rows', 'NA')}."
                ),
                "claim_boundary": "Protocol readiness is not policy-channel mediation evidence.",
                "repair": "Run policy-channel and multi-site interventions; require budget, argmax, random, mismatched-policy, synergy, and leak gates.",
            }
        )
    if stage14_runner:
        rows.append(
            {
                "level": "intervention_runner",
                "status": "runner_ready_real_smoke_not_evidence",
                "oral_question": "Can the Stage-14 protocol actually be executed and evaluated?",
                "repo_evidence": (
                    f"Stage-14 execution rows={stage14_runner.get('n_execution_rows', 'NA')}; "
                    f"mock rows={stage14_runner.get('n_mock_effect_rows', 'NA')}; "
                    f"real smoke rows={stage14_runner.get('n_real_smoke_effect_rows', 'NA')}; "
                    f"passed real smoke gates={stage14_runner.get('n_real_smoke_passed_gate_rows', 'NA')}."
                ),
                "claim_boundary": "Runner readiness and real-path smoke are not policy-channel mediation evidence.",
                "repair": "Run full Stage-14 at causal-path-valid layers with enough rows per gate and matched controls.",
            }
        )
    if stage14_targeted:
        best = stage14_targeted.get("best_targeted_signal", {})
        rows.append(
            {
                "level": "targeted_intervention_evidence",
                "status": "validated_negative_control_blocked",
                "oral_question": "Does the strongest multi-site intervention survive coverage and final-token controls?",
                "repo_evidence": (
                    f"Stage-14 targeted decision={stage14_targeted.get('decision', 'missing')}; "
                    f"targeted rows={stage14_targeted.get('n_targeted_effect_rows', 'NA')}; "
                    f"decomposition rows={stage14_targeted.get('n_decomposition_effect_rows', 'NA')}; "
                    f"best layer={best.get('layer', 'NA')}, argmax={best.get('expected_argmax_success_rate', 'NA')}, "
                    f"budget={best.get('mean_signed_budget_effect', 'NA')}."
                ),
                "claim_boundary": "Strong multi-site answer-channel effects are shortcut diagnostics while final-token-only and wrong-channel controls remain active.",
                "repair": "Design a residualized multi-site gate that beats final-token-only and wrong-channel final-token controls.",
            }
        )
    if stage15_residualized:
        best = stage15_residualized.get("best_residualized_signal", {})
        rows.append(
            {
                "level": "residualized_multisite_evidence",
                "status": "validated_no_final_shortcut_negative",
                "oral_question": "After removing direct final-token patching, do policy/query sites still control the typed answer channel?",
                "repo_evidence": (
                    f"Stage-15 decision={stage15_residualized.get('decision', 'missing')}; "
                    f"best residual budget={best.get('residualized_budget_effect', 'NA')}; "
                    f"best residual argmax={best.get('residualized_argmax_success_rate', 'NA')}; "
                    f"residual/raw={best.get('residual_fraction_of_raw_multi_site', 'NA')}."
                ),
                "claim_boundary": "Residualized no-final-token patching is negative for policy-channel mediation under the tested cell/layers.",
                "repair": "Keep Stage-14/15 as final-readout shortcut diagnosis unless a new non-final intervention gate passes.",
            }
        )
    if stage16_readout:
        rows.append(
            {
                "level": "readout_shortcut_generalization",
                "status": (
                    "validated_budget_shortcut_argmax_caveated"
                    if stage16_readout.get("decision")
                    == "stage16_budget_readout_shortcut_generalized_argmax_caveated"
                    else "partial"
                ),
                "oral_question": "Does the final-readout shortcut explanation generalize beyond the one-cell Stage-15 residualized run?",
                "repo_evidence": (
                    f"Stage-16 decision={stage16_readout.get('decision', 'missing')}; "
                    f"complete rows={stage16_readout.get('n_complete_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"budget shortcut={stage16_readout.get('n_budget_shortcut_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"strict shortcut={stage16_readout.get('n_shortcut_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}; "
                    f"residual mediation={stage16_readout.get('n_residual_mediation_gate_passed_rows', 'NA')}/"
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')}."
                ),
                "claim_boundary": "The covered primary cells/layers support a bounded final-readout shortcut mechanism boundary; strict argmax collapse is caveated, and non-final policy/query mediation remains unsupported.",
                "repair": "For a positive internal-causal mechanism claim, find a non-final site that beats final-token-only and wrong-channel controls.",
            }
        )
    rows.extend(
        [
        {
            "level": "reproducibility",
            "status": "aligned",
            "oral_question": "Can the evidence be rebuilt from scripts, manifests, and reports?",
            "repo_evidence": "canonical Stage-4/5/6 scripts, alpha chunk runner, final analyzer, gate generator, and generated CSV/JSON reports",
            "claim_boundary": "Reproducibility covers local Qwen2.5-7B fp16 evidence, not broad model-family generality.",
            "repair": "Keep command paths in paper appendix and readiness pack.",
        },
        {
            "level": "claim_boundary",
            "status": "aligned",
            "oral_question": "Are forbidden claims explicitly blocked in generated artifacts?",
            "repo_evidence": "oral_submission_gate, claim_linter_phrases, reviewer_defense_pack, and this audit",
            "claim_boundary": "Do not merge behavioral, readable, steerable, and causal evidence tiers.",
            "repair": "Run the generated claim linter before manuscript export.",
        },
        {
            "level": "adoption_path",
            "status": "partial",
            "oral_question": "Can another group inherit the object without copying the whole repo?",
            "repo_evidence": "typed_arbitration_required_schema, slice matrix, adoption card",
            "claim_boundary": "Adoption path is an interface spec, not cross-model validation.",
            "repair": "Add at least one independent model-family row before claiming broad benchmark generality.",
        },
        ]
    )
    return rows


def _markdown(
    gate: dict[str, Any],
    alignment_rows: list[dict[str, str]],
    stage5_digest: list[dict[str, Any]],
) -> str:
    cal = gate.get("stage5_final_token_random_calibration", {})
    lines = [
        "# Oral Methodology Alignment Audit",
        "",
        "This audit applies the oral-upgrade alignment pattern to the current repo state. "
        "It separates concept, interface, mechanism, evidence, reproducibility, claim "
        "boundary, and adoption path. The central update is that Stage-5 is complete "
        "and negative for selective causal belief-control under the current final-token "
        "intervention object; the follow-on pivot is a typed controller flip-budget "
        "surface at the answer interface, not a hidden-state causal-controller claim.",
        "",
        "## Verdict",
        "",
        f"- Submission gate: `{gate.get('decision', 'missing')}`",
        f"- Readiness: `{gate.get('readiness', 'missing')}`",
        f"- Stage-5 final decision: `{cal.get('final_decision', 'missing')}`",
        f"- Stage-5 causal cells: `{cal.get('final_n_cell_causal_candidates', 'NA')}/{cal.get('final_n_cell_rows', 'NA')}`",
        f"- Mechanism-object pivot: `{gate.get('selected_mechanism_object', 'missing')}`",
        f"- Pivot readiness: `{gate.get('mechanism_pivot_readiness', 'missing')}`",
        f"- Stage-16 readout shortcut: `{gate.get('stage16_readout_shortcut', {}).get('decision', 'missing')}`",
        "",
        "## Upgraded Thesis",
        "",
        gate.get("reviewer_retellable_thesis", "Missing thesis."),
        "",
        "## Alignment Matrix",
        "",
        "| level | status | oral question | repo evidence | claim boundary | repair |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in alignment_rows:
        lines.append(
            f"| {row['level']} | {row['status']} | {row['oral_question']} | "
            f"{row['repo_evidence']} | {row['claim_boundary']} | {row['repair']} |"
        )
    lines.extend(
        [
            "",
            "## Stage-5 Negative Mechanism Digest",
            "",
            "| diagnostic | status | value | interpretation |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in stage5_digest:
        lines.append(
            f"| {row['diagnostic']} | {row['status']} | {row['value']} | {row['interpretation']} |"
        )
    lines.extend(
        [
            "",
            "## Paper Action",
            "",
            "Write the main paper as behavioral typed arbitration plus a calibrated "
            "mechanism boundary. The Stage-5 result is not a failed side quest; it is "
            "the decisive guardrail showing that readable and margin-steerable "
            "answer-state directions are not automatically selective causal answer "
            "controllers.",
            "",
            "A mechanism oral claim now requires a new object, not another pass through "
            "the same final-token direction gate. The current P0 object is typed "
            "controller competition over answer logits, measured as flip budgets. "
            "Internal causal promotion now requires policy-target channel mediation "
            "or multi-site intervention rules that change those budgets and pass "
            "matched controls.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an oral methodology alignment audit.")
    parser.add_argument(
        "--gate-json",
        default="results/oral_readiness_pack_20260707/oral_submission_gate/oral_submission_gate.json",
    )
    parser.add_argument(
        "--stage5-alpha-summary",
        default=(
            "results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_alpha_summary.csv"
        ),
    )
    parser.add_argument(
        "--stage5-cell-summary",
        default=(
            "results/oral_readiness_pack_20260707/stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_cell_summary.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/oral_submission_gate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gate = _read_json(args.gate_json)
    stage5_digest = _stage5_digest(
        _read_csv(args.stage5_alpha_summary),
        _read_csv(args.stage5_cell_summary),
    )
    alignment_rows = _alignment_rows(gate, stage5_digest)
    output_dir = Path(args.output_dir)
    _write_csv(output_dir / "methodology_alignment_matrix.csv", alignment_rows)
    _write_csv(output_dir / "stage5_negative_mechanism_digest.csv", stage5_digest)
    _write_text(
        output_dir / "methodology_alignment_audit.md",
        _markdown(gate, alignment_rows, stage5_digest),
    )
    print(f"wrote oral methodology alignment audit to {output_dir}")


if __name__ == "__main__":
    main()
