#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable


CELLS = [
    ("L1", 1024),
    ("L1", 2048),
    ("L3", 1024),
    ("L3", 2048),
    ("L3-mis-reality", 1024),
    ("L3-mis-reality", 2048),
]


def _read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _safe_info(info: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in info)


def _safe_alpha(alpha: str) -> str:
    return alpha.replace(".", "p")


def _pid_alive(pid_text: str) -> bool:
    if not pid_text.isdigit():
        return False
    try:
        os.kill(int(pid_text), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _status_for_dir(path: Path) -> str:
    if (path / "query_binding_steering_effects.csv").exists() and (
        path / "query_binding_probe_direction_metrics.json"
    ).exists():
        return "completed"
    queue_logs = list(path.parent.glob(path.name + ".queue.log"))
    if queue_logs:
        text = queue_logs[0].read_text(encoding="utf-8", errors="replace")
        marker = "wait_and_run_command command:"
        if marker in text:
            text = marker + text.split(marker)[-1]
        if "command_exit_code=0" in text:
            return "completed_log_only"
        if "command_exit_code=" in text:
            return "failed"
        if "Loading checkpoint shards" in text or "train extracted" in text:
            return "running_or_interrupted"
        return "waiting"
    return "not_started"


def _merged_ready(path: Path) -> bool:
    required = [
        "query_binding_steering_overview.csv",
        "query_binding_steering_summary.csv",
        "query_binding_steering_effects.csv",
        "query_binding_probe_direction_metrics.json",
    ]
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in required)


def _stage5_status(base_dir: str | Path, alphas: list[str]) -> dict[str, Any]:
    base = Path(base_dir)
    rows = []
    for alpha in alphas:
        alpha_dir = base / f"alpha_{_safe_alpha(alpha)}"
        for info, length in CELLS:
            cell_dir = alpha_dir / f"{_safe_info(info)}_{length}"
            rows.append(
                {
                    "alpha": alpha,
                    "info_level": info,
                    "length": length,
                    "status": _status_for_dir(cell_dir),
                    "path": str(cell_dir),
                }
            )
    status_counts: dict[str, int] = {}
    for row in rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    pid_file = base / "run_calibration_chunks.pid"
    finalizer_pid_file = base / "watch_finalize.pid"
    pid = pid_file.read_text(encoding="utf-8").strip() if pid_file.exists() else ""
    finalizer_pid = (
        finalizer_pid_file.read_text(encoding="utf-8").strip()
        if finalizer_pid_file.exists()
        else ""
    )
    running = next(
        (
            f"alpha={row['alpha']} {row['info_level']} {row['length']}"
            for row in rows
            if row["status"] in {"running_or_interrupted", "waiting"}
        ),
        "",
    )
    merged_alpha_dirs = [
        f"alpha_{_safe_alpha(alpha)}"
        for alpha in alphas
        if _merged_ready(base / f"alpha_{_safe_alpha(alpha)}" / "merged")
    ]
    return {
        "base_dir": str(base),
        "total_cells": len(rows),
        "completed_cells": sum(1 for row in rows if row["status"].startswith("completed")),
        "status_counts": status_counts,
        "runner_pid": pid,
        "runner_alive": _pid_alive(pid),
        "finalizer_pid": finalizer_pid,
        "finalizer_alive": _pid_alive(finalizer_pid),
        "running_or_waiting_cell": running,
        "merged_alpha_dirs": merged_alpha_dirs,
        "n_merged_alpha_dirs": len(merged_alpha_dirs),
    }


def _gate_row(
    gate: str,
    status: str,
    evidence_tier: str,
    source: str,
    allowed: str,
    blocked: str,
    next_action: str,
) -> dict[str, str]:
    return {
        "gate": gate,
        "status": status,
        "evidence_tier": evidence_tier,
        "source": source,
        "allowed_claim": allowed,
        "blocked_claim": blocked,
        "next_action": next_action,
    }


def _decide(
    stage4: dict[str, Any],
    stage5_site: dict[str, Any],
    stage5_final: dict[str, Any],
    stage5_partial: dict[str, Any],
    stage5_status: dict[str, Any],
    stage6: dict[str, Any],
    mechanism_pivot: dict[str, Any],
    stage13: dict[str, Any],
    stage14: dict[str, Any],
    stage14_runner: dict[str, Any],
    stage14_targeted: dict[str, Any],
    stage15_residualized: dict[str, Any],
    stage16_readout: dict[str, Any],
    stage17_component_writer: dict[str, Any],
    stage18_distributed_writer: dict[str, Any],
    stage19_readout_layer_sweep: dict[str, Any],
    stage20_readout_subspace: dict[str, Any],
    stage21_readout_subspace_stability: dict[str, Any],
    stage22_model_family_replication: dict[str, Any],
    stage23_heldout_item_replication: dict[str, Any],
    stage24_answer_simplex_subspace: dict[str, Any],
    stage25_functional_answer_simplex_model_family: dict[str, Any],
    stage26_eligible_functional_answer_simplex: dict[str, Any],
    stage27_scale_threshold_answer_simplex: dict[str, Any],
    stage28_eligible_scale_threshold: dict[str, Any],
    stage29_scale_conditioned_mechanism: dict[str, Any],
    stage30_capacity_threshold_oral_pack: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    stage4_passed = stage4.get("decision") == "probe_positive_patch_negative_dissociation_candidate"
    stage6_passed = stage6.get("decision") == "counterfactual_worlds_broad_behavioral_arbitration"
    answer_state_candidate = (
        stage5_site.get("decision")
        == "answer_state_arbitration_candidate_pending_causal_calibration"
    )
    final_decision = str(stage5_final.get("decision", "missing"))
    partial_decision = str(stage5_partial.get("decision", "missing"))
    final_causal = final_decision == "final_token_random_calibrated_causal_candidate"
    final_margin_only = final_decision == "final_token_random_calibrated_margin_only"
    final_negative = final_decision == "final_token_random_ensemble_not_selective"
    final_missing = not bool(stage5_final)
    final_rows = int(stage5_final.get("n_cell_rows", 0) or 0)
    final_random_calibrated = int(stage5_final.get("n_cell_random_calibrated", 0) or 0)
    final_causal_cells = int(stage5_final.get("n_cell_causal_candidates", 0) or 0)
    final_alpha_rows = int(stage5_final.get("n_alpha_cells", 0) or 0)
    pivot_selected = mechanism_pivot.get("decision") == "typed_controller_flip_budget_surface_selected"
    if final_causal:
        calibration_status = "pass"
    elif final_margin_only:
        calibration_status = "margin_only"
    elif final_negative:
        calibration_status = "not_selective"
    elif stage5_status.get("runner_alive") or stage5_status.get("finalizer_alive"):
        calibration_status = "running"
    else:
        calibration_status = "missing_or_not_started"

    if final_causal and stage4_passed and stage6_passed:
        decision = "narrow_answer_state_mechanism_candidate"
        readiness = "mechanism_oral_candidate_narrow_scope"
        main_blocker = "scope_and_replication_not_core_mechanism_gate"
        paper_action = "promote_narrow_answer_state_arbitration_with_strict_scope"
    elif stage4_passed and stage6_passed:
        decision = "behavioral_arbitration_oral_candidate_with_mechanism_boundary"
        readiness = "oral_shaped_not_mechanism_oral_ready"
        paper_action = "main_text_behavioral_arbitration_plus_mechanism_boundary"
        if final_missing:
            main_blocker = "stage5_final_token_calibration_still_running"
        elif final_margin_only:
            main_blocker = "stage5_argmax_erasure_missing"
        elif final_negative:
            main_blocker = "stage5_final_token_calibration_not_selective"
        else:
            main_blocker = "stage5_final_token_calibration_not_promoted"
    elif stage6_passed:
        decision = "behavioral_arbitration_only_candidate"
        readiness = "behavioral_oral_candidate_mechanism_blocked"
        paper_action = "foreground_stage6_behavioral_axis_and_demote_mechanism"
        main_blocker = "stage4_mechanism_boundary_not_confirmed"
    else:
        decision = "not_oral_ready_gate_blocked"
        readiness = "not_oral_ready"
        paper_action = "repair_core_behavioral_arbitration_before_submission"
        main_blocker = "stage6_behavioral_arbitration_missing"

    if final_causal:
        stage5_final_status = "pass"
        stage5_evidence_tier = "validated_causal_candidate"
        stage5_allowed = (
            "A narrow answer-state arbitration mechanism candidate is allowed under "
            "the calibrated cells named by the final Stage-5 report."
        )
        stage5_next_action = (
            "Replicate the promoted cells and keep scope limited to the calibrated "
            "info-level/context-length families."
        )
        final_boundary_sentence = (
            "Final-token steering passes the calibrated random-direction gate only "
            "inside the reported Stage-5 scope; do not generalize beyond those cells."
        )
    elif final_margin_only:
        stage5_final_status = "partial"
        stage5_evidence_tier = "validated_margin_only"
        stage5_allowed = (
            "Final-token belief-labeled directions move binding margins, but answer "
            "argmax and erasure evidence are insufficient for causal promotion."
        )
        stage5_next_action = (
            "Treat Figure 6/Table 7 as mechanism-boundary evidence; design an "
            "answer-channel intervention if a mechanism paper is still desired."
        )
        final_boundary_sentence = (
            "Final-token steering is margin-positive but not answer-control positive."
        )
    elif final_negative:
        stage5_final_status = "blocked"
        stage5_evidence_tier = "validated_negative_calibration"
        stage5_allowed = (
            "Stage-5 is now a structured negative mechanism-boundary result: "
            f"{final_random_calibrated}/{final_rows} cells clear random-p95 margin "
            f"calibration and {final_causal_cells}/{final_rows} clear all causal gates."
        )
        stage5_next_action = (
            "Use Figure 6/Table 7 as the decisive negative calibration artifact; "
            "do not pursue selective causal belief-control without a new mechanism object."
        )
        if pivot_selected:
            final_boundary_sentence = (
                "The completed final-token random ensemble rejects selective causal "
                "belief-control for the single-direction final-token object; the "
                "follow-on mechanism object is typed controller flip budget at the "
                "answer interface."
            )
        else:
            final_boundary_sentence = (
                "The completed final-token random ensemble rejects selective causal "
                "belief-control under the current intervention object."
            )
    else:
        stage5_final_status = "running"
        stage5_evidence_tier = "not_calibrated"
        stage5_allowed = (
            "A narrow causal answer-state arbitration claim is allowed only if the "
            "final decision is `final_token_random_calibrated_causal_candidate`."
        )
        stage5_next_action = "Let the running queue finish and rerun this submission gate."
        final_boundary_sentence = (
            "Final-token steering remains pending random-direction alpha calibration."
        )
    if final_causal:
        answer_state_next_action = "Use the final calibrated cells to define the narrow answer-state mechanism scope."
        answer_state_evidence_tier = "validated_candidate_site_with_calibrated_scope"
        answer_state_blocked_claim = "Final-token steering generalizes beyond the calibrated Stage-5 cells."
    elif final_missing:
        answer_state_next_action = "Wait for the final random-direction ensemble and alpha sweep."
        answer_state_evidence_tier = "validated_boundary_not_calibrated"
        answer_state_blocked_claim = "Final-token steering is selective causal belief control before random ensemble and alpha sweep."
    else:
        answer_state_next_action = (
            "Keep answer-state arbitration as a candidate site and use final calibration "
            "as the promotion boundary."
        )
        answer_state_evidence_tier = "validated_candidate_site_calibration_blocked"
        answer_state_blocked_claim = "Final-token steering is selective causal belief control without passing final calibration gates."

    rows = [
        _gate_row(
            "stage6_counterfactual_behavioral_arbitration",
            "pass" if stage6_passed else "blocked",
            "validated_behavior",
            "results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/",
            "Counterfactual typed pressure worlds expose policy capture versus semantic retention as a behavioral arbitration axis.",
            "World flips prove an internal causal controller.",
            "Use Figure 7/Table 8 as the behavioral arbitration artifact.",
        ),
        _gate_row(
            "stage4_probe_patch_mechanism_boundary",
            "pass" if stage4_passed else "blocked",
            "validated_mechanism_boundary",
            "results/oral_readiness_pack_20260707/stage4_probe_site_dissociation/",
            "Query-local belief readability dissociates from portable story/query causal rescue.",
            "Task descriptions protect a portable belief-binding representation.",
            "Use as mechanism-boundary evidence, not a representation-protection claim.",
        ),
        _gate_row(
            "stage5_answer_state_candidate",
            "partial" if answer_state_candidate else "blocked",
            answer_state_evidence_tier,
            "results/oral_readiness_pack_20260707/stage5_site_comparison/",
            "Late answer-state steering is a candidate route and is much stronger than query-binding steering.",
            answer_state_blocked_claim,
            answer_state_next_action,
        ),
        _gate_row(
            "stage5_final_token_random_calibration",
            stage5_final_status,
            stage5_evidence_tier,
            (
                "results/oral_readiness_pack_20260707/"
                "stage5_final_token_random_ensemble_alpha_sweep/"
            ),
            stage5_allowed,
            "Selective causal belief-control without cell-level random calibration, argmax, and erasure gates.",
            stage5_next_action,
        ),
    ]
    if pivot_selected:
        rows.append(
            _gate_row(
                "mechanism_object_pivot_typed_flip_budget",
                "p0_validated",
                "validated_answer_interface_mechanism_object",
                "results/oral_readiness_pack_20260707/mechanism_object_pivot/",
                (
                    "Typed controller flip budgets quantify the answer-interface cost "
                    "of switching from semantic belief selection to policy/reality/"
                    "other-agent/object channels."
                ),
                "The flip-budget surface proves an internal hidden-state causal controller.",
                (
                    "Use Figure 8/Table 11 as the new mechanism-object artifact; "
                    "promote internal causality only after policy-channel or multi-site "
                    "interventions change flip budgets beyond matched controls."
                ),
            )
        )
    if stage13:
        rows.append(
            _gate_row(
                "stage13_flip_budget_failure_audit",
                "pass" if stage13.get("decision") == "stage5_failure_budget_explained_p0" else "partial",
                "validated_no_gpu_budget_bridge",
                "results/oral_readiness_pack_20260707/stage13_flip_budget_failure_audit/",
                (
                    "The Stage-5 negative result is explained as budget non-crossing: "
                    f"{stage13.get('n_budget_explained_failures', 'NA')}/"
                    f"{stage13.get('n_join_rows', 'NA')} failed cells are budget-explained."
                ),
                "A no-GPU budget audit proves internal hidden-state causality.",
                "Use Figure 9/Table 12 as the bridge from negative calibration to the Stage-14 intervention protocol.",
            )
        )
    if stage14:
        rows.append(
            _gate_row(
                "stage14_flip_budget_intervention_protocol",
                "protocol_ready",
                "implemented_protocol_no_gpu_results",
                "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/",
                (
                    "The repo contains an executable P1 intervention manifest with "
                    f"{stage14.get('n_manifest_rows', 'NA')} rows and "
                    f"{stage14.get('n_negative_control_rows', 'NA')} negative-control rows."
                ),
                "Policy-channel mediation or multi-site controller causality has been demonstrated.",
                "Run the manifest before any internal-causal mechanism claim.",
            )
        )
    if stage14_runner:
        rows.append(
            _gate_row(
                "stage14_runner_readiness",
                "smoke" if stage14_runner.get("n_real_smoke_passed_gate_rows", 0) == 0 else "partial",
                "runner_ready_real_smoke_not_paper_evidence",
                "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage14_runner_readiness_audit.md",
                (
                    "Stage-14 now has a compiled execution plan with "
                    f"{stage14_runner.get('n_execution_rows', 'NA')} rows, full mock "
                    f"runner coverage over {stage14_runner.get('n_mock_effect_rows', 'NA')} rows, "
                    f"and {stage14_runner.get('n_real_smoke_effect_rows', 'NA')} real 7B smoke rows."
                ),
                "The Stage-14 runner smoke demonstrates policy-channel or multi-site causality.",
                "Run full Stage-14 rows at causal-path-valid layers before promotion.",
            )
        )
    if stage14_targeted:
        best_signal = stage14_targeted.get("best_targeted_signal", {})
        rows.append(
            _gate_row(
                "stage14_targeted_expansion",
                "blocked"
                if stage14_targeted.get("decision")
                == "stage14_targeted_not_promoted_final_token_shortcut"
                else "partial",
                stage14_targeted.get(
                    "readiness", "validated_real_intervention_negative_control_blocked"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage14_targeted_expansion_audit.md"
                ),
                (
                    "Stage-14 now has coverage-valid real targeted rows: "
                    f"{stage14_targeted.get('n_targeted_effect_rows', 'NA')} targeted "
                    f"rows plus {stage14_targeted.get('n_decomposition_effect_rows', 'NA')} "
                    "final-token-only decomposition rows. The best multi-site signal "
                    f"at layer {best_signal.get('layer', 'NA')} has argmax success "
                    f"{best_signal.get('expected_argmax_success_rate', 'NA')} but fails "
                    "the mismatched/final-token control boundary."
                ),
                (
                    "Coverage-valid multi-site effects prove policy-channel mediation "
                    "or multi-site controller causality."
                ),
                (
                    "Design a residualized multi-site gate that beats same-source "
                    "final-token-only and wrong-channel final-token controls, or demote "
                    "the mechanism section to structured shortcut diagnosis."
                ),
            )
        )
    if stage15_residualized:
        best_residual = stage15_residualized.get("best_residualized_signal", {})
        rows.append(
            _gate_row(
                "stage15_residualized_multisite",
                "blocked"
                if stage15_residualized.get("decision")
                == "stage15_residualized_multisite_not_promoted"
                else "partial",
                stage15_residualized.get(
                    "readiness", "validated_real_residualized_intervention_outputs"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage15_residualized_multisite_audit.md"
                ),
                (
                    "Stage-15 removes the direct final-token patch and tests "
                    "`description_last+query_binding` residualized multi-site control. "
                    f"The best residualized signal has budget effect "
                    f"{best_residual.get('residualized_budget_effect', 'NA')} and "
                    f"argmax success {best_residual.get('residualized_argmax_success_rate', 'NA')}, "
                    f"only {best_residual.get('residual_fraction_of_raw_multi_site', 'NA')} "
                    "of the raw multi-site effect."
                ),
                (
                    "Non-final policy/query sites mediate typed answer control after "
                    "removing the final-token shortcut."
                ),
                (
                    "Keep the mechanism section as final-readout shortcut diagnosis "
                    "unless a new residualized intervention beats final-token-only and "
                    "wrong-channel controls."
                ),
            )
        )
    if stage16_readout:
        rows.append(
            _gate_row(
                "stage16_readout_shortcut_generalization",
                (
                    "pass_budget_argmax_caveated"
                    if stage16_readout.get("decision")
                    == "stage16_budget_readout_shortcut_generalized_argmax_caveated"
                    else "pass"
                    if stage16_readout.get("decision")
                    == "stage16_strict_readout_shortcut_generalized"
                    else "partial"
                ),
                stage16_readout.get(
                    "readiness", "validated_real_budget_shortcut_with_argmax_caveat"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage16_readout_shortcut_audit.md"
                ),
                (
                    "Stage-16 generalizes the final-readout shortcut boundary across "
                    f"{stage16_readout.get('n_cell_layer_rows', 'NA')} cell-layer rows: "
                    f"{stage16_readout.get('n_budget_shortcut_gate_passed_rows', 'NA')} "
                    "budget shortcut rows pass, "
                    f"{stage16_readout.get('n_shortcut_gate_passed_rows', 'NA')} strict "
                    "argmax shortcut rows pass, and "
                    f"{stage16_readout.get('n_residual_mediation_gate_passed_rows', 'NA')} "
                    "residual mediation rows pass."
                ),
                (
                    "Raw multi-site intervention proves policy-channel mediation after "
                    "the direct final-readout shortcut is removed."
                ),
                (
                    "Promote a bounded final-readout shortcut mechanism boundary; keep "
                    "the strict argmax-collapse caveat visible and do not claim non-final "
                    "policy/query mediation."
                ),
            )
        )
    if stage17_component_writer:
        stage17_decision = stage17_component_writer.get("decision", "")
        if stage17_decision == "stage17_component_writer_generalized_candidate":
            stage17_status = "pass"
        elif stage17_decision == "stage17_component_writer_partial_candidate":
            stage17_status = "partial"
        elif stage17_decision == "stage17_component_writer_not_localized":
            stage17_status = "blocked_negative"
        else:
            stage17_status = "running_or_incomplete"
        best_writer = stage17_component_writer.get("best_component_writer_row", {})
        rows.append(
            _gate_row(
                "stage17_component_writer",
                stage17_status,
                stage17_component_writer.get(
                    "readiness", "partial_or_smoke_component_writer_outputs"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage17_component_writer_audit.md"
                ),
                (
                    "Stage-17 moves one level upstream from the Stage-16 final-readout "
                    "shortcut by patching final-token self-attention and MLP outputs. "
                    f"It currently has {stage17_component_writer.get('n_component_rows', 'NA')} "
                    "component rows and "
                    f"{stage17_component_writer.get('n_component_writer_gate_passed_rows', 'NA')} "
                    "component-writer gate-passed rows; best component is "
                    f"{best_writer.get('component', 'NA')} at layer "
                    f"{best_writer.get('layer', 'NA')}."
                ),
                (
                    "A final-token component-writer candidate proves broad internal "
                    "belief control or non-final policy/query mediation."
                ),
                (
                    "Promote only named covered component/cell/layer rows that "
                    "reproduce Stage-16 final-token-only effects and beat matched "
                    "wrong-channel component controls; otherwise pivot to distributed "
                    "or multilayer final-token writer hypotheses."
                ),
            )
        )
    if stage18_distributed_writer:
        stage18_decision = stage18_distributed_writer.get("decision", "")
        if stage18_decision == "stage18_distributed_writer_generalized_candidate":
            stage18_status = "pass"
        elif stage18_decision == "stage18_distributed_writer_partial_candidate":
            stage18_status = "partial"
        elif stage18_decision == "stage18_distributed_writer_not_found":
            stage18_status = "blocked_negative"
        elif stage18_decision == "stage18_mock_distributed_audit_passed_not_evidence":
            stage18_status = "mock"
        else:
            stage18_status = "running_or_incomplete"
        best_distributed = stage18_distributed_writer.get("best_distributed_writer_row", {})
        rows.append(
            _gate_row(
                "stage18_distributed_writer",
                stage18_status,
                stage18_distributed_writer.get(
                    "readiness", "partial_or_smoke_distributed_writer_outputs"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage18_distributed_writer_audit.md"
                ),
                (
                    "Stage-18 tests whether the final-readout shortcut is written by "
                    "a distributed final-token branch/layer bundle rather than a "
                    "single component. It currently has "
                    f"{stage18_distributed_writer.get('n_bundle_rows', 'NA')} bundle rows and "
                    f"{stage18_distributed_writer.get('n_distributed_writer_gate_passed_rows', 'NA')} "
                    "distributed-writer gate-passed rows; best bundle is "
                    f"{best_distributed.get('component_bundle', 'NA')}."
                ),
                (
                    "A distributed final-token writer candidate proves broad internal "
                    "belief control, model-general causality, or non-final policy/query "
                    "mediation."
                ),
                (
                    "Promote only named covered bundle/cell rows that reproduce "
                    "Stage-16 final-token-only effects, beat wrong-channel bundle "
                    "controls, and beat Stage-17 single-component references when "
                    "coverage exists."
                ),
            )
        )

    if stage19_readout_layer_sweep:
        stage19_decision = stage19_readout_layer_sweep.get("decision", "")
        if stage19_decision == "stage19_late_readout_path_generalized_candidate":
            stage19_status = "pass"
        elif stage19_decision in {
            "stage19_late_readout_path_partial_candidate",
            "stage19_readout_layer_path_partial_candidate",
        }:
            stage19_status = "partial"
        elif stage19_decision == "stage19_readout_layer_path_not_found":
            stage19_status = "blocked_negative"
        elif stage19_decision == "stage19_mock_readout_layer_audit_passed_not_evidence":
            stage19_status = "mock"
        else:
            stage19_status = "running_or_incomplete"
        best_readout = stage19_readout_layer_sweep.get("best_readout_layer_row", {})
        rows.append(
            _gate_row(
                "stage19_readout_layer_sweep",
                stage19_status,
                stage19_readout_layer_sweep.get(
                    "readiness", "partial_or_running_readout_layer_sweep"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage19_readout_layer_sweep_audit.md"
                ),
                (
                    "Stage-19 tests whether the final-readout shortcut is a selective "
                    "layerwise final-token residual/readout path after Stage-17 and "
                    "Stage-18 failed to localize a branch or bundle writer. It currently "
                    f"has {stage19_readout_layer_sweep.get('n_cell_layer_rows', 'NA')} "
                    "cell-layer rows and "
                    f"{stage19_readout_layer_sweep.get('n_readout_layer_gate_passed_rows', 'NA')} "
                    "readout-layer gate-passed rows; best layer is "
                    f"{best_readout.get('layer', 'NA')} for "
                    f"{best_readout.get('candidate_cell_id', 'NA')}."
                ),
                (
                    "A Stage-19 layer sweep proves broad internal belief control, "
                    "non-final policy/query mediation, or a complete component writer "
                    "localization."
                ),
                (
                    "Promote only named covered final-token readout layer rows that "
                    "reproduce Stage-16 budget movement, cross the typed argmax gate, "
                    "stay low-leak, and beat same-layer wrong-channel final-token controls."
                ),
            )
        )

    if stage20_readout_subspace:
        stage20_decision = stage20_readout_subspace.get("decision", "")
        if stage20_decision == "stage20_readout_subspace_generalized_candidate":
            stage20_status = "pass"
        elif stage20_decision == "stage20_readout_subspace_partial_candidate":
            stage20_status = "partial"
        elif stage20_decision == "stage20_readout_subspace_not_found":
            stage20_status = "blocked_negative"
        elif stage20_decision == "stage20_mock_readout_subspace_audit_passed_not_evidence":
            stage20_status = "mock"
        else:
            stage20_status = "running_or_incomplete"
        best_subspace = stage20_readout_subspace.get("best_readout_subspace_row", {})
        rows.append(
            _gate_row(
                "stage20_readout_subspace",
                stage20_status,
                stage20_readout_subspace.get(
                    "readiness", "partial_or_running_readout_subspace_audit"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage20_readout_subspace_audit.md"
                ),
                (
                    "Stage-20 tests whether Stage-19 whole-hidden readout-layer "
                    "candidates are mediated by a typed answer-logit contrast subspace. "
                    f"It currently has {stage20_readout_subspace.get('n_cell_layer_rows', 'NA')} "
                    "cell-layer rows and "
                    f"{stage20_readout_subspace.get('n_readout_subspace_gate_passed_rows', 'NA')} "
                    "readout-subspace gate-passed rows; best row is "
                    f"{best_subspace.get('candidate_cell_id', 'NA')} layer "
                    f"{best_subspace.get('layer', 'NA')}."
                ),
                (
                    "A Stage-20 subspace gate proves broad internal belief control, "
                    "non-final policy/query mediation, or complete writer localization."
                ),
                (
                    "Promote only named covered readout-subspace rows that reproduce "
                    "Stage-19 whole-hidden budget movement, cross the typed argmax gate, "
                    "stay low-leak, and beat orthogonal, random, and wrong-channel controls."
                ),
            )
        )

    if stage21_readout_subspace_stability:
        stage21_decision = stage21_readout_subspace_stability.get("decision", "")
        if stage21_decision == "stage21_all_stage20_candidates_item_stable":
            stage21_status = "pass"
        elif stage21_decision == "stage21_partial_item_stable_readout_subspace_candidates":
            stage21_status = "partial"
        elif stage21_decision == "stage21_stage20_candidates_fragile_under_item_bootstrap":
            stage21_status = "fragile_boundary"
        elif stage21_decision == "stage21_not_applicable_no_stage20_candidates":
            stage21_status = "not_applicable"
        else:
            stage21_status = "running_or_incomplete"
        best_stability = stage21_readout_subspace_stability.get("best_stability_row", {})
        rows.append(
            _gate_row(
                "stage21_readout_subspace_stability",
                stage21_status,
                stage21_readout_subspace_stability.get(
                    "readiness", "partial_or_missing_readout_subspace_stability"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage21_readout_subspace_stability_audit.md"
                ),
                (
                    "Stage-21 bootstraps Stage-20 item-level effects and runs "
                    "leave-one-out drops to check whether named readout-subspace "
                    "rows are stable rather than item-dominated. It currently has "
                    f"{stage21_readout_subspace_stability.get('n_stage20_gate_passed_rows', 'NA')} "
                    "Stage-20 gate-passed rows and "
                    f"{stage21_readout_subspace_stability.get('n_bootstrap_stable_rows', 'NA')} "
                    "bootstrap-stable rows; best row is "
                    f"{best_stability.get('candidate_cell_id', 'NA')} layer "
                    f"{best_stability.get('layer', 'NA')}."
                ),
                (
                    "A Stage-21 bootstrap stability gate proves model-family generality, "
                    "broad internal belief control, non-final policy/query mediation, "
                    "or complete writer localization."
                ),
                (
                    "Promote only named Stage-20 rows that remain stable under item "
                    "bootstrap, leave-one-out, and single-item dominance gates."
                ),
            )
        )

    if stage22_model_family_replication:
        stage22_decision = stage22_model_family_replication.get("decision", "")
        if stage22_decision == "stage22_model_family_subspace_replicated_all_named_rows":
            stage22_status = "pass"
        elif stage22_decision == "stage22_model_family_subspace_replicated_partial":
            stage22_status = "partial"
        elif stage22_decision == "stage22_model_family_subspace_not_replicated":
            stage22_status = "blocked_negative"
        elif stage22_decision == "stage22_mock_model_family_replication_passed_not_evidence":
            stage22_status = "mock"
        else:
            stage22_status = "running_or_incomplete"
        best_replication = stage22_model_family_replication.get("best_replication_row", {})
        rows.append(
            _gate_row(
                "stage22_model_family_replication",
                stage22_status,
                stage22_model_family_replication.get(
                    "readiness", "partial_or_missing_model_family_replication"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage22_model_family_replication_audit.md"
                ),
                (
                    "Stage-22 tests whether Stage-21 item-stable named "
                    "readout-subspace rows replicate on a second model scale. It "
                    f"currently has {stage22_model_family_replication.get('n_cell_layer_rows', 'NA')} "
                    "cell-layer rows and "
                    f"{stage22_model_family_replication.get('n_model_family_replication_gate_passed_rows', 'NA')} "
                    "replication gate-passed rows for "
                    f"{stage22_model_family_replication.get('replication_model', 'NA')}; "
                    "best row is "
                    f"{best_replication.get('candidate_cell_id', 'NA')} layer "
                    f"{best_replication.get('layer', 'NA')}."
                ),
                (
                    "A Stage-22 second-scale replication proves broad model-family "
                    "generality, broad internal belief control, non-final policy/query "
                    "mediation, or complete writer localization."
                ),
                (
                    "Promote only named rows that replicate on the specified second "
                    "model scale while beating orthogonal, random, and wrong-channel controls."
                ),
            )
        )

    if stage23_heldout_item_replication:
        stage23_decision = stage23_heldout_item_replication.get("decision", "")
        if stage23_decision == "stage23_heldout_item_subspace_replicated_all_named_rows":
            stage23_status = "pass"
        elif stage23_decision == "stage23_heldout_item_subspace_replicated_partial":
            stage23_status = "partial"
        elif stage23_decision == "stage23_heldout_item_subspace_not_replicated":
            stage23_status = "blocked_negative"
        elif stage23_decision == "stage23_mock_heldout_item_replication_passed_not_evidence":
            stage23_status = "mock"
        else:
            stage23_status = "running_or_incomplete"
        best_heldout = stage23_heldout_item_replication.get("best_heldout_item_row", {})
        rows.append(
            _gate_row(
                "stage23_heldout_item_replication",
                stage23_status,
                stage23_heldout_item_replication.get(
                    "readiness", "partial_or_missing_heldout_item_replication"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage23_heldout_item_replication_audit.md"
                ),
                (
                    "Stage-23 tests whether Stage-21 item-stable named "
                    "readout-subspace rows replicate on held-out items for the "
                    "same reference model. It currently has "
                    f"{stage23_heldout_item_replication.get('n_cell_layer_rows', 'NA')} "
                    "cell-layer rows and "
                    f"{stage23_heldout_item_replication.get('n_heldout_item_replication_gate_passed_rows', 'NA')} "
                    "held-out replication gate-passed rows for split "
                    f"{stage23_heldout_item_replication.get('heldout_split', 'NA')}; "
                    "best row is "
                    f"{best_heldout.get('candidate_cell_id', 'NA')} layer "
                    f"{best_heldout.get('layer', 'NA')}."
                ),
                (
                    "A Stage-23 held-out item replication proves broad model-family "
                    "generality, broad internal belief control, non-final policy/query "
                    "mediation, or complete writer localization."
                ),
                (
                    "Promote only named rows that replicate on held-out same-model "
                    "items while beating orthogonal, random, and wrong-channel controls; "
                    "keep Stage-22 model-family boundaries separate."
                ),
            )
        )

    if stage24_answer_simplex_subspace:
        stage24_decision = stage24_answer_simplex_subspace.get("decision", "")
        if stage24_decision == "stage24_answer_simplex_subspace_replicated_all_named_rows":
            stage24_status = "pass"
        elif stage24_decision == "stage24_answer_simplex_subspace_replicated_partial":
            stage24_status = "partial"
        elif stage24_decision == "stage24_answer_simplex_subspace_not_replicated":
            stage24_status = "blocked_negative"
        elif stage24_decision == "stage24_mock_answer_simplex_subspace_passed_not_evidence":
            stage24_status = "mock"
        else:
            stage24_status = "running_or_incomplete"
        best_simplex = stage24_answer_simplex_subspace.get("best_answer_simplex_row", {})
        rows.append(
            _gate_row(
                "stage24_answer_simplex_subspace",
                stage24_status,
                stage24_answer_simplex_subspace.get(
                    "readiness", "partial_or_missing_answer_simplex_subspace"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage24_answer_simplex_subspace_audit.md"
                ),
                (
                    "Stage-24 tests whether Stage-23 held-out replicated named rows "
                    "survive a typed answer-simplex subspace rather than a single "
                    "target-vs-current-competitor readout direction. It currently has "
                    f"{stage24_answer_simplex_subspace.get('n_cell_layer_rows', 'NA')} "
                    "cell-layer rows and "
                    f"{stage24_answer_simplex_subspace.get('n_answer_simplex_subspace_gate_passed_rows', 'NA')} "
                    "answer-simplex gate-passed rows; best row is "
                    f"{best_simplex.get('candidate_cell_id', 'NA')} layer "
                    f"{best_simplex.get('layer', 'NA')}."
                ),
                (
                    "A Stage-24 answer-simplex subspace proves broad model-family "
                    "generality, broad internal belief control, non-final policy/query "
                    "mediation, or complete writer localization."
                ),
                (
                    "Promote only named rows that replicate through the answer-simplex "
                    "target subspace while beating orthogonal, random-subspace, and "
                    "wrong-channel controls."
                ),
            )
        )

    if stage25_functional_answer_simplex_model_family:
        stage25_decision = stage25_functional_answer_simplex_model_family.get("decision", "")
        if (
            stage25_decision
            == "stage25_functional_answer_simplex_model_family_replicated_all_named_rows"
        ):
            stage25_status = "pass"
        elif (
            stage25_decision
            == "stage25_functional_answer_simplex_model_family_replicated_partial"
        ):
            stage25_status = "partial"
        elif (
            stage25_decision
            == "stage25_functional_answer_simplex_model_family_not_replicated"
        ):
            stage25_status = "blocked_negative"
        elif stage25_decision == "stage25_mock_functional_model_family_passed_not_evidence":
            stage25_status = "mock"
        else:
            stage25_status = "running_or_incomplete"
        best_functional = stage25_functional_answer_simplex_model_family.get(
            "best_functional_answer_simplex_row", {}
        )
        rows.append(
            _gate_row(
                "stage25_functional_answer_simplex_model_family",
                stage25_status,
                stage25_functional_answer_simplex_model_family.get(
                    "readiness", "partial_or_missing_functional_model_family_replication"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage25_functional_answer_simplex_model_family_audit.md"
                ),
                (
                    "Stage-25 tests whether Stage-24 named answer-simplex rows "
                    "functionally transfer to a second model scale after Stage-22 "
                    "fixed-layer transfer failed. It currently has "
                    f"{stage25_functional_answer_simplex_model_family.get('n_source_rows', 'NA')} "
                    "source rows and "
                    f"{stage25_functional_answer_simplex_model_family.get('n_functional_model_family_gate_passed_rows', 'NA')} "
                    "functional transfer gate-passed rows for "
                    f"{stage25_functional_answer_simplex_model_family.get('replication_model', 'NA')}; "
                    "best row is "
                    f"{best_functional.get('candidate_cell_id', 'NA')} reference layer "
                    f"{best_functional.get('reference_layer', 'NA')} at functional layer "
                    f"{best_functional.get('functional_layer', 'NA')}."
                ),
                (
                    "A Stage-25 functional answer-simplex transfer pass proves broad "
                    "model-family generality, broad internal belief control, non-final "
                    "policy/query mediation, or complete writer localization."
                ),
                (
                    "Promote only named functional transfer rows on the specified "
                    "second model scale; keep fixed-layer Stage-22 and functional "
                    "Stage-25 claims separate."
                ),
            )
        )

    if stage26_eligible_functional_answer_simplex:
        stage26_decision = stage26_eligible_functional_answer_simplex.get("decision", "")
        if (
            stage26_decision
            == "stage26_eligible_functional_answer_simplex_replicated_all_named_rows"
        ):
            stage26_status = "pass"
        elif (
            stage26_decision
            == "stage26_eligible_functional_answer_simplex_replicated_partial"
        ):
            stage26_status = "partial"
        elif stage26_decision == "stage26_eligible_functional_answer_simplex_not_replicated":
            stage26_status = "blocked_negative"
        else:
            stage26_status = "running_or_incomplete"
        best_eligible = stage26_eligible_functional_answer_simplex.get(
            "best_eligible_functional_row", {}
        )
        rows.append(
            _gate_row(
                "stage26_eligible_functional_answer_simplex",
                stage26_status,
                stage26_eligible_functional_answer_simplex.get(
                    "readiness", "partial_or_missing_eligible_functional_transfer"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage26_eligible_functional_answer_simplex_audit.md"
                ),
                (
                    "Stage-26 checks whether Stage-25 failed merely because the "
                    "replication model lacked behaviorally eligible rows. It currently "
                    f"has {stage26_eligible_functional_answer_simplex.get('n_source_rows', 'NA')} "
                    "source rows and "
                    f"{stage26_eligible_functional_answer_simplex.get('n_eligible_functional_gate_passed_rows', 'NA')} "
                    "eligible functional gate-passed rows; best row is "
                    f"{best_eligible.get('candidate_cell_id', 'NA')} reference layer "
                    f"{best_eligible.get('reference_layer', 'NA')} at functional layer "
                    f"{best_eligible.get('functional_layer', 'NA')}."
                ),
                (
                    "An eligible-only Stage-26 reanalysis proves broad model-family "
                    "transfer or internal belief control."
                ),
                (
                    "Use only as a rescue-audit boundary for Stage-25; it cannot "
                    "promote model-family claims without a real positive transfer gate."
                ),
            )
        )

    if stage27_scale_threshold_answer_simplex:
        stage27_decision = stage27_scale_threshold_answer_simplex.get("decision", "")
        if stage27_decision == "stage27_scale_threshold_answer_simplex_replicated_all_named_rows":
            stage27_status = "pass"
        elif stage27_decision == "stage27_scale_threshold_answer_simplex_replicated_partial":
            stage27_status = "partial"
        elif stage27_decision == "stage27_scale_threshold_answer_simplex_not_replicated":
            stage27_status = "blocked_negative"
        elif (
            stage27_decision
            == "stage27_scale_threshold_answer_simplex_plan_ready_model_artifact_blocked"
        ):
            stage27_background_status = stage29_scale_conditioned_mechanism.get(
                "stage27_background_status", {}
            )
            if (
                str(stage27_background_status.get("status", "")).startswith(
                    "background_no_xet_queue_running"
                )
            ):
                stage27_status = "background_no_xet_queue_not_audited"
            else:
                stage27_status = "blocked_model_artifact"
        elif stage27_decision == "stage27_mock_scale_threshold_passed_not_evidence":
            stage27_status = "mock"
        elif stage27_decision == "stage27_scale_threshold_answer_simplex_plan_ready":
            stage27_status = "plan_ready"
        else:
            stage27_status = "running_or_incomplete"
        best_scale = stage27_scale_threshold_answer_simplex.get(
            "best_functional_answer_simplex_row", {}
        )
        if best_scale:
            best_scale_sentence = (
                "best audited row is "
                f"{best_scale.get('candidate_cell_id', 'NA')} reference layer "
                f"{best_scale.get('reference_layer', 'NA')} at functional layer "
                f"{best_scale.get('functional_layer', 'NA')}."
            )
        else:
            stage27_background_status = stage29_scale_conditioned_mechanism.get(
                "stage27_background_status", {}
            )
            if stage27_background_status.get("note"):
                best_scale_sentence = (
                    "no audited real row exists yet; "
                    f"{stage27_background_status.get('note')}"
                )
            else:
                best_scale_sentence = "no audited real row exists yet."
        rows.append(
            _gate_row(
                "stage27_scale_threshold_answer_simplex",
                stage27_status,
                stage27_scale_threshold_answer_simplex.get(
                    "readiness", "partial_or_missing_scale_threshold_mapping"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage27_scale_threshold_answer_simplex_plan.md"
                ),
                (
                    "Stage-27 tests whether the Stage-24 named answer-simplex rows "
                    "appear at an intermediate model scale after 1.5B fixed, "
                    "functional, and eligible-only transfer gates failed. It currently "
                    f"has {stage27_scale_threshold_answer_simplex.get('n_execution_rows', stage27_scale_threshold_answer_simplex.get('n_layer_rows', 'NA'))} "
                    "planned or audited rows for "
                    f"{stage27_scale_threshold_answer_simplex.get('scale_model', stage27_scale_threshold_answer_simplex.get('replication_model', 'NA'))}; "
                    f"{best_scale_sentence}"
                ),
                (
                    "A Stage-27 pass proves broad model-family transfer, broad "
                    "internal belief control, non-final policy/query mediation, or "
                    "complete writer localization."
                ),
                (
                    "Use Stage-27 only as scale-threshold mapping: a pass promotes "
                    "named intermediate-scale functional rows; a negative result "
                    "strengthens the scale-conditioned boundary; a missing model "
                    "artifact is blocked, not evidence."
                ),
            )
        )

    if stage28_eligible_scale_threshold:
        stage28_decision = stage28_eligible_scale_threshold.get("decision", "")
        if stage28_decision == "stage28_eligible_scale_threshold_replicated_all_named_rows":
            stage28_status = "pass"
        elif stage28_decision == "stage28_eligible_scale_threshold_replicated_partial":
            stage28_status = "partial"
        elif stage28_decision == "stage28_eligible_scale_threshold_not_replicated":
            stage28_status = "blocked_negative"
        elif stage28_decision == "stage28_eligible_scale_threshold_waiting_for_stage27_run":
            stage28_status = "blocked_waiting_for_stage27"
        else:
            stage28_status = "running_or_incomplete"
        best_scale_eligible = stage28_eligible_scale_threshold.get(
            "best_eligible_functional_row", {}
        )
        if best_scale_eligible:
            best_scale_eligible_sentence = (
                "best row is "
                f"{best_scale_eligible.get('candidate_cell_id', 'NA')} reference layer "
                f"{best_scale_eligible.get('reference_layer', 'NA')} at functional layer "
                f"{best_scale_eligible.get('functional_layer', 'NA')}."
            )
        else:
            best_scale_eligible_sentence = "no eligible audited row exists yet."
        rows.append(
            _gate_row(
                "stage28_eligible_scale_threshold",
                stage28_status,
                stage28_eligible_scale_threshold.get(
                    "readiness", "partial_or_missing_eligible_scale_threshold"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage28_eligible_scale_threshold_audit.md"
                ),
                (
                    "Stage-28 checks whether a Stage-27 intermediate-scale negative "
                    "is merely caused by item/layer cases without enough remaining "
                    "target flip budget. It currently has "
                    f"{stage28_eligible_scale_threshold.get('n_source_rows', 'NA')} "
                    "source rows and "
                    f"{stage28_eligible_scale_threshold.get('n_eligible_functional_gate_passed_rows', 'NA')} "
                    f"eligible scale-threshold gate-passed rows; {best_scale_eligible_sentence}"
                ),
                (
                    "An eligible-only Stage-28 reanalysis proves broad model-family "
                    "transfer or internal belief control."
                ),
                (
                    "Use only as the eligible-row rescue audit for Stage-27; it "
                    "cannot promote scale-threshold claims without completed Stage-27 "
                    "effect rows."
                ),
            )
        )

    if stage29_scale_conditioned_mechanism:
        stage29_decision = stage29_scale_conditioned_mechanism.get("decision", "")
        if stage29_decision == "stage29_scale_threshold_candidate_with_intermediate_positive":
            stage29_status = "intermediate_positive_synthesis"
        elif stage29_decision == "stage29_scale_conditioned_boundary_completed_intermediate_negative":
            stage29_status = "completed_scale_boundary_synthesis"
        elif stage29_decision == "stage29_scale_conditioned_boundary_waiting_for_stage28":
            stage29_status = "waiting_for_stage28"
        elif (
            stage29_decision
            == "stage29_scale_conditioned_boundary_synthesis_pending_intermediate_scale"
        ):
            stage29_status = "oral_shaped_pending_stage27"
        else:
            stage29_status = "running_or_incomplete"
        rows.append(
            _gate_row(
                "stage29_scale_conditioned_mechanism_synthesis",
                stage29_status,
                stage29_scale_conditioned_mechanism.get(
                    "readiness", "partial_or_missing_scale_conditioned_synthesis"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage29_scale_conditioned_mechanism_audit.md"
                ),
                (
                    "Stage-29 synthesizes the scale-conditioned mechanism boundary: "
                    "Stage-23/24 provide 7B named answer-interface positives, "
                    "Stage-22/25/26 provide controlled 1.5B negative boundaries, "
                    "and Stage-27/28 resolve the intermediate-scale gates when their "
                    "audits are complete. "
                    f"Decision is {stage29_decision or 'missing'}."
                ),
                (
                    "A Stage-29 synthesis proves broad model-family transfer, broad "
                    "internal belief control, complete writer localization, or an "
                    "unbounded statement about all smaller models or families."
                ),
                (
                    "Use Stage-29 as the paper-facing scale-conditioned mechanism "
                    "boundary object, with the Stage-27/28 audited outcome fixing the "
                    "intermediate-scale claim boundary."
                ),
            )
        )

    if stage30_capacity_threshold_oral_pack:
        stage30_decision = stage30_capacity_threshold_oral_pack.get("decision", "")
        if stage30_decision == "stage30_capacity_threshold_oral_pack_ready":
            stage30_status = "paper_facing_oral_contribution_ready"
        elif stage30_decision == "stage30_capacity_threshold_oral_pack_incomplete":
            stage30_status = "incomplete"
        else:
            stage30_status = "running_or_incomplete"
        rows.append(
            _gate_row(
                "stage30_capacity_threshold_oral_pack",
                stage30_status,
                stage30_capacity_threshold_oral_pack.get(
                    "readiness", "partial_or_missing_capacity_threshold_pack"
                ),
                (
                    "results/oral_readiness_pack_20260707/"
                    "stage14_flip_budget_intervention_protocol/"
                    "stage30_capacity_threshold_oral_pack_audit.md"
                ),
                (
                    "Stage-30 turns the completed Stage-23 to Stage-29 evidence into "
                    "the paper-facing oral mechanism object: capacity-thresholded "
                    "answer-interface geometry, with 7B named positives and tested "
                    "1.5B/3B negative boundaries under fixed, functional, and "
                    "eligible-only controls."
                ),
                (
                    "Stage-30 proves broad model-family transfer, broad internal "
                    "belief control, non-final policy/query mediation, complete writer "
                    "localization, or that all smaller models lack related geometry."
                ),
                (
                    "Use Stage-30 as the latest mechanism-section framing: a controlled "
                    "scale-conditioned boundary map, not an internal-causal controller claim."
                ),
            )
        )

    stage30_ready = (
        stage30_capacity_threshold_oral_pack.get("decision")
        == "stage30_capacity_threshold_oral_pack_ready"
    )
    stage28_positive = stage28_eligible_scale_threshold.get("decision") in {
        "stage28_eligible_scale_threshold_replicated_all_named_rows",
        "stage28_eligible_scale_threshold_replicated_partial",
    }
    stage27_positive = stage27_scale_threshold_answer_simplex.get("decision") in {
        "stage27_scale_threshold_answer_simplex_replicated_all_named_rows",
        "stage27_scale_threshold_answer_simplex_replicated_partial",
    }
    stage26_positive = stage26_eligible_functional_answer_simplex.get("decision") in {
        "stage26_eligible_functional_answer_simplex_replicated_all_named_rows",
        "stage26_eligible_functional_answer_simplex_replicated_partial",
    }
    stage25_positive = stage25_functional_answer_simplex_model_family.get("decision") in {
        "stage25_functional_answer_simplex_model_family_replicated_all_named_rows",
        "stage25_functional_answer_simplex_model_family_replicated_partial",
    }
    stage24_positive = stage24_answer_simplex_subspace.get("decision") in {
        "stage24_answer_simplex_subspace_replicated_all_named_rows",
        "stage24_answer_simplex_subspace_replicated_partial",
    }
    stage23_positive = stage23_heldout_item_replication.get("decision") in {
        "stage23_heldout_item_subspace_replicated_all_named_rows",
        "stage23_heldout_item_subspace_replicated_partial",
    }
    stage22_positive = stage22_model_family_replication.get("decision") in {
        "stage22_model_family_subspace_replicated_all_named_rows",
        "stage22_model_family_subspace_replicated_partial",
    }
    stage21_positive = stage21_readout_subspace_stability.get("decision") in {
        "stage21_all_stage20_candidates_item_stable",
        "stage21_partial_item_stable_readout_subspace_candidates",
    }
    stage20_positive = stage20_readout_subspace.get("decision") in {
        "stage20_readout_subspace_generalized_candidate",
        "stage20_readout_subspace_partial_candidate",
    }
    stage19_positive = stage19_readout_layer_sweep.get("decision") in {
        "stage19_late_readout_path_generalized_candidate",
        "stage19_late_readout_path_partial_candidate",
        "stage19_readout_layer_path_partial_candidate",
    }
    stage18_positive = stage18_distributed_writer.get("decision") in {
        "stage18_distributed_writer_generalized_candidate",
        "stage18_distributed_writer_partial_candidate",
    }
    stage17_positive = stage17_component_writer.get("decision") in {
        "stage17_component_writer_generalized_candidate",
        "stage17_component_writer_partial_candidate",
    }
    if stage30_ready:
        promotion_rule = (
            "Stage-30 is the current paper-facing mechanism promotion rule: promote "
            "capacity-thresholded answer-interface geometry as a controlled scale x "
            "gate x result boundary map. The positive side is named Qwen2.5-7B "
            "answer-interface geometry; the negative side is tested Qwen2.5-1.5B "
            "and Qwen2.5-3B failure under fixed, split-half functional, and "
            "eligible-only gates. Do not claim broad model-family transfer, broad "
            "internal belief control, non-final policy/query mediation, complete "
            "writer localization, or that all smaller models lack related geometry."
        )
    elif stage28_positive:
        promotion_rule = (
            "Stage-28 can support only eligibility-conditioned intermediate-scale "
            "functional answer-simplex rows: after Stage-27 real effect rows exist, "
            "behaviorally eligible item/layer cases must pass the same split-half "
            "layer-selection and evaluation gate. This would repair only the eligible "
            "subset at the specified intermediate scale; it still would not authorize "
            "broad model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization."
        )
    elif stage27_positive:
        promotion_rule = (
            "Stage-27 can support only named intermediate-scale functional "
            "answer-simplex transfer rows: after Qwen2.5-1.5B fixed, functional, "
            "and eligible-only gates fail, a pre-registered intermediate-scale "
            "layer sweep must find rows whose target answer-simplex subspace passes "
            "on the independent evaluation split while beating orthogonal, random, "
            "and wrong-channel controls. This is scale-threshold mapping, not broad "
            "model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization."
        )
    elif stage28_eligible_scale_threshold.get("decision") == "stage28_eligible_scale_threshold_not_replicated":
        promotion_rule = (
            "Stage-27 did not find intermediate-scale functional answer-simplex "
            "transfer, and Stage-28 shows that this failure is not explained away by "
            "removing behaviorally ineligible item/layer cases. The strongest scale "
            "claim becomes a controlled boundary: Qwen2.5-7B has named "
            "answer-interface geometry, while the tested smaller/intermediate scales "
            "do not reproduce it under fixed, functional, or eligible-only gates. "
            "Do not claim broad transfer."
        )
    elif (
        stage27_scale_threshold_answer_simplex.get("decision")
        == "stage27_scale_threshold_answer_simplex_not_replicated"
    ):
        promotion_rule = (
            "Stage-27 did not find intermediate-scale functional answer-simplex "
            "transfer under the pre-registered layer sweep and matched controls. "
            "Run Stage-28 before deciding whether the negative is a true "
            "scale-threshold boundary or an eligibility-conditioned artifact."
        )
    elif (
        stage27_scale_threshold_answer_simplex.get("decision")
        == "stage27_scale_threshold_answer_simplex_plan_ready_model_artifact_blocked"
    ):
        stage27_background_status = stage29_scale_conditioned_mechanism.get(
            "stage27_background_status", {}
        )
        if (
            str(stage27_background_status.get("status", "")).startswith(
                "background_no_xet_queue_running"
            )
        ):
            promotion_rule = (
                "Stage-27 is execution-plan ready and currently running as a no-Xet "
                "background queue for scale-threshold mapping. This is a resource/run "
                "status, not a positive or negative result. Keep Stage-24 as "
                "same-model Qwen2.5-7B named answer-interface geometry evidence, keep "
                "Stage-25/26 as Qwen2.5-1.5B negative boundaries, and wait for a "
                "completed Stage-27 effect file plus the Stage-27/28 audits before "
                "changing intermediate-scale claims."
            )
        else:
            promotion_rule = (
                "Stage-27 is execution-plan ready for scale-threshold mapping, but the "
                "specified intermediate model artifact is not present locally. This is a "
                "resource/artifact blocker, not a negative result. Keep Stage-24 as "
                "same-model Qwen2.5-7B named answer-interface geometry evidence, keep "
                "Stage-25/26 as Qwen2.5-1.5B negative boundaries, and run Stage-27 only "
                "after the model artifact is mounted or downloaded."
            )
    elif stage27_scale_threshold_answer_simplex.get("decision") == "stage27_scale_threshold_answer_simplex_plan_ready":
        promotion_rule = (
            "Stage-27 is the active scale-threshold promotion gate: run the "
            "intermediate-scale answer-simplex layer sweep and evaluate it with "
            "split-half layer selection before changing model-family claims."
        )
    elif stage26_positive:
        promotion_rule = (
            "Stage-26 can support only eligibility-conditioned functional transfer "
            "rows: behaviorally eligible item/layer cases are selected before the "
            "same split-half layer-selection and evaluation gate. This would repair "
            "only the eligible subset of Stage-25; it still would not authorize broad "
            "model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization."
        )
    elif (
        stage26_eligible_functional_answer_simplex.get("decision")
        == "stage26_eligible_functional_answer_simplex_not_replicated"
    ):
        promotion_rule = (
            "Stage-25 did not find functional answer-simplex transfer on the specified "
            "second model scale, and Stage-26 shows this failure is not explained away "
            "by removing behaviorally ineligible rows. Keep Stage-24 as same-model "
            "Qwen2.5-7B named answer-interface geometry evidence only; the next route "
            "is scale-threshold mapping, learned within-model controllability, or "
            "writer localization, not another 1.5B fixed/functional layer retry."
        )
    elif stage25_positive:
        promotion_rule = (
            "Stage-25 can support only named functional answer-simplex transfer "
            "rows on the specified second model scale: after the Stage-22 fixed-layer "
            "replication failure, a pre-registered functional layer sweep must find "
            "a layer where the target typed answer-simplex subspace preserves the "
            "Stage-24 effect and beats orthogonal residual, random answer-subspace, "
            "and wrong-channel controls. This separates anatomical transfer failure "
            "from functional answer-interface transfer; it still does not authorize "
            "broad model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization."
        )
    elif (
        stage25_functional_answer_simplex_model_family.get("decision")
        == "stage25_functional_answer_simplex_model_family_not_replicated"
    ):
        promotion_rule = (
            "Stage-25 did not find functional answer-simplex transfer on the specified "
            "second model scale under the pre-registered layer sweep and matched "
            "controls. Keep Stage-24 as same-model Qwen2.5-7B named answer-interface "
            "geometry evidence only; the next route is a learned cross-model alignment "
            "or writer-localization gate, not broad model-family claims."
        )
    elif stage24_positive:
        promotion_rule = (
            "Stage-24 can support only named answer-simplex subspace rows: a "
            "Stage-23 held-out replicated row must preserve the target typed "
            "answer-channel subspace effect while beating orthogonal residual, "
            "random answer-subspace, and wrong-channel controls. This upgrades the "
            "mechanism object from a single readout direction to a typed answer "
            "subspace for named rows only. Stage-25 is the active route for testing "
            "functional second-scale transfer after the Stage-22 fixed-layer failure; "
            "until it passes, do not authorize broad model-family generality, broad "
            "internal belief control, non-final policy/query mediation, or complete "
            "writer localization."
        )
    elif (
        stage24_answer_simplex_subspace.get("decision")
        == "stage24_answer_simplex_subspace_not_replicated"
    ):
        promotion_rule = (
            "Stage-24 did not reduce the Stage-23 held-out replicated rows to a "
            "typed answer-simplex subspace under orthogonal, random-subspace, and "
            "wrong-channel controls. Keep Stage-23 as same-model held-out replicated "
            "one-dimensional named readout-subspace evidence only; the next route is "
            "learned causal subspace discovery or model-family redesign, not broad "
            "mechanism claims."
        )
    elif stage23_positive:
        promotion_rule = (
            "Stage-23 can support only same-model held-out-item replicated named "
            "readout-subspace rows: a Stage-21 item-stable row must preserve the "
            "target answer-logit subspace effect on the held-out split while beating "
            "orthogonal, random, and wrong-channel controls. This strengthens item "
            "generalization for the named subset only; it still does not authorize "
            "broad model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization. Stage-22 remains "
            "the separate model-scale boundary."
        )
    elif (
        stage23_heldout_item_replication.get("decision")
        == "stage23_heldout_item_subspace_not_replicated"
    ):
        promotion_rule = (
            "Stage-23 did not replicate the Stage-21 item-stable named "
            "readout-subspace rows on held-out same-model items. Keep Stage-20/21 "
            "as original-grid named evidence only; the next route is a learned/"
            "causal subspace or a different mechanism object, not broad item or "
            "model-family claims."
        )
    elif stage22_positive:
        promotion_rule = (
            "Stage-22 can support only second-scale replicated named "
            "readout-subspace rows: a Stage-21 item-stable row must preserve the "
            "target answer-logit subspace effect on the specified replication model "
            "while beating orthogonal, random, and wrong-channel controls. This is "
            "a named-row transfer claim for one additional model scale, not broad "
            "model-family generality, broad internal belief control, non-final "
            "policy/query mediation, or complete writer localization."
        )
    elif (
        stage22_model_family_replication.get("decision")
        == "stage22_model_family_subspace_not_replicated"
    ):
        promotion_rule = (
            "Stage-22 did not replicate the Stage-21 item-stable named "
            "readout-subspace rows on the specified second model scale. Keep "
            "Stage-20/21 as single-model named readout-subspace evidence only; "
            "the next route is held-out-item replication or a learned/causal "
            "subspace, not broad model-family claims."
        )
    elif stage21_positive:
        promotion_rule = (
            "Stage-21 can support only item-stable named readout-subspace rows: "
            "a Stage-20 positive cell/layer row must preserve the readout-subspace "
            "gate under item bootstrap, leave-one-out drops, and single-item dominance "
            "checks. This upgrades stability for the named subset only; it still does "
            "not authorize broad internal belief control, model-family generality, "
            "non-final policy/query mediation, or complete writer localization."
        )
    elif (
        stage21_readout_subspace_stability.get("decision")
        == "stage21_stage20_candidates_fragile_under_item_bootstrap"
    ):
        promotion_rule = (
            "Stage-21 shows that Stage-20 positive rows are fragile under item "
            "bootstrap or leave-one-out stability gates. Keep Stage-20 as partial "
            "readout-subspace candidate evidence only; the next route should be "
            "replication, held-out items, or a stronger learned/causal subspace, not "
            "old non-final query/policy reruns."
        )
    elif stage20_positive:
        promotion_rule = (
            "Stage-20 can support only named readout-subspace candidates: a "
            "cell/layer row must show that the target answer-logit contrast subspace "
            "reproduces Stage-19 whole-hidden budget movement, crosses the typed argmax "
            "gate, stays low-leak, and beats orthogonal, random, and wrong-channel "
            "subspace controls. This still does not authorize broad internal belief "
            "control, non-final policy/query mediation, or complete writer localization."
        )
    elif stage20_readout_subspace.get("decision") == "stage20_readout_subspace_not_found":
        promotion_rule = (
            "Stage-20 failed to reduce Stage-19 whole-hidden readout-layer candidates "
            "to a typed answer-logit contrast subspace under orthogonal, random, and "
            "wrong-channel controls. Keep Stage-19 as named whole-hidden readout-layer "
            "candidate evidence only; the next route is model-family replication or "
            "a stronger learned/causal subspace, not old non-final query/policy reruns."
        )
    elif stage19_positive:
        promotion_rule = (
            "Stage-19 can support only named final-token readout-layer candidates: "
            "a layer/cell row must reproduce Stage-16 typed flip-budget movement, "
            "cross the typed argmax gate, stay low-leak, and beat same-layer "
            "wrong-channel final-token controls. This still does not authorize broad "
            "internal belief control, non-final policy/query mediation, or complete "
            "component-writer localization. Stage-20 readout-subspace mediation is the "
            "active promotion gate before writing a stronger mechanism claim."
        )
    elif stage19_readout_layer_sweep.get("decision") == "stage19_readout_layer_path_not_found":
        promotion_rule = (
            "Stage-19 failed to localize the final-readout shortcut to a selective "
            "layerwise final-token readout path under same-layer wrong-channel controls. "
            "Together with Stage-17 and Stage-18, the current mechanism boundary is a "
            "covered final-readout shortcut whose writer is not captured by tested "
            "single-branch, branch-bundle, or layer-sweep readout interventions. The "
            "next viable route is logit-lens/readout-subspace decomposition or a "
            "model-family replication, not old non-final query/policy surface reruns."
        )
    elif stage18_distributed_writer.get("decision") == "stage18_distributed_writer_not_found":
        promotion_rule = (
            "Stage-18 failed to localize the final-readout shortcut to tested "
            "single-layer, cross-layer, or all-branch final-token bundles. Stage-19 is "
            "now the active fallback gate: run the final-token residual/readout "
            "layer sweep before changing mechanism claims. Until then, the mechanism "
            "boundary is a final-readout shortcut whose writer is not localized to "
            "the tested self-attention/MLP branches or bundles."
        )
    elif stage18_positive:
        promotion_rule = (
            "Stage-18 can support only named distributed final-token writer candidates: "
            "a branch/layer bundle must reproduce Stage-16 final-token-only typed "
            "flip-budget movement, beat matched wrong-channel bundle controls, and "
            "beat Stage-17 single-component references when those are coverage-valid. "
            "This still does not authorize broad internal belief control or non-final "
            "policy/query mediation."
        )
    elif stage17_positive:
        promotion_rule = (
            "Stage-17 can support only named final-token component-writer candidates: "
            "a component/cell/layer row must reproduce a large fraction of the "
            "Stage-16 final-token-only typed flip-budget effect, approach its argmax "
            "success, and beat matched wrong-channel component controls. This still "
            "does not authorize broad internal-causal belief control or non-final "
            "policy/query mediation."
        )
    elif stage17_component_writer.get("decision") == "stage17_component_writer_not_localized":
        if stage18_distributed_writer.get("decision") in {
            "stage18_mock_distributed_audit_passed_not_evidence",
            "stage18_distributed_writer_incomplete",
        }:
            promotion_rule = (
                "Stage-17 failed to localize a selective self-attention or MLP writer "
                "for the final-readout shortcut under matched component controls. "
                "Stage-18 is now the active fallback gate: run the distributed "
                "branch/layer bundle grid to full coverage before changing mechanism "
                "claims. Until then, the mechanism boundary is a final-readout shortcut "
                "whose writer is not localized to a single branch."
            )
        else:
            promotion_rule = (
                "Stage-17 failed to localize a selective self-attention or MLP writer for "
                "the final-readout shortcut under matched component controls. The mechanism "
                "boundary remains a final-readout shortcut; the next viable route is a "
                "distributed or multilayer final-token writer intervention, not another "
                "non-final query/policy surface rerun."
            )
    elif stage18_distributed_writer.get("decision") == "stage18_distributed_writer_incomplete":
        promotion_rule = (
            "Stage-18 is the active fallback promotion rule but remains incomplete: "
            "run the distributed writer grid after Stage-17 before changing mechanism "
            "claims. Until then, keep the Stage-16 bounded final-readout shortcut and "
            "Stage-17 single-component writer boundary."
        )
    elif stage17_component_writer.get("decision") == "stage17_component_writer_incomplete":
        promotion_rule = (
            "Stage-17 is the active promotion rule but remains incomplete: run the "
            "component-writer grid to coverage before changing mechanism claims. Until "
            "then, keep the Stage-16 bounded final-readout shortcut boundary."
        )
    elif (
        stage16_readout.get("decision")
        == "stage16_budget_readout_shortcut_generalized_argmax_caveated"
    ):
        promotion_rule = (
            "Stage-16 closes the current policy-channel/multi-site mediation route as "
            "a bounded final-readout shortcut mechanism boundary: final-token-only "
            "patching reproduces raw multi-site flip-budget effects over the covered "
            "primary cells/layers, residualized no-final patching fails the mediation "
            "gate, and strict argmax collapse remains a caveat. A future positive "
            "mechanism route must find a non-final site that beats this final-readout "
            "shortcut under matched controls."
        )
    elif pivot_selected and final_negative:
        promotion_rule = (
            "The old single final-token direction object is closed by the completed "
            "Stage-5 negative calibration. The current promoted mechanism object is "
            "`typed_controller_flip_budget_surface` at P0: it may enter the paper as "
            "an answer-interface mechanism object, but internal causal mechanism "
            "promotion requires a new policy-channel or multi-site intervention that "
            "changes typed flip budgets and passes matched random/mismatched and "
            "final-token-only controls."
        )
    else:
        promotion_rule = (
            "Promote to a narrow internal-causal mechanism claim only after a "
            "policy-channel or multi-site flip-budget intervention directly changes "
            "typed flip budgets, crosses the answer argmax boundary, and passes matched "
            "random/mismatched-policy/final-token-only controls; otherwise keep the "
            "main claim at behavioral arbitration plus mechanism boundary."
        )

    payload = {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "main_blocker": main_blocker,
        "mother_object": "typed answer-state arbitration under counterfactual belief-policy pressure",
        "not_about": "whether a model answers a false-belief template correctly",
        "about": (
            "which typed controller is selected when the same belief world is placed "
            "under counterfactual policy pressure, and where behavioral arbitration "
            "does or does not align with readable and causal internal states"
        ),
        "reviewer_retellable_thesis": (
            "False-belief accuracy is non-identifying: controlled typed pressure worlds "
            "show that LLMs arbitrate among semantic belief, reality, other-agent, object, "
            "and policy controllers; the failed single-direction intervention gate is "
            "replaced by typed controller flip budgets as the answer-interface mechanism "
            "object, while internal causal control remains gated."
        ),
        "unavoidable_artifact": (
            "Figure 7/Table 8 for behavioral arbitration, paired with Figure 3/Stage-4 "
            "probe-site dissociation, Figure 6/Table 7 as the Stage-5 calibration "
            "artifact, Figure 8/Table 11 as the typed controller flip-budget pivot, "
            "Figure 9/Table 12 as the budget-failure bridge, and Table 13 as the "
            "P1 intervention protocol, with Table 14 as the Stage-14 runner-readiness "
            "and real-smoke boundary and Table 15 as the targeted-expansion "
            "final-token-shortcut diagnosis, with Table 16 as the residualized "
            "no-final-token multi-site audit, and Table 17 as the Stage-16 four-arm "
            "readout-shortcut generalization, plus Table 18 as the Stage-17 "
            "component-writer audit and Table 19 as the Stage-18 distributed-writer "
            "audit, plus Table 20 as the Stage-19 final-token readout layer-sweep "
            "audit, plus Table 21 as the Stage-20 readout-subspace mediation audit "
            "when coverage is complete, plus Table 22 as the Stage-21 item-stability "
            "audit over any Stage-20 positive rows, and Table 23 as the Stage-22 "
            "second-scale model-family replication audit when real outputs exist, "
            "plus Table 24 as the Stage-23 held-out item replication audit, and "
            "Table 25 as the Stage-24 answer-simplex subspace audit, plus Table 26 "
            "as the Stage-25 functional model-family answer-simplex layer-sweep audit, "
            "Table 27 as the Stage-26 eligible-only functional rescue audit, "
            "Table 28 as the Stage-27 intermediate-scale answer-simplex "
            "scale-threshold audit, and Table 29 as the Stage-28 eligible-only "
            "scale-threshold rescue audit, plus Table 30 as the Stage-29 "
            "scale-conditioned mechanism synthesis, and Table 31 as the Stage-30 "
            "capacity-threshold oral pack."
        ),
        "allowed_main_text_claims": [
            "PSB exposes typed controller arbitration that raw false-belief accuracy hides.",
            "Qwen2.5-7B has validated counterfactual behavioral arbitration across object and role+object pressure worlds.",
            "Query-local belief variables are readable, but current patching and steering evidence blocks representation-protection claims.",
        ],
        "forbidden_main_text_claims": [
            "Task descriptions protect a portable internal belief representation.",
            "Counterfactual world flips prove an internal causal controller.",
            "Final-token steering proves selective causal belief-control when the completed random-direction alpha sweep does not pass causal gates.",
            "The typed controller flip-budget surface proves an internal hidden-state causal controller.",
            "The Stage-14 runner smoke proves policy-channel mediation or multi-site controller causality.",
            "Coverage-valid Stage-14 multi-site effects prove policy-channel mediation while final-token-only controls reproduce the effect.",
            "Residualized non-final multi-site patching proves policy-channel mediation after removing the final-token shortcut.",
            "Stage-16 budget-level readout shortcut evidence proves broad hidden-state mechanism causality or selective belief control.",
            "Stage-17 component-writer candidates prove broad internal belief control or non-final policy/query mediation.",
            "Stage-18 distributed-writer candidates prove broad internal belief control, model-general causality, or non-final policy/query mediation.",
            "Stage-19 readout layer-sweep candidates prove broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-20 readout-subspace candidates prove broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-21 item-stability candidates prove model-family generality, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-22 second-scale replication proves broad model-family generality, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-23 held-out item replication proves broad model-family generality, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-24 answer-simplex subspace candidates prove broad model-family generality, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-25 functional answer-simplex transfer candidates prove broad model-family generality, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-26 eligible-only functional reanalysis proves broad model-family transfer or internal belief control.",
            "Stage-27 intermediate-scale answer-simplex rows prove broad model-family transfer, broad internal belief control, non-final policy/query mediation, or complete writer localization.",
            "Stage-28 eligible-only intermediate-scale reanalysis proves broad model-family transfer or internal belief control.",
            "Stage-29 scale-conditioned mechanism synthesis proves broad model-family transfer, broad internal belief control, complete writer localization, or an unbounded claim about all smaller models or families.",
            "Stage-30 capacity-threshold oral pack proves broad model-family transfer, broad internal belief control, non-final policy/query mediation, complete writer localization, or that all smaller models lack related geometry.",
        ],
        "promotion_rule": promotion_rule,
        "stage4_decision": stage4,
        "stage5_site_decision": stage5_site,
        "stage5_final_decision": stage5_final,
        "stage5_partial_decision": stage5_partial,
        "stage5_final_token_random_calibration": {
            "status": calibration_status,
            "final_decision": final_decision,
            "final_n_alpha_cells": final_alpha_rows,
            "final_n_cell_random_calibrated": final_random_calibrated,
            "final_n_cell_rows": final_rows,
            "final_n_cell_causal_candidates": final_causal_cells,
            "final_paper_action": stage5_final.get("paper_action", ""),
            "partial_decision": partial_decision,
            "partial_n_alpha_cells": stage5_partial.get("n_alpha_cells", 0),
            "partial_n_cell_random_calibrated": stage5_partial.get(
                "n_cell_random_calibrated", 0
            ),
            "partial_n_cell_rows": stage5_partial.get("n_cell_rows", 0),
            "partial_n_cell_causal_candidates": stage5_partial.get(
                "n_cell_causal_candidates", 0
            ),
            "partial_paper_action": stage5_partial.get("paper_action", ""),
            "completed_cells": stage5_status.get("completed_cells", 0),
            "total_cells": stage5_status.get("total_cells", 0),
            "running_or_waiting_cell": stage5_status.get("running_or_waiting_cell", ""),
            "merged_alpha_dirs": stage5_status.get("merged_alpha_dirs", []),
            "runner_alive": stage5_status.get("runner_alive", False),
            "finalizer_alive": stage5_status.get("finalizer_alive", False),
        },
        "stage5_status": stage5_status,
        "stage6_decision": stage6,
        "mechanism_object_pivot": mechanism_pivot,
        "stage13_flip_budget_failure_audit": stage13,
        "stage14_flip_budget_intervention_protocol": stage14,
        "stage14_runner_readiness": stage14_runner,
        "stage14_targeted_expansion": stage14_targeted,
        "stage15_residualized_multisite": stage15_residualized,
        "stage16_readout_shortcut": stage16_readout,
        "stage17_component_writer": stage17_component_writer,
        "stage18_distributed_writer": stage18_distributed_writer,
        "stage19_readout_layer_sweep": stage19_readout_layer_sweep,
        "stage20_readout_subspace": stage20_readout_subspace,
        "stage21_readout_subspace_stability": stage21_readout_subspace_stability,
        "stage22_model_family_replication": stage22_model_family_replication,
        "stage23_heldout_item_replication": stage23_heldout_item_replication,
        "stage24_answer_simplex_subspace": stage24_answer_simplex_subspace,
        "stage25_functional_answer_simplex_model_family": stage25_functional_answer_simplex_model_family,
        "stage26_eligible_functional_answer_simplex": stage26_eligible_functional_answer_simplex,
        "stage27_scale_threshold_answer_simplex": stage27_scale_threshold_answer_simplex,
        "stage28_eligible_scale_threshold": stage28_eligible_scale_threshold,
        "stage29_scale_conditioned_mechanism": stage29_scale_conditioned_mechanism,
        "stage30_capacity_threshold_oral_pack": stage30_capacity_threshold_oral_pack,
        "stage5_final_boundary_sentence": final_boundary_sentence,
    }
    if pivot_selected:
        payload["allowed_main_text_claims"].append(
            "Typed controller flip budgets provide a P0 answer-interface mechanism object explaining why margin movement without budget crossing does not imply answer control."
        )
        payload["selected_mechanism_object"] = mechanism_pivot.get("selected_object", "")
        payload["mechanism_pivot_readiness"] = mechanism_pivot.get("readiness", "")
    if stage13.get("decision") == "stage5_failure_budget_explained_p0":
        payload["allowed_main_text_claims"].append(
            "Stage-13 shows the completed Stage-5 failures are consistent with budget non-crossing, not with a hidden selective answer controller."
        )
    if stage14_runner.get("decision") == "stage14_runner_ready_with_real_smoke_not_promoted":
        payload["allowed_main_text_claims"].append(
            "Stage-14 is executable end-to-end: the plan, mock runner, evaluator, and a real 7B smoke run are validated, but the smoke does not promote internal causality."
        )
    if stage14_targeted.get("decision") == "stage14_targeted_not_promoted_final_token_shortcut":
        payload["allowed_main_text_claims"].append(
            "Stage-14 coverage-valid targeted expansion identifies a strong multi-site/final-token answer-channel shortcut: the best multi-site row passes budget, argmax, leak, coverage, and synergy gates, but final-token and wrong-channel controls block policy-channel mediation."
        )
    if stage15_residualized.get("decision") == "stage15_residualized_multisite_not_promoted":
        payload["allowed_main_text_claims"].append(
            "Stage-15 residualized no-final-token multi-site patching shows the non-final policy/query sites do not retain answer-channel control after removing the direct final-token shortcut."
        )
    if (
        stage16_readout.get("decision")
        == "stage16_budget_readout_shortcut_generalized_argmax_caveated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-16 validates a bounded final-readout shortcut mechanism boundary: in 8/8 covered primary cell-layer rows, final-token-only patching reproduces raw multi-site flip-budget effects and residualized no-final patching fails the mediation gate; strict argmax collapse passes in 5/8 rows and remains caveated."
        )
    if stage17_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-17 identifies named final-token component-writer candidates only for covered component/cell/layer rows that reproduce Stage-16 final-token-only effects and beat matched wrong-channel component controls."
        )
    if stage18_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-18 identifies named distributed final-token writer candidates only for covered bundle/cell rows that reproduce Stage-16 final-token-only effects, beat wrong-channel bundle controls, and beat Stage-17 single-component references when coverage exists."
        )
    if stage19_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-19 identifies named final-token readout-layer candidates only for covered layer/cell rows that reproduce Stage-16 budget movement, cross the typed argmax gate, stay low-leak, and beat same-layer wrong-channel final-token controls."
        )
    elif stage19_readout_layer_sweep.get("decision") == "stage19_readout_layer_path_not_found":
        payload["allowed_main_text_claims"].append(
            "Stage-19 extends the negative mechanism boundary: tested layerwise final-token readout patches do not localize a selective readout path under same-layer wrong-channel controls."
        )
    if stage20_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-20 identifies named readout-subspace candidates only for covered cell/layer rows whose target answer-logit contrast subspace reproduces Stage-19 whole-hidden budget movement and beats orthogonal, random, and wrong-channel controls."
        )
    elif stage20_readout_subspace.get("decision") == "stage20_readout_subspace_not_found":
        payload["allowed_main_text_claims"].append(
            "Stage-20 blocks a stronger subspace-mediated mechanism claim: Stage-19 whole-hidden readout-layer candidates do not reduce to the tested answer-logit contrast subspace under matched controls."
        )
    if stage21_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-21 identifies item-stable named readout-subspace rows only for Stage-20 candidates that preserve the gate under item bootstrap, leave-one-out drops, and single-item dominance checks."
        )
    elif (
        stage21_readout_subspace_stability.get("decision")
        == "stage21_stage20_candidates_fragile_under_item_bootstrap"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-21 blocks stronger stability language for Stage-20: the positive subspace rows are fragile under item bootstrap or leave-one-out checks."
        )
    if stage22_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-22 identifies second-scale replicated named readout-subspace rows only for Stage-21 item-stable candidates that preserve target subspace effects on the specified replication model while beating orthogonal, random, and wrong-channel controls."
        )
    elif (
        stage22_model_family_replication.get("decision")
        == "stage22_model_family_subspace_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-22 blocks broad model-family language: the Stage-21 item-stable subspace rows do not replicate on the specified second model scale under matched controls."
        )
    if stage23_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-23 identifies same-model held-out-item replicated named readout-subspace rows only for Stage-21 item-stable candidates that preserve target subspace effects on the held-out split while beating orthogonal, random, and wrong-channel controls."
        )
    elif (
        stage23_heldout_item_replication.get("decision")
        == "stage23_heldout_item_subspace_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-23 blocks held-out item generalization language: the Stage-21 item-stable subspace rows do not replicate on the held-out split under matched controls."
        )
    if stage24_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-24 identifies named answer-simplex subspace rows only for Stage-23 held-out replicated candidates that preserve target typed answer-channel subspace effects while beating orthogonal residual, random-subspace, and wrong-channel controls."
        )
    elif (
        stage24_answer_simplex_subspace.get("decision")
        == "stage24_answer_simplex_subspace_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-24 blocks stronger answer-simplex subspace language: the Stage-23 held-out replicated rows do not survive the typed answer-channel subspace gate under matched controls."
        )
    if stage25_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-25 identifies named functional answer-simplex transfer rows only for the specified second model scale: after fixed-layer Stage-22 failure, a pre-registered layer sweep finds functional layers whose target typed answer-channel subspace effects beat orthogonal residual, random-subspace, and wrong-channel controls."
        )
    elif (
        stage25_functional_answer_simplex_model_family.get("decision")
        == "stage25_functional_answer_simplex_model_family_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-25 blocks functional model-family transfer language: the pre-registered second-scale answer-simplex layer sweep does not find named rows that beat matched controls."
        )
    if stage26_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-26 identifies eligibility-conditioned functional transfer rows only for behaviorally eligible item/layer cases whose split-half evaluation gate passes after selection-split layer choice."
        )
    elif (
        stage26_eligible_functional_answer_simplex.get("decision")
        == "stage26_eligible_functional_answer_simplex_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-26 blocks the simplest rescue explanation for Stage-25: the Qwen2.5-1.5B functional-transfer negative persists even after restricting to behaviorally eligible item/layer cases."
        )
    if stage27_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-27 identifies named intermediate-scale functional answer-simplex rows only for the specified model scale and only under split-half layer selection with matched orthogonal, random, and wrong-channel controls."
        )
    elif (
        stage27_scale_threshold_answer_simplex.get("decision")
        == "stage27_scale_threshold_answer_simplex_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-27 blocks intermediate-scale functional transfer language for the specified model scale under the pre-registered answer-simplex layer sweep and matched controls."
        )
    elif (
        stage27_scale_threshold_answer_simplex.get("decision")
        == "stage27_scale_threshold_answer_simplex_plan_ready_model_artifact_blocked"
    ):
        stage27_background_status = stage29_scale_conditioned_mechanism.get(
            "stage27_background_status", {}
        )
        if (
            str(stage27_background_status.get("status", "")).startswith(
                "background_no_xet_queue_running"
            )
        ):
            payload["allowed_main_text_claims"].append(
                "Stage-27 is execution-plan ready and running as a no-Xet background scale-threshold queue, but no completed intermediate-scale effect file or audit exists yet; this is run/resource status, not evidence for or against transfer."
            )
        else:
            payload["allowed_main_text_claims"].append(
                "Stage-27 is execution-plan ready as a scale-threshold gate, but the specified intermediate model artifact is absent locally; this is a resource blocker, not evidence for or against transfer."
            )
    if stage28_positive:
        payload["allowed_main_text_claims"].append(
            "Stage-28 identifies eligibility-conditioned intermediate-scale functional rows only for behaviorally eligible item/layer cases after Stage-27 effect rows exist."
        )
    elif (
        stage28_eligible_scale_threshold.get("decision")
        == "stage28_eligible_scale_threshold_not_replicated"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-28 blocks the simplest eligible-row rescue explanation for a Stage-27 intermediate-scale negative."
        )
    if (
        stage29_scale_conditioned_mechanism.get("decision")
        == "stage29_scale_conditioned_boundary_synthesis_pending_intermediate_scale"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-29 reframes the current mechanism boundary as scale-conditioned answer-interface geometry: Stage-23/24 support named 7B answer-interface positives, Stage-22/25/26 support controlled 1.5B negative boundaries, and Stage-27/28 remain pending intermediate-scale falsification gates."
        )
    elif (
        stage29_scale_conditioned_mechanism.get("decision")
        == "stage29_scale_conditioned_boundary_completed_intermediate_negative"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-29 supports a structured scale-conditioned boundary: named 7B answer-interface geometry is positive, while the tested 1.5B and intermediate-scale gates are negative under matched controls."
        )
    if (
        stage30_capacity_threshold_oral_pack.get("decision")
        == "stage30_capacity_threshold_oral_pack_ready"
    ):
        payload["allowed_main_text_claims"].append(
            "Stage-30 reframes the mechanism contribution as capacity-thresholded answer-interface geometry: named 7B positives paired with controlled 1.5B and 3B negative boundaries under fixed, functional, and eligible-only gates."
        )
    return payload, rows


def _write_markdown(path: Path, payload: dict[str, Any], rows: list[dict[str, str]], args: argparse.Namespace) -> None:
    lines = [
        "# Oral Submission Gate",
        "",
        "This gate fuses Stage-4, Stage-5, and Stage-6 evidence into one manuscript "
        "decision. It is intentionally conservative: behavior, probe, patching, "
        "steering, and random calibration stay separate.",
        "",
        "## Verdict",
        "",
        f"- Decision: `{payload['decision']}`",
        f"- Readiness: `{payload['readiness']}`",
        f"- Paper action: `{payload['paper_action']}`",
        f"- Main blocker: `{payload['main_blocker']}`",
        "",
        "## Reviewer-Retellable Thesis",
        "",
        payload["reviewer_retellable_thesis"],
        "",
        "## Mother Object",
        "",
        f"- Not about: {payload['not_about']}.",
        f"- About: {payload['about']}.",
        f"- Object: `{payload['mother_object']}`",
        "",
        "## Gate Matrix",
        "",
        "| gate | status | evidence tier | allowed claim | blocked claim |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['gate']} | {row['status']} | {row['evidence_tier']} | "
            f"{row['allowed_claim']} | {row['blocked_claim']} |"
        )
    lines.extend(
        [
            "",
            "## Allowed Main-Text Claims",
            "",
        ]
    )
    lines.extend(f"- {claim}" for claim in payload["allowed_main_text_claims"])
    lines.extend(["", "## Forbidden Main-Text Claims", ""])
    lines.extend(f"- {claim}" for claim in payload["forbidden_main_text_claims"])
    lines.extend(
        [
            "",
            "## Promotion Rule",
            "",
            payload["promotion_rule"],
            "",
            "## Mechanism Object Pivot",
            "",
        ]
    )
    pivot = payload.get("mechanism_object_pivot", {})
    if pivot:
        lines.extend(
            [
                f"- Decision: `{pivot.get('decision', 'missing')}`",
                f"- Selected object: `{pivot.get('selected_object', 'missing')}`",
                f"- Readiness: `{pivot.get('readiness', 'missing')}`",
                f"- Not about: {pivot.get('not_about', 'missing')}.",
                f"- About: {pivot.get('about', 'missing')}.",
                f"- Budget gates: `{pivot.get('n_budget_gate_passed', 'NA')}/{pivot.get('n_budget_summary_rows', 'NA')}`",
                "",
            ]
        )
    else:
        lines.extend(["No mechanism-object pivot was available at generation time.", ""])
    lines.extend(
        [
            "## Stage-5 Live Status",
            "",
            "```json",
            json.dumps(payload["stage5_status"], indent=2, sort_keys=True),
            "```",
            "",
            "## Inputs",
            "",
            f"- Stage-4 decision: `{args.stage4_decision}`",
            f"- Stage-5 site decision: `{args.stage5_site_decision}`",
            f"- Stage-5 final decision: `{args.stage5_final_decision}`",
            f"- Stage-5 partial decision: `{args.stage5_partial_decision}`",
            f"- Stage-6 decision: `{args.stage6_decision}`",
            f"- Stage-16 readout shortcut decision: `{args.stage16_readout_decision}`",
            f"- Stage-17 component-writer decision: `{args.stage17_component_writer_decision}`",
            f"- Stage-18 distributed-writer decision: `{args.stage18_distributed_writer_decision}`",
            f"- Stage-19 readout layer-sweep decision: `{args.stage19_readout_layer_sweep_decision}`",
            f"- Stage-20 readout-subspace decision: `{args.stage20_readout_subspace_decision}`",
            f"- Stage-21 readout-subspace stability decision: `{args.stage21_readout_subspace_stability_decision}`",
            f"- Stage-22 model-family replication decision: `{args.stage22_model_family_replication_decision}`",
            f"- Stage-23 held-out item replication decision: `{args.stage23_heldout_item_replication_decision}`",
            f"- Stage-24 answer-simplex subspace decision: `{args.stage24_answer_simplex_subspace_decision}`",
            f"- Stage-25 functional answer-simplex model-family decision: `{args.stage25_functional_answer_simplex_model_family_decision}`",
            f"- Stage-26 eligible functional answer-simplex decision: `{args.stage26_eligible_functional_answer_simplex_decision}`",
            f"- Stage-27 scale-threshold answer-simplex decision: `{args.stage27_scale_threshold_answer_simplex_decision}`",
            f"- Stage-28 eligible scale-threshold decision: `{args.stage28_eligible_scale_threshold_decision}`",
            f"- Stage-29 scale-conditioned mechanism decision: `{args.stage29_scale_conditioned_mechanism_decision}`",
            f"- Stage-30 capacity-threshold oral pack decision: `{args.stage30_capacity_threshold_oral_pack_decision}`",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the paper-level oral submission gate.")
    parser.add_argument(
        "--stage4-decision",
        default="results/oral_readiness_pack_20260707/stage4_probe_site_dissociation/stage4_paper_decision.json",
    )
    parser.add_argument(
        "--stage5-site-decision",
        default="results/oral_readiness_pack_20260707/stage5_site_comparison/stage5_site_comparison_decision.json",
    )
    parser.add_argument(
        "--stage5-final-decision",
        default=(
            "results/oral_readiness_pack_20260707/"
            "stage5_final_token_random_ensemble_alpha_sweep/"
            "stage5_random_ensemble_decision.json"
        ),
    )
    parser.add_argument(
        "--stage5-partial-decision",
        default=(
            "results/oral_readiness_pack_20260707/"
            "stage5_final_token_random_ensemble_alpha0p5_alpha1p0_partial/"
            "stage5_random_ensemble_decision.json"
        ),
    )
    parser.add_argument(
        "--stage5-base-dir",
        default="runs/stage5_final_token_calibration_20260709",
    )
    parser.add_argument("--alphas", default="0.5,1.0,2.0,4.0")
    parser.add_argument(
        "--stage6-decision",
        default="results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_decision.json",
    )
    parser.add_argument(
        "--mechanism-pivot",
        default="results/oral_readiness_pack_20260707/mechanism_object_pivot/selected_mechanism_object.json",
    )
    parser.add_argument(
        "--stage13-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage13_flip_budget_failure_audit/"
            "stage13_flip_budget_failure_decision.json"
        ),
    )
    parser.add_argument(
        "--stage14-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_protocol_decision.json"
        ),
    )
    parser.add_argument(
        "--stage14-runner-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_runner_readiness_decision.json"
        ),
    )
    parser.add_argument(
        "--stage14-targeted-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage14_targeted_expansion_decision.json"
        ),
    )
    parser.add_argument(
        "--stage15-residualized-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage15_residualized_multisite_decision.json"
        ),
    )
    parser.add_argument(
        "--stage16-readout-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage16_readout_shortcut_decision.json"
        ),
    )
    parser.add_argument(
        "--stage17-component-writer-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage17_component_writer_decision.json"
        ),
    )
    parser.add_argument(
        "--stage18-distributed-writer-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage18_distributed_writer_decision.json"
        ),
    )
    parser.add_argument(
        "--stage19-readout-layer-sweep-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage19_readout_layer_sweep_decision.json"
        ),
    )
    parser.add_argument(
        "--stage20-readout-subspace-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage20_readout_subspace_decision.json"
        ),
    )
    parser.add_argument(
        "--stage21-readout-subspace-stability-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage21_readout_subspace_stability_decision.json"
        ),
    )
    parser.add_argument(
        "--stage22-model-family-replication-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage22_model_family_replication_decision.json"
        ),
    )
    parser.add_argument(
        "--stage23-heldout-item-replication-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage23_heldout_item_replication_decision.json"
        ),
    )
    parser.add_argument(
        "--stage24-answer-simplex-subspace-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage24_answer_simplex_subspace_decision.json"
        ),
    )
    parser.add_argument(
        "--stage25-functional-answer-simplex-model-family-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage25_functional_answer_simplex_model_family_decision.json"
        ),
    )
    parser.add_argument(
        "--stage26-eligible-functional-answer-simplex-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage26_eligible_functional_answer_simplex_decision.json"
        ),
    )
    parser.add_argument(
        "--stage27-scale-threshold-answer-simplex-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage27_scale_threshold_answer_simplex_decision.json"
        ),
    )
    parser.add_argument(
        "--stage28-eligible-scale-threshold-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage28_eligible_scale_threshold_decision.json"
        ),
    )
    parser.add_argument(
        "--stage29-scale-conditioned-mechanism-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage29_scale_conditioned_mechanism_decision.json"
        ),
    )
    parser.add_argument(
        "--stage30-capacity-threshold-oral-pack-decision",
        default=(
            "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/"
            "stage30_capacity_threshold_oral_pack_decision.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/oral_readiness_pack_20260707/oral_submission_gate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    alphas = [part.strip() for part in args.alphas.split(",") if part.strip()]
    payload, rows = _decide(
        stage4=_read_json(args.stage4_decision),
        stage5_site=_read_json(args.stage5_site_decision),
        stage5_final=_read_json(args.stage5_final_decision),
        stage5_partial=_read_json(args.stage5_partial_decision),
        stage5_status=_stage5_status(args.stage5_base_dir, alphas),
        stage6=_read_json(args.stage6_decision),
        mechanism_pivot=_read_json(args.mechanism_pivot),
        stage13=_read_json(args.stage13_decision),
        stage14=_read_json(args.stage14_decision),
        stage14_runner=_read_json(args.stage14_runner_decision),
        stage14_targeted=_read_json(args.stage14_targeted_decision),
        stage15_residualized=_read_json(args.stage15_residualized_decision),
        stage16_readout=_read_json(args.stage16_readout_decision),
        stage17_component_writer=_read_json(args.stage17_component_writer_decision),
        stage18_distributed_writer=_read_json(args.stage18_distributed_writer_decision),
        stage19_readout_layer_sweep=_read_json(args.stage19_readout_layer_sweep_decision),
        stage20_readout_subspace=_read_json(args.stage20_readout_subspace_decision),
        stage21_readout_subspace_stability=_read_json(
            args.stage21_readout_subspace_stability_decision
        ),
        stage22_model_family_replication=_read_json(
            args.stage22_model_family_replication_decision
        ),
        stage23_heldout_item_replication=_read_json(
            args.stage23_heldout_item_replication_decision
        ),
        stage24_answer_simplex_subspace=_read_json(
            args.stage24_answer_simplex_subspace_decision
        ),
        stage25_functional_answer_simplex_model_family=_read_json(
            args.stage25_functional_answer_simplex_model_family_decision
        ),
        stage26_eligible_functional_answer_simplex=_read_json(
            args.stage26_eligible_functional_answer_simplex_decision
        ),
        stage27_scale_threshold_answer_simplex=_read_json(
            args.stage27_scale_threshold_answer_simplex_decision
        ),
        stage28_eligible_scale_threshold=_read_json(
            args.stage28_eligible_scale_threshold_decision
        ),
        stage29_scale_conditioned_mechanism=_read_json(
            args.stage29_scale_conditioned_mechanism_decision
        ),
        stage30_capacity_threshold_oral_pack=_read_json(
            args.stage30_capacity_threshold_oral_pack_decision
        ),
    )
    output_dir = Path(args.output_dir)
    _write_json(output_dir / "oral_submission_gate.json", payload)
    _write_csv(output_dir / "oral_submission_gate_matrix.csv", rows)
    _write_markdown(output_dir / "oral_submission_gate.md", payload, rows, args)
    print(f"wrote oral submission gate to {output_dir}")


if __name__ == "__main__":
    main()
