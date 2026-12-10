#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"
STAGE27_RUN_DIR = Path("runs/stage27_scale_threshold_answer_simplex_qwen25_3b_20260711")


DECISION_FILES = {
    "stage22": "stage22_model_family_replication_decision.json",
    "stage23": "stage23_heldout_item_replication_decision.json",
    "stage24": "stage24_answer_simplex_subspace_decision.json",
    "stage25": "stage25_functional_answer_simplex_model_family_decision.json",
    "stage26": "stage26_eligible_functional_answer_simplex_decision.json",
    "stage27": "stage27_scale_threshold_answer_simplex_decision.json",
    "stage28": "stage28_eligible_scale_threshold_decision.json",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fields: list[str] = []
    seen: set[str] = set()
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


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "NA" if value in {None, ""} else str(value)


def _pid_alive(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, ""
    pid = path.read_text(encoding="utf-8").strip()
    if not pid:
        return False, ""
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False, pid
    return True, pid


def _count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _stage27_background_status(run_dir: Path) -> dict[str, Any]:
    effect_path = run_dir / "stage20_readout_subspace_effects.csv"
    partial_effect_path = run_dir / "stage20_readout_subspace_effects.partial.csv"
    no_xet_alive, no_xet_pid = _pid_alive(run_dir / "stage27_queue_no_xet.pid")
    download_alive, download_pid = _pid_alive(run_dir / "stage27_queue_download.pid")
    effect_rows = _count_csv_rows(effect_path)
    partial_effect_rows = _count_csv_rows(partial_effect_path)
    if effect_rows:
        status = "real_effect_rows_exist"
        note = "Stage-27 real rows exist; run the Stage-27 and Stage-28 audits before changing claims."
    elif partial_effect_rows and no_xet_alive:
        status = "background_no_xet_queue_running_partial_rows_not_audit_evidence"
        note = (
            "Stage-27 is actively scoring with HF_HUB_DISABLE_XET=1 and has "
            f"{partial_effect_rows} partial checkpoint rows. This is run progress, "
            "not audited scale-threshold evidence."
        )
    elif no_xet_alive:
        status = "background_no_xet_queue_running_no_real_rows_yet"
        note = (
            "Stage-27 is actively queued with HF_HUB_DISABLE_XET=1. This is a "
            "resource/run status, not scientific evidence."
        )
    elif download_alive:
        status = "background_xet_queue_running_no_real_rows_yet"
        note = (
            "An older Xet-backed Stage-27 queue is alive. Treat it as download/run "
            "status only until real effect rows exist."
        )
    elif (run_dir / "stage27_queue_no_xet.log").exists():
        status = "no_xet_queue_log_exists_but_no_real_rows"
        note = (
            "A no-Xet queue log exists but no Stage-27 effect rows are present. "
            "Inspect the log before inferring any resource or model conclusion."
        )
    else:
        status = "no_active_stage27_queue_detected"
        note = "No active Stage-27 queue was detected and no real effect rows exist."
    return {
        "status": status,
        "effect_path": str(effect_path),
        "n_effect_rows": effect_rows,
        "partial_effect_path": str(partial_effect_path),
        "n_partial_effect_rows": partial_effect_rows,
        "no_xet_pid": no_xet_pid,
        "no_xet_pid_alive": no_xet_alive,
        "download_pid": download_pid,
        "download_pid_alive": download_alive,
        "no_xet_log": str(run_dir / "stage27_queue_no_xet.log"),
        "download_log": str(run_dir / "stage27_queue_download.log"),
        "note": note,
    }


def _stage_status(decision: dict[str, Any], positive: set[str], negative: set[str]) -> str:
    name = decision.get("decision", "")
    if name in positive:
        return "positive"
    if name in negative:
        return "negative_boundary"
    if "mock" in name:
        return "mock_only"
    if "blocked" in name or "waiting" in name:
        return "blocked_or_waiting"
    if "incomplete" in name or "plan_ready" in name:
        return "planned_or_running"
    return "missing_or_unknown"


def _matrix_rows(decisions: dict[str, dict[str, Any]], stage27_status: dict[str, Any]) -> list[dict[str, Any]]:
    stage22 = decisions["stage22"]
    stage23 = decisions["stage23"]
    stage24 = decisions["stage24"]
    stage25 = decisions["stage25"]
    stage26 = decisions["stage26"]
    stage27 = decisions["stage27"]
    stage28 = decisions["stage28"]
    stage27_scientific_status = _stage_status(
        stage27,
        {
            "stage27_scale_threshold_answer_simplex_replicated_all_named_rows",
            "stage27_scale_threshold_answer_simplex_replicated_partial",
        },
        {"stage27_scale_threshold_answer_simplex_not_replicated"},
    )
    if stage27_scientific_status == "positive":
        stage27_summary = (
            f"{stage27.get('n_functional_model_family_gate_passed_rows', 'NA')}/"
            f"{stage27.get('n_source_rows', 'NA')} intermediate-scale functional rows pass."
        )
        stage27_interpretation = "Named answer-interface geometry is present at the intermediate scale."
        stage27_boundary = "Intermediate-scale rows remain named-scale evidence, not broad transfer."
    elif stage27_scientific_status == "negative_boundary":
        stage27_summary = (
            f"{stage27.get('n_functional_model_family_gate_passed_rows', 'NA')}/"
            f"{stage27.get('n_source_rows', 'NA')} intermediate-scale functional rows pass across "
            f"{stage27.get('n_layer_rows', 'NA')} audited split-half layer rows."
        )
        stage27_interpretation = "The pre-registered 3B functional scale-threshold gate is negative."
        stage27_boundary = "This blocks tested 3B transfer only; it does not prove all smaller models lack related geometry."
    else:
        stage27_summary = stage27_status["note"]
        stage27_interpretation = "The open falsification gate for scale-threshold mapping."
        stage27_boundary = "No 3B positive or negative scientific claim until a completed effect file and audit exist."

    stage28_scientific_status = _stage_status(
        stage28,
        {
            "stage28_eligible_scale_threshold_replicated_all_named_rows",
            "stage28_eligible_scale_threshold_replicated_partial",
        },
        {"stage28_eligible_scale_threshold_not_replicated"},
    )
    if stage28_scientific_status == "positive":
        stage28_summary = (
            f"{stage28.get('n_eligible_functional_gate_passed_rows', 'NA')}/"
            f"{stage28.get('n_source_rows', 'NA')} eligible-only intermediate-scale rows pass."
        )
        stage28_boundary = "Only eligibility-conditioned 3B rows are promoted; unconditional transfer remains blocked."
    elif stage28_scientific_status == "negative_boundary":
        stage28_summary = (
            f"{stage28.get('n_eligible_functional_gate_passed_rows', 'NA')}/"
            f"{stage28.get('n_source_rows', 'NA')} eligible-only intermediate-scale rows pass."
        )
        stage28_boundary = "The 3B negative is not explained away by behaviorally ineligible item/layer cases."
    else:
        stage28_summary = (
            "Waiting for Stage-27 real rows."
            if stage28.get("decision") == "stage28_eligible_scale_threshold_waiting_for_stage27_run"
            else stage28.get("readiness", "NA")
        )
        stage28_boundary = "No eligible-conditioned intermediate-scale claim before Stage-27 exists."

    return [
        {
            "scale_slot": "reference_positive",
            "model": stage23.get("reference_model", "Qwen/Qwen2.5-7B-Instruct"),
            "stage": "stage23_heldout_item_replication",
            "gate_type": "same_model_heldout_item_readout_subspace",
            "decision": stage23.get("decision", "missing"),
            "status": _stage_status(
                stage23,
                {"stage23_heldout_item_subspace_replicated_all_named_rows", "stage23_heldout_item_subspace_replicated_partial"},
                {"stage23_heldout_item_subspace_not_replicated"},
            ),
            "rows_or_planned_rows": stage23.get("n_cell_layer_rows", "NA"),
            "gate_passed": stage23.get("n_heldout_item_replication_gate_passed_rows", "NA"),
            "result_summary": (
                f"{stage23.get('n_heldout_item_replication_gate_passed_rows', 'NA')}/"
                f"{stage23.get('n_cell_layer_rows', 'NA')} named rows pass on held-out 7B items."
            ),
            "mechanism_interpretation": "Item-generalized same-model readout-subspace rows.",
            "claim_boundary": "Does not prove model-family transfer or internal belief control.",
        },
        {
            "scale_slot": "reference_positive",
            "model": stage24.get("reference_model", "Qwen/Qwen2.5-7B-Instruct"),
            "stage": "stage24_answer_simplex_subspace",
            "gate_type": "same_model_typed_answer_simplex_subspace",
            "decision": stage24.get("decision", "missing"),
            "status": _stage_status(
                stage24,
                {"stage24_answer_simplex_subspace_replicated_all_named_rows", "stage24_answer_simplex_subspace_replicated_partial"},
                {"stage24_answer_simplex_subspace_not_replicated"},
            ),
            "rows_or_planned_rows": stage24.get("n_cell_layer_rows", "NA"),
            "gate_passed": stage24.get("n_answer_simplex_subspace_gate_passed_rows", "NA"),
            "result_summary": (
                f"{stage24.get('n_answer_simplex_subspace_gate_passed_rows', 'NA')}/"
                f"{stage24.get('n_cell_layer_rows', 'NA')} answer-simplex rows pass on 7B."
            ),
            "mechanism_interpretation": "Named typed answer-interface geometry exists on the reference 7B model.",
            "claim_boundary": "Still single-model named rows, not broad model-family generality.",
        },
        {
            "scale_slot": "small_scale_negative",
            "model": stage22.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage22_model_family_replication",
            "gate_type": "fixed_layer_second_scale_subspace",
            "decision": stage22.get("decision", "missing"),
            "status": _stage_status(
                stage22,
                {"stage22_model_family_subspace_replicated_all_named_rows", "stage22_model_family_subspace_replicated_partial"},
                {"stage22_model_family_subspace_not_replicated"},
            ),
            "rows_or_planned_rows": stage22.get("n_cell_layer_rows", "NA"),
            "gate_passed": stage22.get("n_model_family_replication_gate_passed_rows", "NA"),
            "result_summary": (
                f"{stage22.get('n_model_family_replication_gate_passed_rows', 'NA')}/"
                f"{stage22.get('n_cell_layer_rows', 'NA')} fixed-layer transfer rows pass."
            ),
            "mechanism_interpretation": "Anatomical layer transfer to 1.5B is blocked.",
            "claim_boundary": "Negative boundary; does not invalidate the 7B rows.",
        },
        {
            "scale_slot": "small_scale_negative",
            "model": stage25.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage25_functional_answer_simplex_model_family",
            "gate_type": "split_half_functional_layer_second_scale",
            "decision": stage25.get("decision", "missing"),
            "status": _stage_status(
                stage25,
                {
                    "stage25_functional_answer_simplex_model_family_replicated_all_named_rows",
                    "stage25_functional_answer_simplex_model_family_replicated_partial",
                },
                {"stage25_functional_answer_simplex_model_family_not_replicated"},
            ),
            "rows_or_planned_rows": stage25.get("n_source_rows", "NA"),
            "gate_passed": stage25.get("n_functional_model_family_gate_passed_rows", "NA"),
            "result_summary": (
                f"{stage25.get('n_functional_model_family_gate_passed_rows', 'NA')}/"
                f"{stage25.get('n_source_rows', 'NA')} split-half functional transfer rows pass."
            ),
            "mechanism_interpretation": "Functional answer-interface transfer to 1.5B is blocked.",
            "claim_boundary": "Blocks the easy rescue that fixed layer indices were wrong.",
        },
        {
            "scale_slot": "small_scale_negative",
            "model": stage26.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage26_eligible_functional_answer_simplex",
            "gate_type": "eligible_only_second_scale_rescue",
            "decision": stage26.get("decision", "missing"),
            "status": _stage_status(
                stage26,
                {
                    "stage26_eligible_functional_answer_simplex_replicated_all_named_rows",
                    "stage26_eligible_functional_answer_simplex_replicated_partial",
                },
                {"stage26_eligible_functional_answer_simplex_not_replicated"},
            ),
            "rows_or_planned_rows": stage26.get("n_source_rows", "NA"),
            "gate_passed": stage26.get("n_eligible_functional_gate_passed_rows", "NA"),
            "result_summary": (
                f"{stage26.get('n_eligible_functional_gate_passed_rows', 'NA')}/"
                f"{stage26.get('n_source_rows', 'NA')} eligible-only transfer rows pass."
            ),
            "mechanism_interpretation": "The 1.5B failure is not explained away by ineligible rows.",
            "claim_boundary": "Eligible-row filtering still does not authorize transfer language.",
        },
        {
            "scale_slot": "intermediate_scale_active_gate",
            "model": stage27.get("scale_model", "Qwen/Qwen2.5-3B-Instruct"),
            "stage": "stage27_scale_threshold_answer_simplex",
            "gate_type": "split_half_functional_layer_intermediate_scale",
            "decision": stage27.get("decision", "missing"),
            "status": stage27_scientific_status,
            "rows_or_planned_rows": stage27.get("n_execution_rows", stage27.get("n_layer_rows", "NA")),
            "gate_passed": stage27.get("n_functional_model_family_gate_passed_rows", "NA"),
            "result_summary": stage27_summary,
            "mechanism_interpretation": stage27_interpretation,
            "claim_boundary": stage27_boundary,
        },
        {
            "scale_slot": "intermediate_scale_rescue_gate",
            "model": stage28.get("scale_model", "Qwen/Qwen2.5-3B-Instruct"),
            "stage": "stage28_eligible_scale_threshold",
            "gate_type": "eligible_only_intermediate_scale_rescue",
            "decision": stage28.get("decision", "missing"),
            "status": stage28_scientific_status,
            "rows_or_planned_rows": stage28.get("n_source_rows", "NA"),
            "gate_passed": stage28.get("n_eligible_functional_gate_passed_rows", "NA"),
            "result_summary": stage28_summary,
            "mechanism_interpretation": "Separates true intermediate-scale absence from lack of eligible target budget.",
            "claim_boundary": stage28_boundary,
        },
    ]


def _claim_rows(decisions: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    stage27_negative = (
        decisions["stage27"].get("decision") == "stage27_scale_threshold_answer_simplex_not_replicated"
    )
    stage28_negative = (
        decisions["stage28"].get("decision") == "stage28_eligible_scale_threshold_not_replicated"
    )
    rows = [
        {
            "claim_level": "main_text_allowed_now",
            "claim": (
                "Qwen2.5-7B has named role-object pressure answer-interface geometry: "
                "Stage-23 held-out item readout-subspace rows survive Stage-24 typed "
                "answer-simplex controls."
            ),
            "evidence": "Stage-23 3/3 held-out rows; Stage-24 3/3 answer-simplex rows; both use matched controls.",
            "forbidden_extension": "Do not call this broad model-family transfer or broad internal belief control.",
        },
        {
            "claim_level": "main_text_boundary_now",
            "claim": (
                "The 1.5B scale is a controlled negative boundary: fixed-layer, "
                "functional-layer, and eligible-only repairs all fail."
            ),
            "evidence": "Stage-22, Stage-25, and Stage-26 each report 0/3 gate-passed source rows.",
            "forbidden_extension": "Do not say the 7B rows are invalid or that all smaller models lack any related mechanism.",
        },
        {
            "claim_level": "oral_shape_object",
            "claim": (
                "The upgraded mechanism object is scale-conditioned answer-interface "
                "geometry, not a portable hidden belief controller."
            ),
            "evidence": "The same named 7B answer-simplex object passes within-scale controls and fails the strongest 1.5B transfer repairs.",
            "forbidden_extension": "Do not use scale-conditioned geometry as a synonym for proven internal causality.",
        },
    ]
    if stage27_negative and stage28_negative:
        rows.append(
            {
                "claim_level": "completed_scale_boundary",
                "claim": (
                    "The tested answer-interface geometry is scale-conditioned: it is "
                    "positive on named Qwen2.5-7B rows, while both Qwen2.5-1.5B and "
                    "Qwen2.5-3B fail fixed/functional or eligible-only transfer gates."
                ),
                "evidence": (
                    "Stage-23/24: 3/3 named 7B rows pass; Stage-22/25/26: 0/3 "
                    "1.5B rows pass; Stage-27/28: 0/3 3B rows pass after 3840 "
                    "real effect rows and eligible-only rescue."
                ),
                "forbidden_extension": (
                    "Do not call this broad model-family transfer, broad internal "
                    "belief control, or proof that every smaller model lacks related geometry."
                ),
            }
        )
    else:
        rows.append(
            {
                "claim_level": "active_falsification_gate",
                "claim": (
                    "Stage-27/28 are the required intermediate-scale falsification gates: "
                    "3B pass, 3B negative, and eligible-only rescue lead to different paper claims."
                ),
                "evidence": "Stage-27 3840-row plan and Stage-28 rescue audit are implemented; the completed Stage-27 audit is pending.",
                "forbidden_extension": "Do not infer 3B transfer or 3B absence before completed audited Stage-27 rows exist.",
            }
        )
    return rows


def _decide(decisions: dict[str, dict[str, Any]], stage27_status: dict[str, Any]) -> dict[str, Any]:
    stage24_positive = decisions["stage24"].get("decision") in {
        "stage24_answer_simplex_subspace_replicated_all_named_rows",
        "stage24_answer_simplex_subspace_replicated_partial",
    }
    stage22_negative = decisions["stage22"].get("decision") == "stage22_model_family_subspace_not_replicated"
    stage25_negative = (
        decisions["stage25"].get("decision")
        == "stage25_functional_answer_simplex_model_family_not_replicated"
    )
    stage26_negative = (
        decisions["stage26"].get("decision")
        == "stage26_eligible_functional_answer_simplex_not_replicated"
    )
    stage27_positive = decisions["stage27"].get("decision") in {
        "stage27_scale_threshold_answer_simplex_replicated_all_named_rows",
        "stage27_scale_threshold_answer_simplex_replicated_partial",
    }
    stage27_negative = (
        decisions["stage27"].get("decision") == "stage27_scale_threshold_answer_simplex_not_replicated"
    )
    stage28_negative = (
        decisions["stage28"].get("decision") == "stage28_eligible_scale_threshold_not_replicated"
    )
    if stage27_positive:
        decision = "stage29_scale_threshold_candidate_with_intermediate_positive"
        readiness = "oral_candidate_named_intermediate_scale_rows"
        paper_action = "promote_named_intermediate_scale_rows_without_broad_transfer_language"
        summary = (
            "The mechanism object is upgraded from broad model-family transfer to "
            "`scale_conditioned_answer_interface_geometry`. The current evidence "
            "supports named Qwen2.5-7B answer-interface positives and named "
            "intermediate-scale positive rows, while still blocking broad transfer language."
        )
        allowed_now = (
            "Write Stage-24 as named Qwen2.5-7B answer-interface geometry and "
            "Stage-27 as named Qwen2.5-3B intermediate-scale functional rows."
        )
        forbidden_now = (
            "Do not claim broad model-family transfer, broad internal belief control, "
            "non-final policy/query mediation, or complete writer localization."
        )
    elif stage27_negative and stage28_negative:
        decision = "stage29_scale_conditioned_boundary_completed_intermediate_negative"
        readiness = "oral_shaped_structured_scale_boundary"
        paper_action = "frame_as_7b_positive_1p5b_and_3b_negative_boundary"
        summary = (
            "The mechanism object is upgraded from broad model-family transfer to "
            "`scale_conditioned_answer_interface_geometry`. The completed evidence "
            "now supports a structured scale boundary: named Qwen2.5-7B "
            "answer-interface rows are positive, while the tested Qwen2.5-1.5B and "
            "Qwen2.5-3B fixed/functional/eligible transfer gates are negative."
        )
        allowed_now = (
            "Write Stage-24 as named Qwen2.5-7B answer-interface geometry, "
            "Stage-22/25/26 as controlled Qwen2.5-1.5B negative boundaries, and "
            "Stage-27/28 as completed Qwen2.5-3B negative scale-threshold boundaries."
        )
        forbidden_now = (
            "Do not claim broad model-family transfer, broad internal belief control, "
            "non-final policy/query mediation, complete writer localization, or that "
            "all smaller models/families lack related answer-interface geometry."
        )
    elif stage27_negative:
        decision = "stage29_scale_conditioned_boundary_waiting_for_stage28"
        readiness = "oral_shaped_pending_eligible_rescue"
        paper_action = "run_stage28_before_final_scale_boundary_claim"
        summary = (
            "The 3B functional gate is negative, but the eligible-only rescue has not "
            "closed. Treat the scale boundary as pending until Stage-28 resolves "
            "whether the negative is caused by ineligible item/layer cases."
        )
        allowed_now = (
            "Write Stage-24 as named Qwen2.5-7B answer-interface geometry and "
            "Stage-27 as a negative pre-registered 3B functional gate, pending "
            "Stage-28 eligible-only rescue."
        )
        forbidden_now = (
            "Do not claim a completed 3B scale boundary, broad model-family transfer, "
            "broad internal belief control, or complete writer localization."
        )
    elif stage24_positive and stage22_negative and stage25_negative and stage26_negative:
        decision = "stage29_scale_conditioned_boundary_synthesis_pending_intermediate_scale"
        readiness = "oral_shaped_mechanism_boundary_pending_stage27"
        paper_action = "use_scale_conditioned_geometry_as_current_mechanism_frame_and_finish_stage27"
        summary = (
            "The mechanism object is upgraded from broad model-family transfer to "
            "`scale_conditioned_answer_interface_geometry`. The current evidence "
            "supports a 7B named answer-interface positive plus controlled 1.5B "
            "negative boundaries. Stage-27/28 remain the active intermediate-scale "
            "falsification gate, not a completed scientific result."
        )
        allowed_now = (
            "Write Stage-24 as named Qwen2.5-7B answer-interface geometry and "
            "Stage-22/25/26 as controlled Qwen2.5-1.5B negative boundaries. "
            "Frame Stage-27/28 as the active intermediate-scale falsification gate."
        )
        forbidden_now = (
            "Do not claim broad model-family transfer, broad internal belief control, "
            "non-final policy/query mediation, complete writer localization, or any "
            "3B positive/negative result before a completed Stage-27 effect file is audited."
        )
    else:
        decision = "stage29_scale_conditioned_synthesis_incomplete"
        readiness = "missing_required_positive_or_negative_inputs"
        paper_action = "repair_stage22_to_stage28_inputs_before_claim_update"
        summary = (
            "The scale-conditioned mechanism synthesis is incomplete because one or "
            "more required positive/negative inputs are missing."
        )
        allowed_now = "Repair the required Stage-22 to Stage-28 inputs before updating paper claims."
        forbidden_now = "Do not use Stage-29 as a paper-facing mechanism claim until the inputs are repaired."
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "mother_object": "scale_conditioned_answer_interface_geometry",
        "not_about": "broad model-family transfer or a portable hidden belief controller",
        "about": (
            "whether typed answer-interface geometry is present on named 7B rows, "
            "blocked by controlled 1.5B transfer repairs, and falsifiable at an "
            "intermediate scale under the same split-half answer-simplex gate"
        ),
        "unavoidable_artifact": "scale x gate x result x allowed-claim matrix",
        "summary": summary,
        "stage27_background_status": stage27_status,
        "allowed_now": allowed_now,
        "forbidden_now": forbidden_now,
        "promotion_outcomes": [
            {
                "condition": "Stage-27 passes",
                "claim": "named intermediate-scale functional answer-interface rows",
                "boundary": "still not broad model-family transfer",
            },
            {
                "condition": "Stage-27 fails and Stage-28 passes",
                "claim": "eligible-conditioned intermediate-scale answer-interface rows",
                "boundary": "unconditional 3B transfer remains blocked",
            },
            {
                "condition": "Stage-27 fails and Stage-28 fails",
                "claim": "structured scale-conditioned boundary: 7B positive, tested 1.5B and 3B negative",
                "boundary": "does not imply all smaller models or families lack the mechanism",
            },
        ],
    }


def _markdown(
    decision: dict[str, Any],
    matrix_rows: list[dict[str, Any]],
    claim_rows: list[dict[str, str]],
) -> str:
    lines = [
        "# Stage-29 Scale-Conditioned Mechanism Synthesis",
        "",
        "## Direct Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Paper action: `{decision['paper_action']}`",
        "",
        decision["summary"],
        "",
        "## Not About X, About Y",
        "",
        f"- Not about: {decision['not_about']}.",
        f"- About: {decision['about']}.",
        f"- Unavoidable artifact: `{decision['unavoidable_artifact']}`.",
        "",
        "## Scale x Gate Matrix",
        "",
        "| scale slot | model | stage | gate | status | result | boundary |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in matrix_rows:
        lines.append(
            "| {scale_slot} | `{model}` | `{stage}` | {gate_type} | `{status}` | {result_summary} | {claim_boundary} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Claim Ladder",
            "",
            "| level | allowed claim | evidence | forbidden extension |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in claim_rows:
        lines.append(
            "| {claim_level} | {claim} | {evidence} | {forbidden_extension} |".format(**row)
        )
    status = decision["stage27_background_status"]
    lines.extend(
        [
            "",
            "## Stage-27 Run Status",
            "",
            f"- Status: `{status['status']}`",
            f"- No-Xet PID: `{status.get('no_xet_pid', '')}` alive=`{status.get('no_xet_pid_alive', False)}`",
            f"- Effect rows: `{status.get('n_effect_rows', 0)}`",
            f"- Partial checkpoint rows: `{status.get('n_partial_effect_rows', 0)}`",
            f"- Effect path: `{status.get('effect_path', '')}`",
            f"- Partial effect path: `{status.get('partial_effect_path', '')}`",
            f"- Log: `{status.get('no_xet_log', '')}`",
            "",
            "This is deliberately recorded as run/resource status. The scientific "
            "3B claim is taken from the audited Stage-27/28 decision rows above, not "
            "from PID or checkpoint state.",
            "",
            "## Promotion Outcomes",
            "",
        ]
    )
    for row in decision["promotion_outcomes"]:
        lines.append(f"- If {row['condition']}: {row['claim']}; boundary: {row['boundary']}.")
    lines.extend(
        [
            "",
            "## Current Claim Boundary",
            "",
            decision["allowed_now"],
            "",
            decision["forbidden_now"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    decisions = {name: _read_json(PROTO_DIR / path) for name, path in DECISION_FILES.items()}
    stage27_status = _stage27_background_status(STAGE27_RUN_DIR)
    matrix_rows = _matrix_rows(decisions, stage27_status)
    claim_rows = _claim_rows(decisions)
    decision = _decide(decisions, stage27_status)
    _write_csv(PROTO_DIR / "stage29_scale_conditioned_mechanism_matrix.csv", matrix_rows)
    _write_csv(PROTO_DIR / "stage29_scale_conditioned_mechanism_claim_ladder.csv", claim_rows)
    _write_json(PROTO_DIR / "stage29_scale_conditioned_mechanism_decision.json", decision)
    _write_text(
        PROTO_DIR / "stage29_scale_conditioned_mechanism_audit.md",
        _markdown(decision, matrix_rows, claim_rows),
    )
    print(f"wrote Stage-29 scale-conditioned mechanism synthesis to {PROTO_DIR}")


if __name__ == "__main__":
    main()
