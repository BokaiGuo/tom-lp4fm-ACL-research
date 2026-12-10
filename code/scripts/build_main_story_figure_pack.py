#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"
OUT_DIR = BASE_DIR / "main_story_figure_pack"
QUEUE_STATUS_JSON = BASE_DIR / "high_capacity_anchor_queue_status/high_capacity_anchor_queue_status.json"
DEEPSEEK_STAGE33_DECISION = Path(
    "runs/stage33_high_capacity_anchor_deepseek_hf_mirror_curl_20260713_115406/"
    "audit/stage33_high_capacity_anchor_decision.json"
)
QWEN3_8B_STAGE33_DECISION = Path(
    "runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/"
    "audit/stage33_high_capacity_anchor_decision.json"
)
QWEN25_BASE_STAGE33_DECISION = Path(
    "runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/"
    "audit/stage33_high_capacity_anchor_decision.json"
)
QWEN25_INSTRUCT_SELF_STAGE25_DECISION = (
    BASE_DIR
    / "all_model_all_experiments_20260718/qwen25_7b_instruct/"
    "stage25_functional_answer_simplex/stage25_functional_answer_simplex_model_family_decision.json"
)
QWEN25_INSTRUCT_SELF_STAGE33_DECISION = (
    BASE_DIR
    / "all_model_all_experiments_20260718/qwen25_7b_instruct/"
    "stage33_anchor/stage33_high_capacity_anchor_decision.json"
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _source_exists(paths: list[Path]) -> str:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        return "missing:" + "; ".join(missing)
    return "ok"


def _queue_row(queue_status: dict[str, Any], queue: str) -> dict[str, Any]:
    for row in queue_status.get("rows", []):
        if row.get("queue") == queue:
            return row
    return {}


def _panel_rows(
    stage4_decision: dict[str, Any],
    stage6_decision: dict[str, Any],
    mechanism_object: dict[str, Any],
    stage16_decision: dict[str, Any],
    stage24_decision: dict[str, Any],
    stage30_decision: dict[str, Any],
    stage31_rows: list[dict[str, str]],
    stage32_decision: dict[str, Any],
    stage33_decision: dict[str, Any],
    stage33_text_decision: dict[str, Any],
    stage33_qwen3_decision: dict[str, Any],
    stage33_qwen25_base_decision: dict[str, Any],
    stage25_self_decision: dict[str, Any],
    stage33_self_decision: dict[str, Any],
) -> list[dict[str, Any]]:
    stage4_values = stage4_decision.get("stage4_key_values", {})
    stage16_budget_rows = stage16_decision.get("n_budget_shortcut_gate_passed_rows", "")
    stage16_total_rows = stage16_decision.get("n_complete_rows", "")
    stage16_residual_rows = stage16_decision.get("n_residual_mediation_gate_passed_rows", "")
    stage24_passed = stage24_decision.get("n_answer_simplex_subspace_gate_passed_rows", "")
    stage24_total = stage24_decision.get("n_complete_rows", "")
    boundary_positive = sum(1 for row in stage31_rows if row.get("status") == "positive")
    boundary_negative = sum(1 for row in stage31_rows if row.get("status") == "negative")
    text_anchor_passed = stage33_text_decision.get("n_high_capacity_anchor_gate_passed_rows", "")
    text_anchor_total = stage33_text_decision.get("n_complete_rows", "")
    text_anchor_metric = ""
    if text_anchor_passed != "" or text_anchor_total != "":
        text_anchor_metric = f"; DeepSeek text anchor {text_anchor_passed}/{text_anchor_total}"
    qwen3_anchor_metric = ""
    qwen3_passed = stage33_qwen3_decision.get("n_high_capacity_anchor_gate_passed_rows", "")
    qwen3_total = stage33_qwen3_decision.get("n_complete_rows", "")
    if qwen3_passed != "" or qwen3_total != "":
        qwen3_anchor_metric = f"; Qwen3-8B anchor {qwen3_passed}/{qwen3_total}"
    qwen25_base_anchor_metric = ""
    qwen25_base_passed = stage33_qwen25_base_decision.get(
        "n_high_capacity_anchor_gate_passed_rows", ""
    )
    qwen25_base_total = stage33_qwen25_base_decision.get("n_complete_rows", "")
    if qwen25_base_passed != "" or qwen25_base_total != "":
        qwen25_base_anchor_metric = (
            f"; Qwen2.5-7B base anchor {qwen25_base_passed}/{qwen25_base_total}"
        )
    self_functional_metric = ""
    self_functional_passed = stage25_self_decision.get(
        "n_functional_model_family_gate_passed_rows", ""
    )
    self_functional_total = stage25_self_decision.get("n_source_rows", "")
    if self_functional_passed != "" or self_functional_total != "":
        self_functional_metric = f"7B self functional {self_functional_passed}/{self_functional_total}"
    self_anchor_metric = ""
    self_anchor_passed = stage33_self_decision.get("n_high_capacity_anchor_gate_passed_rows", "")
    self_anchor_total = stage33_self_decision.get("n_complete_rows", "")
    if self_anchor_passed != "" or self_anchor_total != "":
        self_anchor_metric = f"7B self anchor rerun {self_anchor_passed}/{self_anchor_total}"

    return [
        {
            "panel": "A",
            "paper_label": "Accuracy Is Non-Identifying",
            "scientific_object": "typed answer-controller mixture",
            "key_message": "Raw false-belief correctness hides whether belief, reality, other-agent, object-distractor, or policy produced the answer.",
            "evidence_status": "validated_behavioral_axis",
            "summary_metric": f"{stage6_decision.get('n_gate_passed', '')}/{stage6_decision.get('n_summary_rows', '')} pressure-world cells pass behavioral arbitration gates",
            "figure_encoding": "show typed pressure worlds as controller-outcome cells rather than accuracy bars",
            "source_artifacts": "results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_summary.csv; results/oral_readiness_pack_20260707/stage6_counterfactual_worlds/counterfactual_world_decision.json",
            "source_status": _source_exists(
                [
                    BASE_DIR / "stage6_counterfactual_worlds/counterfactual_world_summary.csv",
                    BASE_DIR / "stage6_counterfactual_worlds/counterfactual_world_decision.json",
                ]
            ),
            "allowed_claim": "Typed pressure worlds expose answer-controller arbitration hidden by raw false-belief accuracy.",
            "forbidden_claim": "Do not claim that behavioral world flips prove an internal causal belief controller.",
            "next_priority": "use as the opening result and define typed candidate channels before any mechanism language",
        },
        {
            "panel": "B",
            "paper_label": "Readable Belief Is Not Answer Control",
            "scientific_object": "readability-control dissociation",
            "key_message": "Query-local belief is decodable under controls, but story/query rescue is negligible and causal-controller language remains blocked.",
            "evidence_status": "validated_mechanism_boundary",
            "summary_metric": (
                "query acc "
                + _fmt(stage4_values.get("query_binding_accuracy"))
                + ", query selectivity "
                + _fmt(stage4_values.get("query_binding_selectivity"))
                + ", description selectivity "
                + _fmt(stage4_values.get("description_last_selectivity"))
                + ", story/query recovery "
                + _fmt(stage4_values.get("story_query_recovery"), 4)
            ),
            "figure_encoding": "contrast query-local probe readability with description/random controls and failed story/query causal rescue",
            "source_artifacts": "results/oral_readiness_pack_20260707/stage4_probe_site_dissociation/stage4_probe_family_summary.csv; results/oral_readiness_pack_20260707/stage4_probe_site_dissociation/stage4_paper_decision.json",
            "source_status": _source_exists(
                [
                    BASE_DIR / "stage4_probe_site_dissociation/stage4_probe_family_summary.csv",
                    BASE_DIR / "stage4_probe_site_dissociation/stage4_paper_decision.json",
                ]
            ),
            "allowed_claim": stage4_decision.get(
                "allowed_claim",
                "Readable belief states and answer-controlling states dissociate under pressure.",
            ),
            "forbidden_claim": stage4_decision.get(
                "forbidden_claim",
                "Do not claim that query-binding is the causal answer controller.",
            ),
            "next_priority": "make this the surprise, not a side diagnostic: probe success does not settle answer control",
        },
        {
            "panel": "C",
            "paper_label": "The Answer Interface Is a Budgeted Surface",
            "scientific_object": "typed flip budget and final-readout shortcut boundary",
            "key_message": "Failed steering is better explained as failure to cross typed answer-channel budgets; raw multi-site effects collapse to direct final-readout controls.",
            "evidence_status": "validated_answer_interface_boundary",
            "summary_metric": (
                f"{mechanism_object.get('n_budget_gate_passed', '')}/{mechanism_object.get('n_budget_summary_rows', '')} budget rows pass; "
                f"{stage16_budget_rows}/{stage16_total_rows} budget shortcut rows pass; "
                f"{stage16_residual_rows}/{stage16_total_rows} residual mediation rows pass"
            ),
            "figure_encoding": "draw a channel-budget crossing diagram paired with final-only versus residualized no-final intervention bars",
            "source_artifacts": "results/oral_readiness_pack_20260707/mechanism_object_pivot/typed_controller_flip_budget_summary.csv; results/oral_readiness_pack_20260707/mechanism_object_pivot/selected_mechanism_object.json; results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage16_readout_shortcut_decision.json",
            "source_status": _source_exists(
                [
                    BASE_DIR / "mechanism_object_pivot/typed_controller_flip_budget_summary.csv",
                    BASE_DIR / "mechanism_object_pivot/selected_mechanism_object.json",
                    PROTO_DIR / "stage16_readout_shortcut_decision.json",
                ]
            ),
            "allowed_claim": "Typed flip budgets define a sharper answer-interface mechanism object than single-direction belief steering; current causal evidence supports a bounded final-readout shortcut boundary.",
            "forbidden_claim": "Do not claim policy-channel mediation, non-final query mediation, or selective causal belief control.",
            "next_priority": "use this panel to demote old hidden-direction claims and motivate the named answer-interface geometry",
        },
        {
            "panel": "D",
            "paper_label": "Named 7B Geometry Has Capacity and Compression Boundaries",
            "scientific_object": "capacity-thresholded answer-interface geometry",
            "key_message": "Named Qwen2.5-7B-Instruct rows survive held-out, answer-simplex, same-checkpoint functional-layer, and same-checkpoint anchor-rerun controls, while tested scale, compression, decoder-family, and alternate high-capacity text anchors do not reproduce the geometry.",
            "evidence_status": "validated_capacity_boundary_not_broad_transfer",
            "summary_metric": (
                f"7B answer-simplex {stage24_passed}/{stage24_total}; "
                f"{self_functional_metric}; "
                f"{self_anchor_metric}; "
                f"boundary map {boundary_positive} positive / {boundary_negative} negative cells; "
                f"shared basis {stage32_decision.get('n_shared_answer_interface_basis_gate_passed_rows', '')}/{stage32_decision.get('n_complete_rows', '')}; "
                f"VL anchor {stage33_decision.get('n_high_capacity_anchor_gate_passed_rows', '')}/{stage33_decision.get('n_complete_rows', '')}"
                f"{text_anchor_metric}"
                f"{qwen3_anchor_metric}"
                f"{qwen25_base_anchor_metric}"
            ),
            "figure_encoding": "show 7B-Instruct positive stability and same-checkpoint rerun next to repaired scale negatives, shared-basis failure, high-capacity text-anchor specificity/leak failures, and VL decoder-family boundary",
            "source_artifacts": "results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage24_answer_simplex_subspace_decision.json; results/oral_readiness_pack_20260707/all_model_all_experiments_20260718/qwen25_7b_instruct/stage25_functional_answer_simplex/stage25_functional_answer_simplex_model_family_decision.json; results/oral_readiness_pack_20260707/all_model_all_experiments_20260718/qwen25_7b_instruct/stage33_anchor/stage33_high_capacity_anchor_decision.json; results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage31_capacity_boundary_figure_cells.csv; results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage32_shared_answer_interface_basis_decision.json; results/oral_readiness_pack_20260707/stage14_flip_budget_intervention_protocol/stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json; runs/stage33_high_capacity_anchor_deepseek_hf_mirror_curl_20260713_115406/audit/stage33_high_capacity_anchor_decision.json; runs/stage33_high_capacity_anchor_qwen3_8b_offload_after_qwen25_20260713/audit/stage33_high_capacity_anchor_decision.json; runs/stage33_high_capacity_anchor_qwen25_7b_base_after_qwen3_20260713/audit/stage33_high_capacity_anchor_decision.json",
            "source_status": _source_exists(
                [
                    PROTO_DIR / "stage24_answer_simplex_subspace_decision.json",
                    QWEN25_INSTRUCT_SELF_STAGE25_DECISION,
                    QWEN25_INSTRUCT_SELF_STAGE33_DECISION,
                    PROTO_DIR / "stage31_capacity_boundary_figure_cells.csv",
                    PROTO_DIR / "stage32_shared_answer_interface_basis_decision.json",
                    PROTO_DIR / "stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json",
                    DEEPSEEK_STAGE33_DECISION,
                    QWEN3_8B_STAGE33_DECISION,
                    QWEN25_BASE_STAGE33_DECISION,
                ]
            ),
            "allowed_claim": stage30_decision.get(
                "core_thesis",
                "The supported mechanism object is capacity-thresholded answer-interface geometry.",
            ),
            "forbidden_claim": "Do not claim broad model-family transfer, broad internal belief control, one shared low-rank controller, or that the tested VL/text-anchor negatives cover all 7B text-only anchors.",
            "next_priority": "turn the completed positive/negative anchor signatures into the main boundary figure; current all-model queue is useful for provenance and additional falsification, not for broadening claims until more rows pass unchanged gates",
        },
    ]


def _spine_rows() -> list[dict[str, str]]:
    return [
        {
            "step": "1",
            "from_object": "false-belief accuracy",
            "to_object": "typed answer-controller arbitration",
            "reviewer_hook": "Correctness is a mixed observable, not a mechanism variable.",
            "main_panel": "A",
            "paper_move": "open the paper by replacing score reporting with typed controller attribution",
        },
        {
            "step": "2",
            "from_object": "readable queried belief",
            "to_object": "readability-control dissociation",
            "reviewer_hook": "A belief can be readable without being the answer controller.",
            "main_panel": "B",
            "paper_move": "turn probe success into a surprising negative-control result",
        },
        {
            "step": "3",
            "from_object": "single hidden belief direction",
            "to_object": "typed answer-channel flip budget",
            "reviewer_hook": "Moving a margin is not enough; the target channel must cross the argmax budget.",
            "main_panel": "C",
            "paper_move": "make budget crossing, not vector effect size, the mechanism object",
        },
        {
            "step": "4",
            "from_object": "raw multi-site effects",
            "to_object": "bounded final-readout shortcut",
            "reviewer_hook": "The apparent internal mediation is explained by final answer-interface control.",
            "main_panel": "C",
            "paper_move": "use controls as an attack closure rather than as failed mechanism chasing",
        },
        {
            "step": "5",
            "from_object": "named Qwen2.5-7B rows",
            "to_object": "capacity-thresholded answer-interface geometry",
            "reviewer_hook": "Positive and negative results form one boundary map.",
            "main_panel": "D",
            "paper_move": "claim named 7B geometry, then immediately show scale, compression, decoder-family, and clean text-anchor boundaries",
        },
    ]


def _claim_boundary_rows(queue_status: dict[str, Any]) -> list[dict[str, str]]:
    _ = queue_status
    second_anchor_boundary = (
        "DeepSeek-R1-Distill-Qwen-7B, Qwen3-8B, Qwen2.5-7B base, and the "
        "Qwen2.5-VL-7B text-decoder fallback all fail to reproduce the named "
        "Qwen2.5-7B-Instruct rows under unchanged gates; this strengthens the "
        "anchor/interface boundary but does not prove all 7B text-only checkpoints fail."
    )
    return [
        {
            "claim_class": "can_write",
            "claim": "False-belief accuracy is non-identifying under typed pressure.",
            "why": "Controller identity changes while the task surface remains fixed.",
        },
        {
            "claim_class": "can_write",
            "claim": "Readable belief and answer control dissociate under pressure.",
            "why": "Query-local probe readability is strong, but guarded causal rescue/control gates do not support portability.",
        },
        {
            "claim_class": "can_write",
            "claim": "The answer interface is a budgeted typed arbitration surface.",
            "why": "Flip-budget and final-readout shortcut audits explain why margin movement does not become selective answer control.",
        },
        {
            "claim_class": "can_write",
            "claim": "Qwen2.5-7B-Instruct has named, held-out replicated, same-checkpoint functionally stable, and same-checkpoint anchor-rerun stable typed answer-interface geometry rows.",
            "why": "Named rows pass held-out, answer-simplex, self functional-layer, and self anchor-rerun controls under matched gates.",
        },
        {
            "claim_class": "can_write",
            "claim": "The current evidence supports a capacity/compression/anchor boundary map, not broad transfer.",
            "why": "Tested 1.5B, 3B, shared-basis, Qwen2.5-7B base, Qwen3-8B, VL decoder-family, and clean DeepSeek text-anchor gates are negative under matched controls.",
        },
        {
            "claim_class": "cannot_write",
            "claim": "The queried belief is the portable causal answer controller.",
            "why": "Readability is not sufficient and the causal controls block this language.",
        },
        {
            "claim_class": "cannot_write",
            "claim": "Policy-channel mediation or non-final query mediation has been demonstrated.",
            "why": "Residualized no-final controls collapse and final-readout shortcuts explain the raw effects.",
        },
        {
            "claim_class": "cannot_write",
            "claim": "The named rows broadly transfer across model families or all 7B anchors.",
            "why": second_anchor_boundary,
        },
        {
            "claim_class": "cannot_write",
            "claim": "The result localizes a complete internal writer or one global low-rank controller.",
            "why": "Component, distributed-writer, and shared-basis gates remain negative.",
        },
    ]


def _decision(panel_rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_ok = all(row["source_status"] == "ok" for row in panel_rows)
    return {
        "decision": "main_story_figure_pack_ready" if source_ok else "main_story_figure_pack_incomplete",
        "readiness": "paper_facing_story_spine_ready" if source_ok else "missing_source_artifacts",
        "mother_object": "typed answer-interface arbitration geometry",
        "main_thesis": (
            "False-belief accuracy is non-identifying; under typed pressure, readable "
            "belief can lose answer control, and the defensible mechanism object is a "
            "capacity-thresholded answer-interface geometry with explicit scale, "
            "compression, decoder-family, and clean text-anchor boundaries."
        ),
        "n_panels": len(panel_rows),
        "source_statuses": {row["panel"]: row["source_status"] for row in panel_rows},
        "paper_action": "use_as_main_figure_story_spine_and_claim_boundary_pack",
        "oral_verdict": "oral_shaped_mechanism_boundary_not_internal_causal_oral_ready",
    }


def _markdown(
    decision: dict[str, Any],
    panel_rows: list[dict[str, Any]],
    spine_rows: list[dict[str, str]],
    claim_rows: list[dict[str, str]],
    preflight_decision: dict[str, Any],
    queue_status: dict[str, Any],
) -> str:
    can_write = [row for row in claim_rows if row["claim_class"] == "can_write"]
    cannot_write = [row for row in claim_rows if row["claim_class"] == "cannot_write"]
    lines = [
        "# Main Story Figure Pack",
        "",
        "This pack is the paper-facing source for the current Figure 1 story spine. "
        "Panel titles are intentionally stage-free; internal artifact paths remain "
        "only as provenance.",
        "",
        "## Direct Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Oral verdict: `{decision['oral_verdict']}`",
        f"- Mother object: `{decision['mother_object']}`",
        "",
        "## One-Sentence Story",
        "",
        decision["main_thesis"],
        "",
        "## Figure 1 Blueprint",
        "",
        "| panel | label | object | message | metric |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in panel_rows:
        lines.append(
            "| {panel} | {paper_label} | {scientific_object} | {key_message} | {summary_metric} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Argument Spine",
            "",
            "| step | from | to | reviewer hook | panel |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in spine_rows:
        lines.append(
            "| {step} | {from_object} | {to_object} | {reviewer_hook} | {main_panel} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Caption Stub",
            "",
            "False-belief accuracy is non-identifying in LLM Theory-of-Mind. "
            "Typed pressure worlds reveal that the same question can be answered by "
            "belief, reality, other-agent, object-distractor, or policy channels. "
            "Query-local belief is readable under controls, but guarded interventions "
            "block portable causal answer-controller claims. Typed answer-channel "
            "flip budgets and final-readout controls identify the answer interface as "
            "the current mechanism boundary. Named Qwen2.5-7B answer-interface rows "
            "replicate under held-out, answer-simplex, same-checkpoint "
            "functional-layer, and same-checkpoint anchor-rerun controls, while tested 1.5B/3B scale transfers, "
            "shared-basis compression, Qwen2.5-7B base, Qwen3-8B, "
            "Qwen2.5-VL-7B text-decoder fallback, and a clean "
            "DeepSeek-R1-Distill-Qwen-7B text anchor do not reproduce the geometry "
            "under unchanged gates.",
            "",
            "## Can Write",
            "",
        ]
    )
    for row in can_write:
        lines.append(f"- {row['claim']}")
    lines.extend(["", "## Cannot Write", ""])
    for row in cannot_write:
        lines.append(f"- {row['claim']}")
    deepseek_row = _queue_row(queue_status, "deepseek_text_anchor")
    deepseek_audit = deepseek_row.get("stage33_status", "")
    if deepseek_audit == "stage33_high_capacity_anchor_not_replicated":
        qwen3_decision = _read_json(QWEN3_8B_STAGE33_DECISION)
        qwen25_base_decision = _read_json(QWEN25_BASE_STAGE33_DECISION)
        stage25_self_decision = _read_json(QWEN25_INSTRUCT_SELF_STAGE25_DECISION)
        stage33_self_decision = _read_json(QWEN25_INSTRUCT_SELF_STAGE33_DECISION)
        qwen3_negative = qwen3_decision.get("decision") == "stage33_high_capacity_anchor_not_replicated"
        qwen25_base_negative = (
            qwen25_base_decision.get("decision") == "stage33_high_capacity_anchor_not_replicated"
        )
        self_positive = (
            stage25_self_decision.get("decision")
            == "stage25_functional_answer_simplex_model_family_replicated_all_named_rows"
        )
        self_anchor_positive = (
            stage33_self_decision.get("decision")
            == "stage33_high_capacity_anchor_replicated_all_named_rows"
        )
        if qwen3_negative and qwen25_base_negative and self_positive and self_anchor_positive:
            next_priority = (
                "The main experimental story should now move from anchor hunting to "
                "failure-signature reporting. Qwen2.5-7B-Instruct self functional "
                "sweep and same-checkpoint anchor rerun are both positive at 3/3 rows, while DeepSeek-R1-Distill-Qwen-7B, "
                "Qwen3-8B, Qwen2.5-7B base, and Qwen2.5-VL-7B text-decoder anchors "
                "are all 0/3 under unchanged Stage-33 gates. The next paper-facing "
                "task is a Figure 1D boundary/signature panel, not broader transfer "
                "language."
            )
        else:
            next_priority = (
                "The clean second text-only high-capacity anchor is complete and negative. "
                "Use any remaining queued high-capacity rows only after their completed "
                "decision JSONs exist; do not broaden the claim from partial rows."
            )
    elif str(deepseek_audit).startswith("stage33_high_capacity_anchor_replicated"):
        next_priority = (
            "The clean DeepSeek text anchor has a completed positive Stage-33 audit "
            "for gate-passed named rows. Update the claim ladder only for those rows, "
            "then use the queued Qwen2.5 base and Qwen3 anchors to test whether this "
            "is broad high-capacity transfer or a narrower checkpoint/family effect."
        )
    elif deepseek_row.get("status") == "stage33_running":
        next_priority = (
            "The next material experiment is already running: the clean text-only "
            "high-capacity anchor "
            f"`{deepseek_row.get('model', preflight_decision.get('selected_anchor_model', ''))}` "
            "has complete local weights and Stage-33 is producing partial real rows. "
            "Do not change the claim until the completed high-capacity anchor audit "
            "promotes or rejects second-anchor replication under the unchanged gates."
        )
    elif preflight_decision:
        if preflight_decision.get("decision") == "second_text_anchor_preflight_ready":
            next_priority = (
                "The next material experiment is ready to run: execute the clean "
                f"second text-only high-capacity anchor `{preflight_decision.get('selected_anchor_model', '')}` "
                "under unchanged held-out, answer-simplex, coverage, budget, argmax, leak, and specificity gates."
            )
        else:
            incomplete = ", ".join(preflight_decision.get("artifact_incomplete_models", [])) or "none"
            missing = ", ".join(preflight_decision.get("missing_or_unreadable_models", [])) or "none"
            next_priority = (
                "The next material experiment remains a clean second text-only high-capacity anchor, "
                "but the current local preflight is artifact-blocked: incomplete models = "
                f"{incomplete}; missing/unreadable models = {missing}. "
                "Complete or mount a runnable text-only >=7B non-reference model before changing the claim."
            )
    else:
        next_priority = (
            "The only experiment that materially broadens the main claim is a clean "
            "second text-only high-capacity anchor with complete local weights and "
            "unchanged held-out, answer-simplex, coverage, budget, argmax, leak, and "
            "specificity gates. Repeating old final-token direction, non-final "
            "mediation, fixed-layer, or shared-basis retries does not upgrade the "
            "paper object."
        )

    lines.extend(
        [
            "",
            "## Next Experiment Priority",
            "",
            next_priority,
            "",
            "## Output Files",
            "",
            "- `main_story_figure_panels.csv`",
            "- `main_story_spine_edges.csv`",
            "- `main_story_claim_boundary.csv`",
            "- `main_story_decision.json`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    stage4_decision = _read_json(BASE_DIR / "stage4_probe_site_dissociation/stage4_paper_decision.json")
    stage6_decision = _read_json(BASE_DIR / "stage6_counterfactual_worlds/counterfactual_world_decision.json")
    mechanism_object = _read_json(BASE_DIR / "mechanism_object_pivot/selected_mechanism_object.json")
    stage16_decision = _read_json(PROTO_DIR / "stage16_readout_shortcut_decision.json")
    stage24_decision = _read_json(PROTO_DIR / "stage24_answer_simplex_subspace_decision.json")
    stage30_decision = _read_json(PROTO_DIR / "stage30_capacity_threshold_oral_pack_decision.json")
    stage31_rows = _read_csv(PROTO_DIR / "stage31_capacity_boundary_figure_cells.csv")
    stage32_decision = _read_json(PROTO_DIR / "stage32_shared_answer_interface_basis_decision.json")
    stage33_decision = _read_json(
        PROTO_DIR / "stage33b_vl_text_decoder_anchor/stage33_high_capacity_anchor_decision.json"
    )
    stage33_text_decision = _read_json(DEEPSEEK_STAGE33_DECISION)
    stage33_qwen3_decision = _read_json(QWEN3_8B_STAGE33_DECISION)
    stage33_qwen25_base_decision = _read_json(QWEN25_BASE_STAGE33_DECISION)
    stage25_self_decision = _read_json(QWEN25_INSTRUCT_SELF_STAGE25_DECISION)
    stage33_self_decision = _read_json(QWEN25_INSTRUCT_SELF_STAGE33_DECISION)
    preflight_decision = _read_json(
        BASE_DIR / "second_text_anchor_preflight/second_text_anchor_preflight_decision.json"
    )
    queue_status = _read_json(QUEUE_STATUS_JSON)

    panel_rows = _panel_rows(
        stage4_decision,
        stage6_decision,
        mechanism_object,
        stage16_decision,
        stage24_decision,
        stage30_decision,
        stage31_rows,
        stage32_decision,
        stage33_decision,
        stage33_text_decision,
        stage33_qwen3_decision,
        stage33_qwen25_base_decision,
        stage25_self_decision,
        stage33_self_decision,
    )
    spine_rows = _spine_rows()
    claim_rows = _claim_boundary_rows(queue_status)
    decision = _decision(panel_rows)

    _write_csv(OUT_DIR / "main_story_figure_panels.csv", panel_rows)
    _write_csv(OUT_DIR / "main_story_spine_edges.csv", spine_rows)
    _write_csv(OUT_DIR / "main_story_claim_boundary.csv", claim_rows)
    _write_json(OUT_DIR / "main_story_decision.json", decision)
    _write_text(
        OUT_DIR / "main_story_figure_pack.md",
        _markdown(decision, panel_rows, spine_rows, claim_rows, preflight_decision, queue_status),
    )

    print(f"wrote main story figure pack to {OUT_DIR}")


if __name__ == "__main__":
    main()
