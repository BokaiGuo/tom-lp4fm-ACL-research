#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"

DECISION_FILES = {
    "stage22": "stage22_model_family_replication_decision.json",
    "stage23": "stage23_heldout_item_replication_decision.json",
    "stage24": "stage24_answer_simplex_subspace_decision.json",
    "stage25": "stage25_functional_answer_simplex_model_family_decision.json",
    "stage26": "stage26_eligible_functional_answer_simplex_decision.json",
    "stage27": "stage27_scale_threshold_answer_simplex_decision.json",
    "stage28": "stage28_eligible_scale_threshold_decision.json",
    "stage29": "stage29_scale_conditioned_mechanism_decision.json",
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


def _is_positive(decision: dict[str, Any], names: set[str]) -> bool:
    return decision.get("decision") in names


def _is_negative(decision: dict[str, Any], name: str) -> bool:
    return decision.get("decision") == name


def _count(decision: dict[str, Any], key: str) -> str:
    value = decision.get(key, "NA")
    return str(value if value not in {None, ""} else "NA")


def _scale_rows(decisions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    stage22 = decisions["stage22"]
    stage23 = decisions["stage23"]
    stage24 = decisions["stage24"]
    stage25 = decisions["stage25"]
    stage26 = decisions["stage26"]
    stage27 = decisions["stage27"]
    stage28 = decisions["stage28"]
    return [
        {
            "paper_role": "positive_anchor",
            "scale": "7B",
            "model": stage23.get("reference_model", "Qwen/Qwen2.5-7B-Instruct"),
            "stage": "stage23",
            "gate": "same_model_heldout_item_readout_subspace",
            "result": f"{_count(stage23, 'n_heldout_item_replication_gate_passed_rows')}/{_count(stage23, 'n_cell_layer_rows')} pass",
            "reviewer_attack_closed": "item cherry-picking within the original 7B grid",
            "paper_claim": "same-model held-out-item stability for named readout rows",
            "boundary": "not model-family transfer",
        },
        {
            "paper_role": "positive_anchor",
            "scale": "7B",
            "model": stage24.get("reference_model", "Qwen/Qwen2.5-7B-Instruct"),
            "stage": "stage24",
            "gate": "typed_answer_simplex_subspace",
            "result": f"{_count(stage24, 'n_answer_simplex_subspace_gate_passed_rows')}/{_count(stage24, 'n_cell_layer_rows')} pass",
            "reviewer_attack_closed": "one-dimensional target-vs-current competitor artifact",
            "paper_claim": "named 7B typed answer-interface geometry",
            "boundary": "named rows only; not broad hidden belief control",
        },
        {
            "paper_role": "small_scale_boundary",
            "scale": "1.5B",
            "model": stage22.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage22",
            "gate": "fixed_layer_second_scale_readout_subspace",
            "result": f"{_count(stage22, 'n_model_family_replication_gate_passed_rows')}/{_count(stage22, 'n_cell_layer_rows')} pass",
            "reviewer_attack_closed": "direct fixed-layer portability",
            "paper_claim": "negative second-scale fixed-layer boundary",
            "boundary": "does not invalidate the 7B named rows",
        },
        {
            "paper_role": "small_scale_boundary",
            "scale": "1.5B",
            "model": stage25.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage25",
            "gate": "split_half_functional_answer_simplex_layer_sweep",
            "result": f"{_count(stage25, 'n_functional_model_family_gate_passed_rows')}/{_count(stage25, 'n_source_rows')} pass over {_count(stage25, 'n_layer_rows')} layer rows",
            "reviewer_attack_closed": "wrong anatomical layer explanation",
            "paper_claim": "negative functional transfer boundary at 1.5B",
            "boundary": "not a broad statement about all small models",
        },
        {
            "paper_role": "small_scale_rescue_boundary",
            "scale": "1.5B",
            "model": stage25.get("replication_model", "Qwen/Qwen2.5-1.5B-Instruct"),
            "stage": "stage26",
            "gate": "eligible_only_functional_rescue",
            "result": f"{_count(stage26, 'n_eligible_functional_gate_passed_rows')}/{_count(stage26, 'n_source_rows')} pass",
            "reviewer_attack_closed": "no remaining target budget or already-target item/layer cases",
            "paper_claim": "1.5B negative is not explained by eligibility artifacts",
            "boundary": "eligible filtering does not authorize transfer language",
        },
        {
            "paper_role": "intermediate_scale_boundary",
            "scale": "3B",
            "model": stage27.get("scale_model", "Qwen/Qwen2.5-3B-Instruct"),
            "stage": "stage27",
            "gate": "split_half_functional_answer_simplex_scale_threshold",
            "result": f"{_count(stage27, 'n_functional_model_family_gate_passed_rows')}/{_count(stage27, 'n_source_rows')} pass over {_count(stage27, 'n_layer_rows')} layer rows",
            "reviewer_attack_closed": "missing intermediate scale between 1.5B negative and 7B positive",
            "paper_claim": "negative tested intermediate-scale boundary",
            "boundary": "does not prove all intermediate or smaller models lack related geometry",
        },
        {
            "paper_role": "intermediate_scale_rescue_boundary",
            "scale": "3B",
            "model": stage28.get("scale_model", "Qwen/Qwen2.5-3B-Instruct"),
            "stage": "stage28",
            "gate": "eligible_only_intermediate_scale_rescue",
            "result": f"{_count(stage28, 'n_eligible_functional_gate_passed_rows')}/{_count(stage28, 'n_source_rows')} pass",
            "reviewer_attack_closed": "3B negative caused only by behaviorally ineligible item/layer cases",
            "paper_claim": "3B negative persists after eligible-only rescue",
            "boundary": "not broad model-family transfer or hidden controller evidence",
        },
    ]


def _claim_rows(decision: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "claim_slot": "main_mechanism_result",
            "allowed_claim": (
                "Pressure-induced answer control exposes capacity-conditioned typed "
                "answer-interface geometry: named 7B rows pass held-out and "
                "answer-simplex gates, while tested 1.5B and 3B scales fail fixed, "
                "functional, and eligible-only transfer gates."
            ),
            "evidence": (
                "Stage-23/24 positives plus Stage-22/25/26/27/28 negatives, synthesized "
                f"by {decision.get('decision', 'missing')}."
            ),
            "forbidden_extension": (
                "Do not write broad model-family transfer, broad internal belief "
                "control, non-final policy/query mediation, or complete writer localization."
            ),
        },
        {
            "claim_slot": "reviewer_attack_closure",
            "allowed_claim": (
                "The negative transfer boundary survives the obvious repair attempts: "
                "fixed layers, split-half functional layer selection, and eligible-only "
                "rescue."
            ),
            "evidence": "Stage-22, Stage-25, Stage-26, Stage-27, and Stage-28 all report 0/3 promoted source rows.",
            "forbidden_extension": "Do not infer that every smaller model or unrelated model family must be negative.",
        },
        {
            "claim_slot": "oral_framing",
            "allowed_claim": (
                "The paper contribution is a mechanism-boundary map and reusable gate "
                "for answer-interface geometry under counterfactual policy pressure, "
                "not a universal hidden-state controller."
            ),
            "evidence": (
                "The generated pack specifies the scale x gate x result matrix, "
                "closed reviewer attacks, allowed claims, and forbidden extensions."
            ),
            "forbidden_extension": "Do not present the pack as internal-causal mechanism oral-ready.",
        },
    ]


def _next_experiment_rows() -> list[dict[str, str]]:
    return [
        {
            "priority": "P0_if_more_gpu",
            "experiment": "capacity_ablation_or_larger_anchor",
            "purpose": (
                "Stress-test whether the 7B positive is a capacity threshold rather "
                "than a single checkpoint artifact."
            ),
            "minimal_design": (
                "Run the Stage-24 answer-simplex gate on one additional >=7B Qwen-family "
                "or capacity-ablation anchor, using the same named rows and matched controls."
            ),
            "promotion_condition": "Named rows pass held-out answer-simplex gates without relaxing thresholds.",
            "claim_if_positive": "capacity-threshold geometry has a second high-capacity anchor.",
            "claim_if_negative": "current contribution remains a single-7B positive boundary map.",
        },
        {
            "priority": "P0_no_gpu_or_low_gpu",
            "experiment": "paper_figure_boundary_map",
            "purpose": "Convert completed Stage-23 to Stage-28 evidence into the central mechanism figure.",
            "minimal_design": (
                "Plot model scale on one axis and gate strength on the other: held-out, "
                "answer-simplex, fixed transfer, functional transfer, and eligible rescue."
            ),
            "promotion_condition": "Every cell links to the audited decision JSON and matrix row.",
            "claim_if_positive": "submission-ready mechanism-boundary figure.",
            "claim_if_negative": "do not submit mechanism section until provenance gaps are fixed.",
        },
        {
            "priority": "P1",
            "experiment": "within_7b_causal_subspace_compression",
            "purpose": (
                "If a stronger internal mechanism is still needed, test whether the "
                "7B answer-interface geometry is a compressed learned subspace rather "
                "than row-specific readout directions."
            ),
            "minimal_design": (
                "Learn a small shared answer-simplex basis on selection items and test "
                "it on held-out items with orthogonal/random/wrong-channel controls."
            ),
            "promotion_condition": "Shared basis beats per-row controls without losing argmax and leak gates.",
            "claim_if_positive": "learned 7B answer-interface subspace candidate.",
            "claim_if_negative": "geometry is named-row localized rather than shared.",
        },
    ]


def _decide(decisions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    positives_ok = _is_positive(
        decisions["stage23"],
        {
            "stage23_heldout_item_subspace_replicated_all_named_rows",
            "stage23_heldout_item_subspace_replicated_partial",
        },
    ) and _is_positive(
        decisions["stage24"],
        {
            "stage24_answer_simplex_subspace_replicated_all_named_rows",
            "stage24_answer_simplex_subspace_replicated_partial",
        },
    )
    negatives_ok = all(
        [
            _is_negative(decisions["stage22"], "stage22_model_family_subspace_not_replicated"),
            _is_negative(
                decisions["stage25"],
                "stage25_functional_answer_simplex_model_family_not_replicated",
            ),
            _is_negative(
                decisions["stage26"],
                "stage26_eligible_functional_answer_simplex_not_replicated",
            ),
            _is_negative(
                decisions["stage27"],
                "stage27_scale_threshold_answer_simplex_not_replicated",
            ),
            _is_negative(
                decisions["stage28"],
                "stage28_eligible_scale_threshold_not_replicated",
            ),
        ]
    )
    stage29_completed = (
        decisions["stage29"].get("decision")
        == "stage29_scale_conditioned_boundary_completed_intermediate_negative"
    )
    if positives_ok and negatives_ok and stage29_completed:
        decision = "stage30_capacity_threshold_oral_pack_ready"
        readiness = "paper_facing_oral_contribution_not_internal_causal_oral"
        paper_action = "write_capacity_threshold_answer_interface_boundary_as_mechanism_result"
        core_thesis = (
            "The oral-level contribution should be framed as a capacity-threshold "
            "mechanism map: typed answer-interface geometry is robust for named "
            "Qwen2.5-7B rows, but it does not transfer to the tested 1.5B or 3B "
            "scales under fixed, split-half functional, or eligible-only rescue gates."
        )
        promotion_rule = (
            "Promote the mechanism section as a controlled scale-conditioned "
            "answer-interface boundary. Do not promote internal-causal belief control "
            "unless a later learned/causal subspace or intervention changes answer "
            "budgets while passing random, orthogonal, wrong-channel, and scale controls."
        )
    else:
        decision = "stage30_capacity_threshold_oral_pack_incomplete"
        readiness = "missing_completed_scale_boundary_inputs"
        paper_action = "repair_stage23_to_stage29_inputs_before_using_stage30"
        core_thesis = (
            "The capacity-threshold pack is not ready because the required 7B positive, "
            "1.5B/3B negative, or Stage-29 synthesis inputs are incomplete."
        )
        promotion_rule = "Do not use Stage-30 in paper claims until the required inputs are repaired."
    return {
        "decision": decision,
        "readiness": readiness,
        "paper_action": paper_action,
        "mother_object": "capacity_thresholded_answer_interface_geometry",
        "old_failed_object": "broad model-family transfer of a portable hidden belief controller",
        "new_oral_object": "scale x gate x answer-interface boundary map under counterfactual policy pressure",
        "core_thesis": core_thesis,
        "why_this_solves_the_problem": (
            "The completed 3B negative is not treated as failed replication. It becomes "
            "the missing middle point in a pre-registered scale-threshold map, and the "
            "eligible-only rescue closes the strongest easy objection to that negative."
        ),
        "promotion_rule": promotion_rule,
        "forbidden_claims": [
            "broad model-family transfer",
            "broad internal belief control",
            "non-final policy/query mediation",
            "complete writer localization",
            "all smaller or unrelated models lack related answer-interface geometry",
        ],
        "source_decisions": {name: decision.get("decision", "missing") for name, decision in decisions.items()},
    }


def _markdown(
    decision: dict[str, Any],
    scale_rows: list[dict[str, Any]],
    claim_rows: list[dict[str, str]],
    next_rows: list[dict[str, str]],
) -> str:
    lines = [
        "# Stage-30 Capacity-Threshold Oral Pack",
        "",
        "## Direct Verdict",
        "",
        f"- Decision: `{decision['decision']}`",
        f"- Readiness: `{decision['readiness']}`",
        f"- Paper action: `{decision['paper_action']}`",
        "",
        decision["core_thesis"],
        "",
        "## Research Redesign",
        "",
        f"- Old failed object: {decision['old_failed_object']}.",
        f"- New oral object: `{decision['new_oral_object']}`.",
        f"- Mother object: `{decision['mother_object']}`.",
        f"- Why this solves the problem: {decision['why_this_solves_the_problem']}",
        "",
        "## Scale x Gate Boundary Matrix",
        "",
        "| role | scale | model | stage | gate | result | attack closed | paper claim | boundary |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in scale_rows:
        lines.append(
            "| {paper_role} | {scale} | `{model}` | `{stage}` | {gate} | {result} | {reviewer_attack_closed} | {paper_claim} | {boundary} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Claim Ladder",
            "",
            "| slot | allowed claim | evidence | forbidden extension |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in claim_rows:
        lines.append(
            "| {claim_slot} | {allowed_claim} | {evidence} | {forbidden_extension} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Next Experiments",
            "",
            "| priority | experiment | purpose | minimal design | promotion condition | claim if positive | claim if negative |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in next_rows:
        lines.append(
            "| {priority} | {experiment} | {purpose} | {minimal_design} | {promotion_condition} | {claim_if_positive} | {claim_if_negative} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Promotion Rule",
            "",
            decision["promotion_rule"],
            "",
            "## Forbidden Claims",
            "",
        ]
    )
    lines.extend(f"- {claim}" for claim in decision["forbidden_claims"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    decisions = {name: _read_json(PROTO_DIR / path) for name, path in DECISION_FILES.items()}
    decision = _decide(decisions)
    scale_rows = _scale_rows(decisions)
    claim_rows = _claim_rows(decision)
    next_rows = _next_experiment_rows()
    _write_json(PROTO_DIR / "stage30_capacity_threshold_oral_pack_decision.json", decision)
    _write_csv(PROTO_DIR / "stage30_capacity_threshold_oral_pack_matrix.csv", scale_rows)
    _write_csv(PROTO_DIR / "stage30_capacity_threshold_oral_pack_claim_ladder.csv", claim_rows)
    _write_csv(PROTO_DIR / "stage30_capacity_threshold_oral_next_experiments.csv", next_rows)
    _write_text(
        PROTO_DIR / "stage30_capacity_threshold_oral_pack_audit.md",
        _markdown(decision, scale_rows, claim_rows, next_rows),
    )
    print(f"wrote Stage-30 capacity-threshold oral pack to {PROTO_DIR}")


if __name__ == "__main__":
    main()
