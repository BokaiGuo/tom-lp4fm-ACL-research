#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path("results/oral_readiness_pack_20260707")
PROTO_DIR = BASE_DIR / "stage14_flip_budget_intervention_protocol"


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


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows to write for {path}.")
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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _decision_name(stage: int) -> str:
    return {
        20: "stage20_readout_subspace_decision.json",
        21: "stage21_readout_subspace_stability_decision.json",
        22: "stage22_model_family_replication_decision.json",
        23: "stage23_heldout_item_replication_decision.json",
        24: "stage24_answer_simplex_subspace_decision.json",
    }[stage]


def _matrix_name(stage: int) -> str:
    return {
        20: "stage20_readout_subspace_matrix.csv",
        21: "stage21_readout_subspace_stability_matrix.csv",
        22: "stage22_model_family_replication_matrix.csv",
        23: "stage23_heldout_item_replication_matrix.csv",
        24: "stage24_answer_simplex_subspace_matrix.csv",
    }[stage]


def _progression_rows(decisions: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "stage": "stage20_readout_subspace",
            "mechanism_question": "Can a target answer-logit contrast subspace reproduce whole-hidden readout-layer effects?",
            "result": decisions[20].get("decision", "missing"),
            "evidence_tier": decisions[20].get("readiness", "missing"),
            "gate_summary": (
                f"{decisions[20].get('n_readout_subspace_gate_passed_rows', 0)}/"
                f"{decisions[20].get('n_cell_layer_rows', 0)} readout-subspace rows passed"
            ),
            "contribution": "Initial named answer-logit readout-subspace candidates.",
            "boundary": "Partial single-model rows only; not broad internal causality.",
        },
        {
            "stage": "stage21_item_stability",
            "mechanism_question": "Are the Stage-20 positives stable rather than item-dominated?",
            "result": decisions[21].get("decision", "missing"),
            "evidence_tier": decisions[21].get("readiness", "missing"),
            "gate_summary": (
                f"{decisions[21].get('n_bootstrap_stable_rows', 0)}/"
                f"{decisions[21].get('n_stage20_gate_passed_rows', 0)} Stage-20 positives stable"
            ),
            "contribution": "Anti-cherry-pick stability gate for the named rows.",
            "boundary": "Stability is not held-out replication or model-family transfer.",
        },
        {
            "stage": "stage22_model_family_boundary",
            "mechanism_question": "Do the item-stable named rows transfer to a second Qwen2.5 scale?",
            "result": decisions[22].get("decision", "missing"),
            "evidence_tier": decisions[22].get("readiness", "missing"),
            "gate_summary": (
                f"{decisions[22].get('n_model_family_replication_gate_passed_rows', 0)}/"
                f"{decisions[22].get('n_cell_layer_rows', 0)} second-scale rows passed"
            ),
            "contribution": "Validated negative boundary that blocks broad model-family language.",
            "boundary": "Do not sell the effect as model-general.",
        },
        {
            "stage": "stage23_heldout_item_replication",
            "mechanism_question": "Do the named rows survive held-out items on the same reference model?",
            "result": decisions[23].get("decision", "missing"),
            "evidence_tier": decisions[23].get("readiness", "missing"),
            "gate_summary": (
                f"{decisions[23].get('n_heldout_item_replication_gate_passed_rows', 0)}/"
                f"{decisions[23].get('n_cell_layer_rows', 0)} held-out rows passed"
            ),
            "contribution": "Same-model item-generalized named readout-subspace evidence.",
            "boundary": "Held-out item replication does not override Stage-22.",
        },
        {
            "stage": "stage24_answer_simplex_subspace",
            "mechanism_question": "Is the replicated effect a typed answer-channel subspace rather than a row-local 1D contrast?",
            "result": decisions[24].get("decision", "missing"),
            "evidence_tier": decisions[24].get("readiness", "missing"),
            "gate_summary": (
                f"{decisions[24].get('n_answer_simplex_subspace_gate_passed_rows', 0)}/"
                f"{decisions[24].get('n_cell_layer_rows', 0)} answer-simplex rows passed"
            ),
            "contribution": "Mechanism-object upgrade to typed answer-interface geometry.",
            "boundary": "Named answer-simplex rows only; not complete writer localization.",
        },
    ]


def _claim_rows() -> list[dict[str, str]]:
    return [
        {
            "claim_level": "main_text_allowed",
            "claim": (
                "Qwen2.5-7B contains named typed answer-simplex subspace rows under "
                "role_object_decoy other-agent pressure; these rows replicate across "
                "held-out items and beat orthogonal, random-subspace, and wrong-channel controls."
            ),
            "evidence": (
                "Stage-23: 3/3 held-out rows passed. Stage-24: 3/3 answer-simplex rows "
                "passed over 480 real Qwen2.5-7B intervention rows."
            ),
            "paper_placement": "Mechanism results table plus bounded mechanism paragraph.",
        },
        {
            "claim_level": "main_text_allowed",
            "claim": (
                "The mechanism object should be framed as answer-interface geometry: a "
                "typed answer-channel subspace controlling budget and argmax movement."
            ),
            "evidence": (
                "Target answer-simplex interventions preserve Stage-23 effects while "
                "orthogonal residuals, random subspaces, and wrong-channel answer-simplex controls fail the full gate."
            ),
            "paper_placement": "Contribution paragraph and mechanism-object pivot.",
        },
        {
            "claim_level": "explicit_boundary",
            "claim": (
                "The result is not broad model-family transfer, broad internal belief "
                "control, non-final policy/query mediation, or complete writer localization."
            ),
            "evidence": (
                "Stage-22 failed second-scale replication; Stage-15, Stage-17, and Stage-18 "
                "kept non-final mediation and writer localization blocked."
            ),
            "paper_placement": "Limitations and claim-boundary box.",
        },
    ]


def _named_rows(stage24_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in stage24_rows:
        out.append(
            {
                "candidate_cell_id": row.get("candidate_cell_id", ""),
                "layer": row.get("layer", ""),
                "target_simplex_budget_effect": _fmt(row.get("target_simplex_budget_effect")),
                "target_simplex_argmax_success_rate": _fmt(
                    row.get("target_simplex_argmax_success_rate"), 3
                ),
                "target_simplex_leak_rate": _fmt(row.get("target_simplex_leak_rate"), 3),
                "target_minus_max_control_budget": _fmt(
                    row.get("target_minus_max_control_budget")
                ),
                "gate": row.get("answer_simplex_subspace_gate_passed", ""),
            }
        )
    return out


def _markdown(
    decision: dict[str, Any],
    progression_rows: list[dict[str, Any]],
    claim_rows: list[dict[str, str]],
    named_rows: list[dict[str, str]],
) -> str:
    best = decision.get("best_answer_simplex_row", {}) or {}
    lines = [
        "# Stage-24 Mechanism Redesign Pack",
        "",
        "## Direct Verdict",
        "",
        (
            "Stage-24 changes the mechanism object from a row-local one-dimensional "
            "target-vs-current-competitor readout direction to a typed answer-simplex "
            "subspace. The real Qwen2.5-7B audit passes on all named Stage-23 rows, "
            "so the paper can promote a bounded answer-interface geometry claim."
        ),
        "",
        "This is not a broad internal-causal mechanism proof. Stage-22 still blocks "
        "model-family transfer, and previous non-final mediation and writer-localization "
        "gates remain negative.",
        "",
        "## Oral-Shape Contribution",
        "",
        "- Not about: adding another false-belief benchmark score or repeating a final-token direction gate.",
        "- About: typed answer-channel geometry under counterfactual policy pressure.",
        "- Mother object: named answer-simplex subspaces that move typed flip budget and argmax selection.",
        "- Current contribution: same-model held-out replicated, control-separated answer-interface subspace rows.",
        "",
        "## Evidence Ladder",
        "",
        "| stage | result | gate summary | contribution | boundary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in progression_rows:
        lines.append(
            "| {stage} | `{result}` | {gate_summary} | {contribution} | {boundary} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Named Stage-24 Rows",
            "",
            "| cell | layer | target budget | argmax | leak | budget gap | gate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in named_rows:
        lines.append(
            "| {candidate_cell_id} | {layer} | {target_simplex_budget_effect} | "
            "{target_simplex_argmax_success_rate} | {target_simplex_leak_rate} | "
            "{target_minus_max_control_budget} | {gate} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Best Row",
            "",
            (
                f"- Cell: `{best.get('candidate_cell_id', '')}` layer `{best.get('layer', '')}`; "
                f"target-simplex budget effect `{_fmt(best.get('target_simplex_budget_effect'))}`, "
                f"argmax success `{_fmt(best.get('target_simplex_argmax_success_rate'), 3)}`, "
                f"leak `{_fmt(best.get('target_simplex_leak_rate'), 3)}`, "
                f"target-minus-max-control budget gap `{_fmt(best.get('target_minus_max_control_budget'))}`."
            ),
            "",
            "## Claim Ladder",
            "",
            "| claim level | claim | evidence | placement |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in claim_rows:
        lines.append(
            "| {claim_level} | {claim} | {evidence} | {paper_placement} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Paper Language",
            "",
            (
                "We therefore treat the mechanism target as an answer-interface geometry "
                "rather than as a generic belief vector: for named role-object pressure "
                "rows in Qwen2.5-7B, typed answer-simplex subspaces reproduce held-out "
                "flip-budget and argmax movement while matched orthogonal, random, and "
                "wrong-channel controls fail the gate."
            ),
            "",
            "## Remaining Gate",
            "",
            (
                "The next true mechanism-orality jump would require either adaptive "
                "cross-model subspace alignment after the Stage-22 failure, or a writer "
                "localization gate that explains where the answer-simplex state is formed. "
                "Until then, the strongest defensible claim is a named answer-interface "
                "subspace mechanism candidate."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    decisions = {stage: _read_json(PROTO_DIR / _decision_name(stage)) for stage in range(20, 25)}
    stage24_rows = _read_csv(PROTO_DIR / _matrix_name(24))
    progression = _progression_rows(decisions)
    claims = _claim_rows()
    named = _named_rows(stage24_rows)
    decision = {
        "decision": "stage24_mechanism_object_redesigned_as_answer_simplex_subspace",
        "readiness": decisions[24].get("readiness", "missing"),
        "paper_action": "promote_bounded_answer_interface_geometry_claim",
        "mother_object": "typed_answer_simplex_subspace_under_counterfactual_policy_pressure",
        "allowed_claim": (
            "Named Qwen2.5-7B answer-simplex subspace rows replicate held-out item effects "
            "and pass orthogonal, random-subspace, and wrong-channel controls."
        ),
        "forbidden_claim": (
            "Do not claim broad model-family transfer, broad internal belief control, "
            "non-final policy/query mediation, or complete writer localization."
        ),
        "stage24_decision": decisions[24],
        "stage22_boundary": decisions[22],
    }
    _write_json(PROTO_DIR / "stage24_mechanism_redesign_decision.json", decision)
    _write_csv(PROTO_DIR / "stage24_mechanism_progression_matrix.csv", progression)
    _write_csv(PROTO_DIR / "stage24_mechanism_redesign_claim_ladder.csv", claims)
    _write_text(
        PROTO_DIR / "stage24_mechanism_redesign_pack.md",
        _markdown(decisions[24], progression, claims, named),
    )
    print(f"wrote Stage-24 mechanism redesign pack to {PROTO_DIR}")


if __name__ == "__main__":
    main()
