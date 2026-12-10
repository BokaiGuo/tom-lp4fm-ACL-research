#!/usr/bin/env python3
"""Build a deterministic research-only COLING rewrite specification."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "results/coling2027/numeric_trace_registry_20261001/numeric_trace_registry.csv"
CLAIMS = ROOT / "results/coling2027/claim_evidence_matrix_20260930/claim_evidence_decision.json"
OUT = ROOT / "results/coling2027/internal_rewrite_spec_20261001"
DOC = ROOT / "docs/research/coling2027_internal_rewrite_spec_20261001.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("internal rewrite specification must not write into paper directories")
    traces = {row["trace_id"]: row for row in read_csv(TRACE)}
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    if not claims.get("complete") or set(traces) != {f"T{i:02d}" for i in range(1, 27)}:
        raise SystemExit("claim matrix or numeric trace registry is incomplete")

    section_rows: list[dict[str, Any]] = [
        {
            "order": 1,
            "section": "Abstract",
            "working_pages": 0.35,
            "proof_duty": "Problem -> metric blind spot -> typed-source audit -> strongest bounded result -> consequence.",
            "evidence_trace_ids": "T04;T05;T06;T07;T08;T09;T14;T19;T21;T23;T25;T26",
            "planned_reader_takeaway": "Binary correctness can coexist with preference for the wrong typed source, and this gap survives the strongest controlled checks.",
            "exact_nonclaim": "No prevalence, independent-family universality, or internal mechanism claim.",
            "recommended_sentence": "Binary belief-versus-reality evaluation can mark an answer correct even when a competing epistemic source receives higher probability.",
        },
        {
            "order": 2,
            "section": "Introduction",
            "working_pages": 1.25,
            "proof_duty": "Establish the field tension, define the missing typed-source object, state the contribution and reviewer payoff.",
            "evidence_trace_ids": "T04;T05;T06;T07;T21",
            "planned_reader_takeaway": "The missing evaluation object is source identifiability, not another aggregate accuracy score.",
            "exact_nonclaim": "Do not sell synthetic linguistic effects as human psycholinguistic laws.",
            "recommended_sentence": "The central evaluation question is not only whether a model separates belief from reality, but whether it assigns the answer to the epistemic source requested by the query.",
        },
        {
            "order": 3,
            "section": "Method",
            "working_pages": 1.50,
            "proof_duty": "Define four typed sources, binary versus typed decisions, hidden wrong-source capture, controlled constructions, and world-level inference.",
            "evidence_trace_ids": "T12",
            "planned_reader_takeaway": "The metric exposes which source wins under fixed task semantics.",
            "exact_nonclaim": "Construction invariance is not lexical isolation or naturalistic representativeness.",
            "recommended_sentence": "We compare the queried belief against reality, another agent, and an object distractor, revealing failures that a belief-versus-reality score cannot distinguish.",
        },
        {
            "order": 4,
            "section": "Results",
            "working_pages": 3.00,
            "proof_duty": "Validate the measurement contribution first; then show label, query, and interface robustness; finally delimit topology transport.",
            "evidence_trace_ids": "T01;T02;T03;T04;T05;T06;T07;T08;T09;T10;T11;T13;T14;T15;T16;T17;T18;T19;T20;T21;T22;T23;T24;T25;T26",
            "planned_reader_takeaway": "The measurement gap is robust, while linguistic topology is checkpoint- and axis-sensitive.",
            "exact_nonclaim": "Measurement robustness does not imply topology invariance or causal source selection.",
            "recommended_sentence": "Across balanced labels, query-aligned instructions, and complete sequence scoring, binary evaluation continues to conceal typed wrong-source winners, whereas linguistic interaction geometry does not transport uniformly.",
        },
        {
            "order": 5,
            "section": "Related Work",
            "working_pages": 0.75,
            "proof_duty": "Differentiate typed source identifiability from generic belief accuracy, source preference, calibration, and hidden-state mechanism work.",
            "evidence_trace_ids": "",
            "planned_reader_takeaway": "The paper contributes an evaluation object and controlled evidence, not a new claim of human-like theory of mind.",
            "exact_nonclaim": "No novelty claim broader than typed epistemic-role identifiability.",
            "recommended_sentence": "Our contribution is a typed answer-interface audit that distinguishes epistemic sources hidden inside otherwise correct belief judgments.",
        },
        {
            "order": 6,
            "section": "Discussion and Conclusion",
            "working_pages": 1.15,
            "proof_duty": "State the bounded consequence, strongest rival explanation, checkpoint boundary, limitations, and reusable evaluation recommendation.",
            "evidence_trace_ids": "T10;T11;T12;T13;T15;T20;T21;T22;T23;T24;T25;T26",
            "planned_reader_takeaway": "Source-aware evaluation is necessary even when topology mechanisms remain unresolved.",
            "exact_nonclaim": "No arbitrary-vocabulary, natural-language prevalence, causal training, or internal circuit conclusion.",
            "recommended_sentence": "The evidence supports source-aware behavioral evaluation, while leaving open how models implement source selection internally and how often the phenomenon appears in natural interaction.",
        },
    ]

    display_rows: list[dict[str, Any]] = [
        {
            "display_id": "D1",
            "status": "rendered_validated",
            "artifact_path": "results/coling2027/internal_source_identifiability_schematic_20261001/binary_correct_typed_wrong_schematic.pdf",
            "placement": "main",
            "format": "concept-and-metric schematic",
            "argumentative_job": "Show one binary-correct case in which another typed source outranks queried belief.",
            "trace_ids": "T23",
            "reader_question": "What does ordinary binary accuracy miss?",
            "exclude": "Experiment chronology, checkpoint names, and internal IDs.",
        },
        {
            "display_id": "D2",
            "status": "rendered_validated",
            "artifact_path": "results/coling2027/internal_main_displays_20261001/measurement_gap_robustness.pdf",
            "placement": "main",
            "format": "source-gap forest plot",
            "argumentative_job": "Establish that hidden wrong-source capture stays positive under exact label balance, query alignment, and complete-sequence scoring.",
            "trace_ids": "T04;T05;T06;T07;T08;T09;T14;T19;T21;T23;T25",
            "reader_question": "Does the measurement gap survive the strongest interface controls?",
            "exclude": "Unbalanced lexical diagnostic as the headline result.",
        },
        {
            "display_id": "D3",
            "status": "rendered_validated",
            "artifact_path": "results/coling2027/internal_main_displays_20261001/complete_sequence_topology_boundary.pdf",
            "placement": "main",
            "format": "topology boundary matrix",
            "argumentative_job": "Contrast stable measurement failure with axis- and checkpoint-sensitive linguistic geometry.",
            "trace_ids": "T11;T15;T18;T20;T22;T24",
            "reader_question": "Which linguistic interactions transport, reverse, or remain unresolved?",
            "exclude": "A universal psycholinguistic-law framing.",
        },
        {
            "display_id": "D4",
            "status": "rendered_validated",
            "artifact_path": "results/coling2027/internal_audit_tables_20261001/matched_checkpoint_comparison_table.pdf",
            "placement": "main_or_compact_appendix",
            "format": "matched checkpoint comparison table",
            "argumentative_job": "Show the behavioral Instruct/Base separation while blocking causal instruction-tuning language.",
            "trace_ids": "T16;T17",
            "reader_question": "Is the geometry identical in matched model lineages?",
            "exclude": "Causal attribution to instruction tuning.",
        },
        {
            "display_id": "D5",
            "status": "rendered_validated",
            "artifact_path": "results/coling2027/internal_audit_tables_20261001/construction_sensitivity_audit_table.pdf",
            "placement": "appendix",
            "format": "construction and sensitivity audit table",
            "argumentative_job": "Document invariant task semantics, lack of exact description-length matches, and leave-one-world-out stability.",
            "trace_ids": "T12;T13",
            "reader_question": "Are the effects artifacts of one world or changed task semantics?",
            "exclude": "A claim of complete lexical deconfounding.",
        },
    ]

    placement_rows: list[dict[str, str]] = [
        {"source_block": "independent typed-topology replication", "internal_source": "Stage 58", "destination": "main_secondary", "reason": "supports bounded language-form sensitivity", "trace_ids": "T01;T02;T03"},
        {"source_block": "matched Instruct/Base comparisons", "internal_source": "Stages 60-61", "destination": "main_compact_or_appendix", "reason": "important checkpoint boundary but not the lead contribution", "trace_ids": "T16;T17"},
        {"source_block": "small-scale checkpoint sweeps", "internal_source": "Stages 62-63 and 73", "destination": "appendix", "reason": "bounds transport without carrying the main claim", "trace_ids": "T19;T20"},
        {"source_block": "Llama topology replication", "internal_source": "Stage 65", "destination": "main_boundary", "reason": "directly prevents cross-family topology overclaim", "trace_ids": "T11"},
        {"source_block": "exact cyclic label balance", "internal_source": "Stages 66-68", "destination": "main_primary", "reason": "strongest prospective answer-label control", "trace_ids": "T04;T05"},
        {"source_block": "query-aligned control", "internal_source": "Stage 69", "destination": "main_primary", "reason": "rules out dependence on explicit instruction/query conflict", "trace_ids": "T06;T07"},
        {"source_block": "Llama complete-sequence scoring", "internal_source": "Stage 70", "destination": "main_primary", "reason": "independent-architecture fixed-interface replication", "trace_ids": "T09;T10;T11"},
        {"source_block": "DeepSeek complete-sequence scoring", "internal_source": "Stage 71", "destination": "main_boundary", "reason": "additional checkpoint replication plus negation-direction reversal", "trace_ids": "T14;T15"},
        {"source_block": "Mistral complete-sequence scoring", "internal_source": "Stage 72", "destination": "main_primary_and_boundary", "reason": "independent-architecture measurement replication with topology reversal boundary", "trace_ids": "T21;T22"},
        {"source_block": "Mistral second lexical profile", "internal_source": "Stage 74", "destination": "main_primary_and_boundary", "reason": "wordpiece-disjoint vocabulary replication with magnitude and topology sensitivity", "trace_ids": "T23;T24;T25"},
        {"source_block": "wrong-source positive-margin audit", "internal_source": "Stage 75", "destination": "appendix_or_main_secondary", "reason": "rules out exact or near ties as a complete explanation of the measurement gap", "trace_ids": "T26"},
        {"source_block": "activation intervention line", "internal_source": "earlier mechanism stages", "destination": "demote_or_delete", "reason": "does not identify an internal causal mechanism", "trace_ids": ""},
        {"source_block": "run chronology and governance language", "internal_source": "internal ledgers", "destination": "delete", "reason": "not reader-facing scientific argument", "trace_ids": ""},
    ]

    used_trace_ids = {
        value
        for row in (*section_rows, *display_rows, *placement_rows)
        for value in str(row.get("evidence_trace_ids", row.get("trace_ids", ""))).split(";")
        if value
    }
    missing = sorted(used_trace_ids - set(traces))
    if missing:
        raise ValueError(f"unresolved numeric trace IDs: {missing}")
    display_artifacts: dict[str, Path] = {}
    for row in display_rows:
        if row["status"] != "rendered_validated":
            continue
        artifact = ROOT / str(row["artifact_path"])
        if not artifact.is_file() or artifact.suffix.lower() != ".pdf":
            raise ValueError(f"missing or non-PDF validated display artifact: {artifact}")
        display_artifacts[str(row["display_id"])] = artifact
    if set(display_artifacts) != {f"D{i}" for i in range(1, 6)}:
        raise ValueError("all five internal displays must resolve before validation")
    if abs(sum(float(row["working_pages"]) for row in section_rows) - 8.0) > 1e-9:
        raise ValueError("working body budget must sum to 8.0 pages")
    forbidden_reader_pattern = re.compile(r"\b(?:Stage\s*\d+|[CT]\d{2}|causal mechanism)\b", re.I)
    bad_sentences = [
        row["section"]
        for row in section_rows
        if forbidden_reader_pattern.search(str(row["recommended_sentence"]))
    ]
    if bad_sentences:
        raise ValueError(f"reader-facing sentences contain internal IDs or overclaim: {bad_sentences}")

    OUT.mkdir(parents=True, exist_ok=True)
    section_path = OUT / "section_blueprint.csv"
    display_path = OUT / "display_plan.csv"
    placement_path = OUT / "evidence_placement.csv"
    write_csv(section_path, section_rows)
    write_csv(display_path, display_rows)
    write_csv(placement_path, placement_rows)

    publishable_advantage = (
        "A typed source-identifiability audit reveals systematic wrong-source capture that "
        "binary belief-versus-reality accuracy labels as correct, with robustness separated "
        "cleanly from checkpoint-sensitive linguistic topology."
    )
    strongest_rival = (
        "The apparent gap is only an answer-token or explicit instruction/query conflict artifact. "
        "Exact cyclic label balance and the query-aligned control directly weaken this rival, "
        "while fixed two-token scoring and two wordpiece-disjoint Mistral vocabularies show that "
        "the gap survives interface changes even though its magnitude remains vocabulary-sensitive. "
        "A frozen 1.5x odds-margin audit further shows that exact or near ties cannot fully "
        "explain the wrong-source winners."
    )
    exact_nonclaims = [
        "No universal model-family or human psycholinguistic law.",
        "No natural-language prevalence estimate.",
        "No arbitrary-vocabulary invariance claim.",
        "No causal instruction-tuning or distillation effect.",
        "No internal causal source-selection mechanism or circuit.",
        "No complete lexical isolation; task semantics are invariant but description length is not exactly matched.",
    ]
    spec = {
        "decision": "coling_internal_rewrite_spec_validated",
        "complete": True,
        "research_only": True,
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "publishable_advantage": publishable_advantage,
        "mother_object": "typed epistemic-source identifiability at the answer interface",
        "field_tension": "binary correctness can hide which epistemic source actually wins",
        "strongest_surviving_rival": strongest_rival,
        "exact_nonclaims": exact_nonclaims,
        "working_body_page_budget": 8.0,
        "page_budget_is_administratively_verified": False,
        "n_sections": len(section_rows),
        "n_displays": len(display_rows),
        "n_rendered_validated_displays": len(display_artifacts),
        "n_placement_decisions": len(placement_rows),
        "used_trace_ids": sorted(used_trace_ids),
        "display_artifact_sha256": {
            display_id: sha256(path) for display_id, path in sorted(display_artifacts.items())
        },
        "supplementary_display_artifact_sha256": {
            "wrong_source_margin_curve": sha256(
                ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/"
                "wrong_source_margin_curve.pdf"
            )
        },
        "input_sha256": {str(TRACE.relative_to(ROOT)): sha256(TRACE), str(CLAIMS.relative_to(ROOT)): sha256(CLAIMS)},
    }
    json_path = OUT / "rewrite_spec.json"
    json_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    spec["output_sha256"] = {
        section_path.name: sha256(section_path),
        display_path.name: sha256(display_path),
        placement_path.name: sha256(placement_path),
    }
    json_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# COLING internal rewrite specification",
        "",
        "This is a research-only blueprint. It does not edit, compile, or inspect the paper or a submission package.",
        "",
        "## Publication spine",
        "",
        f"- Publishable advantage: {publishable_advantage}",
        "- Mother object: typed epistemic-source identifiability at the answer interface.",
        "- Field tension: binary correctness can hide which epistemic source actually wins.",
        f"- Strongest surviving rival: {strongest_rival}",
        "- Working body budget: 8.0 pages; this is an internal planning budget, not a verified venue rule.",
        "",
        "## Section blueprint",
        "",
        "| Section | Pages | Proof duty | Evidence traces | Exact non-claim |",
        "|---|---:|---|---|---|",
    ]
    for row in section_rows:
        lines.append(f"| {row['section']} | {row['working_pages']:.2f} | {row['proof_duty']} | {row['evidence_trace_ids'] or 'none'} | {row['exact_nonclaim']} |")
    lines.extend(["", "## Display plan", "", "| Display | Status | Placement | Argumentative job | Traces |", "|---|---|---|---|---|"])
    for row in display_rows:
        lines.append(f"| {row['display_id']} | {row['status']} | {row['placement']} | {row['argumentative_job']} | {row['trace_ids'] or 'none'} |")
    lines.extend(["", "## Evidence placement", "", "| Evidence block | Destination | Reason | Traces |", "|---|---|---|---|"])
    for row in placement_rows:
        lines.append(f"| {row['source_block']} | {row['destination']} | {row['reason']} | {row['trace_ids'] or 'none'} |")
    lines.extend(["", "## Exact non-claims", ""] + [f"- {item}" for item in exact_nonclaims])
    lines.extend(["", "## Recommended reader-facing sentences", ""] + [f"- **{row['section']}:** {row['recommended_sentence']}" for row in section_rows])
    lines.extend(["", "## Trace resolution", "", f"All {len(used_trace_ids)} referenced trace IDs resolve in `{TRACE.relative_to(ROOT)}`."])
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(spec, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
