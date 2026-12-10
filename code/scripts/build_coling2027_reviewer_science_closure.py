#!/usr/bin/env python3
"""Build a reviewer-by-reviewer research closure audit without touching the paper."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/coling2027/reviewer_science_closure_20261001"
DOC = ROOT / "docs/research/coling2027_reviewer_science_closure_20261001.md"

CLAIMS = ROOT / "results/coling2027/claim_evidence_matrix_20260930/claim_evidence_decision.json"
STRICT_STIMULI = ROOT / "results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json"
AGENT_LVA = ROOT / (
    "results/oral_readiness_pack_20260707/linguistic_validity_annotation_20260804/"
    "independent_agent_review_20260820/independent_lva_audit.json"
)
HUMAN_LVA = ROOT / (
    "results/oral_readiness_pack_20260707/linguistic_validity_annotation_20260804/"
    "audit/linguistic_validity_decision.json"
)
STAGE75 = ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json"
STAGE76 = ROOT / "results/coling2027/stage76_world_concentration_20261001/stage76_decision.json"
STAGE77 = ROOT / "results/coling2027/stage77_greedy_generation_20261001/stage77_decision.json"
FIGURE = ROOT / "results/coling2027/source_identifiability_figure_20260930/figure_decision.json"
SCHEMATIC = ROOT / (
    "results/coling2027/internal_source_identifiability_schematic_20261001/"
    "schematic_decision.json"
)
EXAMPLES = ROOT / "results/coling2027/source_identifiability_figure_20260930/matched_examples.md"
STOP = ROOT / "results/coling2027/research_stop_audit_20261001/research_stop_decision.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if "paper" in OUT.parts or "paper" in DOC.parts:
        raise ValueError("reviewer science closure must remain outside manuscript directories")

    claims = load(CLAIMS)
    strict = load(STRICT_STIMULI)
    agent_lva = load(AGENT_LVA)
    human_lva = load(HUMAN_LVA)
    stage75 = load(STAGE75)
    stage76 = load(STAGE76)
    stage77 = load(STAGE77)
    figure = load(FIGURE)
    schematic = load(SCHEMATIC)
    stop = load(STOP)

    required = {
        "claim_spine": claims.get("decision") == "coling_bounded_claim_spine_validated",
        "task_invariance": strict.get("decision") == "strict_task_invariance_pass",
        "agent_lva_boundary": agent_lva.get("invariance_gate")
        and not agent_lva.get("dimension_purity_gate"),
        "human_annotation_not_started": human_lva.get("n_complete_annotators") == 0,
        "wrong_source_margin": stage75.get("complete")
        and len(stage75.get("positive_margin_replication_profiles", [])) == 7,
        "world_robustness": stage76.get("complete")
        and len(stage76.get("profiles_passing_all_loo_positive", [])) == 7,
        "generation_boundary": stage77.get("decision")
        == "stage77_greedy_generation_interface_agreement_only_validated",
        "reader_assets": figure.get("complete") and schematic.get("complete") and EXAMPLES.is_file(),
        "research_stop": stop.get("decision")
        == "bounded_coling_research_program_complete_stop_new_experiments",
    }
    if not all(required.values()):
        raise SystemExit(f"reviewer closure prerequisites failed: {required}")

    rows = [
        {
            "concern_id": "C1",
            "reviewers": "nrQt;Lic7;dMgQ",
            "concern": "Claims are broader than the named checkpoint and interface evidence.",
            "evidence_class": "final_plus_negative_boundary",
            "research_status": "closed_for_bounded_claim_tier",
            "direct_evidence": "Nine named original settings plus complete-sequence Qwen, Llama, DeepSeek, and two-vocabulary Mistral controls; transport failures retained.",
            "artifact": str(CLAIMS.relative_to(ROOT)),
            "allowed_conclusion": "Named-checkpoint behavioral measurement gap with axis-, family-, and vocabulary-sensitive topology.",
            "blocked_conclusion": "Foundation-model-wide or model-family-wide law.",
        },
        {
            "concern_id": "C2",
            "reviewers": "nrQt;Lic7;dMgQ",
            "concern": "Source arbitration may be mistaken for an internal routing mechanism.",
            "evidence_class": "negative_mechanism_gate",
            "research_status": "closed_by_claim_downgrade",
            "direct_evidence": "The internal-causal-mechanism gate is false; Stage 77 adds behavioral interface agreement without identifying a latent source representation.",
            "artifact": f"{CLAIMS.relative_to(ROOT)};{STAGE77.relative_to(ROOT)}",
            "allowed_conclusion": "Behavioral preference among source-consistent candidates at the answer interface.",
            "blocked_conclusion": "Discrete internal source routing, causal source selection, or hidden-state mechanism.",
        },
        {
            "concern_id": "C3",
            "reviewers": "nrQt;Lic7",
            "concern": "The linguistic contrasts may not isolate clean primitives.",
            "evidence_class": "final_invariance_plus_unresolved_purity",
            "research_status": "closed_for_construction_package_claim_only",
            "direct_evidence": "All 720 prespecified pairs pass exact task invariance; two blinded reviewer agents agree on invariance but only 20/120 on a unique changed dimension; no human annotations are complete.",
            "artifact": f"{STRICT_STIMULI.relative_to(ROOT)};{AGENT_LVA.relative_to(ROOT)};{HUMAN_LVA.relative_to(ROOT)}",
            "allowed_conclusion": "Controlled multifactor construction packages with fixed task semantics.",
            "blocked_conclusion": "Human-validated manipulation purity, isolated psycholinguistic primitive, or linguistic universality.",
        },
        {
            "concern_id": "C4",
            "reviewers": "nrQt;Lic7",
            "concern": "Single-token next-token scoring may be an interface artifact.",
            "evidence_class": "final_sequence_plus_generation_control",
            "research_status": "closed_with_split_generation_boundary",
            "direct_evidence": "The measurement gap survives complete two-token sequence scoring across named checkpoints and Mistral vocabularies; greedy mapping is 100% and sequence agreement is 72.22%, while topology transport is split.",
            "artifact": f"{CLAIMS.relative_to(ROOT)};{STAGE77.relative_to(ROOT)}",
            "allowed_conclusion": "The measurement gap is not restricted to single-token scoring; short greedy generation agrees above chance and preserves description-order topology.",
            "blocked_conclusion": "All topology axes survive ordinary generation or naturalistic free-form transfer.",
        },
        {
            "concern_id": "C5",
            "reviewers": "nrQt;Lic7;dMgQ",
            "concern": "A small number of worlds or near ties may drive the result.",
            "evidence_class": "final_robustness_controls",
            "research_status": "closed_for_named_profiles",
            "direct_evidence": "All seven profiles retain positive world-bootstrap lower bounds at a frozen 1.5x odds margin and after every single-world omission.",
            "artifact": f"{STAGE75.relative_to(ROOT)};{STAGE76.relative_to(ROOT)}",
            "allowed_conclusion": "Near ties and any one crossed world do not fully explain the named-profile measurement gap.",
            "blocked_conclusion": "Population prevalence or arbitrary-world robustness.",
        },
        {
            "concern_id": "C6",
            "reviewers": "Lic7;dMgQ",
            "concern": "The diagnostic and typed candidates are difficult to understand without a worked example.",
            "evidence_class": "validated_internal_reader_assets",
            "research_status": "research_assets_ready_manuscript_deferred",
            "direct_evidence": "A validated semantic schematic, cross-family figure, and deterministic full target-block examples exist outside the manuscript.",
            "artifact": f"{SCHEMATIC.relative_to(ROOT)};{FIGURE.relative_to(ROOT)};{EXAMPLES.relative_to(ROOT)}",
            "allowed_conclusion": "The research-side explanatory assets are available and source-linked.",
            "blocked_conclusion": "The manuscript itself is clear or has incorporated the assets.",
        },
        {
            "concern_id": "C7",
            "reviewers": "nrQt;Lic7;dMgQ",
            "concern": "More checkpoints or activation interventions may be needed.",
            "evidence_class": "stopping_rule",
            "research_status": "no_further_opportunistic_experiment_authorized",
            "direct_evidence": "Independent-architecture measurement replication, explicit topology non-transport, and the Stage 77 discriminator already determine the bounded claim tier.",
            "artifact": str(STOP.relative_to(ROOT)),
            "allowed_conclusion": "Stop expanding models and interventions unless a new experiment removes a named surviving rival.",
            "blocked_conclusion": "Checkpoint accumulation can establish population generality or rescue an internal mechanism claim.",
        },
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    matrix_path = OUT / "reviewer_concern_matrix.csv"
    write_csv(matrix_path, rows)

    decision = {
        "decision": "coling_reviewer_science_closed_for_bounded_claim_tier",
        "complete": True,
        "n_concerns": len(rows),
        "reviewers": ["nrQt", "Lic7", "dMgQ"],
        "remaining_scientific_blocker": None,
        "human_linguistic_annotation_complete": False,
        "human_annotation_consequence": (
            "The claim remains at controlled construction-package level; manipulation-purity "
            "and primitive-level psycholinguistic claims remain blocked."
        ),
        "remaining_nonresearch_work": [
            "manuscript framing and terminology",
            "worked-example and figure integration",
            "reader-facing compression",
            "submission and reproducibility packaging",
        ],
        "new_gpu_inference_authorized": False,
        "paper_modified_or_inspected": False,
        "submission_package_created_inspected_or_modified": False,
        "prerequisite_checks": required,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                CLAIMS,
                STRICT_STIMULI,
                AGENT_LVA,
                HUMAN_LVA,
                STAGE75,
                STAGE76,
                STAGE77,
                FIGURE,
                SCHEMATIC,
                EXAMPLES,
                STOP,
            )
        },
        "output_sha256": {matrix_path.name: sha256(matrix_path)},
    }

    lines = [
        "# COLING reviewer-science closure audit",
        "",
        "This audit maps the three named reviews to current research evidence. It does not open, inspect, compile, or modify the manuscript or submission package.",
        "",
        "## Verdict",
        "",
        "The scientific work is closed for a bounded behavioral-diagnostic claim tier. Closure is not universal validation: construction purity is unresolved, human annotation is incomplete, topology transfer is split, and internal mechanism claims remain blocked.",
        "",
        "| ID | Reviewers | Research status | Allowed conclusion | Blocked conclusion |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['concern_id']} | {row['reviewers']} | {row['research_status']} | "
            f"{row['allowed_conclusion']} | {row['blocked_conclusion']} |"
        )
    lines.extend(
        [
            "",
            "## Remaining boundary",
            "",
            "No additional opportunistic GPU run is authorized by the present evidence. Human annotation would be required only to promote the claim beyond controlled construction packages. The remaining work is reader-facing manuscript and package work, which is explicitly outside the current authorized scope.",
        ]
    )
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    decision["output_sha256"][str(DOC.relative_to(ROOT))] = sha256(DOC)
    decision_path = OUT / "reviewer_science_closure_decision.json"
    decision_path.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
