#!/usr/bin/env python3
"""Build the internal transfer-action closure without touching paper artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "results/coling2027/claim_evidence_matrix_20260930/claim_evidence_decision.json"
STAGE69 = ROOT / "results/coling2027/stage69_query_aligned_control_20261001/stage69_verdict_decision.json"
STAGE70 = ROOT / "results/coling2027/stage70_llama_multitoken_20261001/stage70_verdict_decision.json"
STAGE71 = ROOT / "results/coling2027/stage71_deepseek_multitoken_20261001/audit/stage71_decision.json"
STAGE72 = ROOT / "results/coling2027/stage72_mistral_multitoken_20261001/audit/stage72_decision.json"
STAGE73 = ROOT / "results/coling2027/stage73_qwen25_3b_multitoken_20261001/audit/stage73_decision.json"
STAGE74 = ROOT / "results/coling2027/stage74_mistral_lexical_profile_20261001/audit/stage74_lexical_profile_decision.json"
STAGE75 = ROOT / "results/coling2027/stage75_wrong_source_margin_20261001/stage75_decision.json"
REWRITE_SPEC = ROOT / "results/coling2027/internal_rewrite_spec_20261001/rewrite_spec.json"
OUT_DIR = ROOT / "results/coling2027/transfer_action_closure_20260930"
OUT = OUT_DIR / "action_closure_decision.json"
ACTION_STATUS = OUT_DIR / "action_status.csv"
DOC = ROOT / "docs/research/coling2027_transfer_action_closure_20260930.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    stage69 = json.loads(STAGE69.read_text(encoding="utf-8"))
    stage70 = json.loads(STAGE70.read_text(encoding="utf-8"))
    stage71 = json.loads(STAGE71.read_text(encoding="utf-8"))
    stage72 = json.loads(STAGE72.read_text(encoding="utf-8"))
    stage73 = json.loads(STAGE73.read_text(encoding="utf-8"))
    stage74 = json.loads(STAGE74.read_text(encoding="utf-8"))
    stage75 = json.loads(STAGE75.read_text(encoding="utf-8"))
    rewrite_spec = json.loads(REWRITE_SPEC.read_text(encoding="utf-8"))
    if not all(
        payload.get("complete")
        for payload in (claims, stage69, stage70, stage71, stage72, stage73, stage74, stage75, rewrite_spec)
    ):
        raise SystemExit("claim matrix, robustness verdicts, or rewrite specification is incomplete")

    lines = [
        "# COLING transfer-action closure audit",
        "",
        "## Outcome",
        "",
        "The research-side actions requested by the transfer review are closed or have an "
        "explicit bounded no-go result. Stage 69 additionally closes the concern that the "
        "binary-versus-typed measurement gap might require an explicit instruction/query source "
        "conflict. Manuscript integration, formatting, administration, and every submission-"
        "package task remain deferred by user instruction. No paper source or submission package "
        "was created, inspected, compiled, or modified.",
        "",
        "## Research actions",
        "",
        "| Review item | Current evidence | Verdict |",
        "|---|---|---|",
        "| R1 independent core replication | 40 unseen crossed worlds, three prespecified axes, world-cluster inference | Complete: description order and negation/evidence pass for Qwen2.5-7B-Instruct; reference form does not |",
        "| R2 construction validity | 720 frozen pairs, zero event/target/source identity failures, lexical diagnostics | Complete but bounded: controlled construction packages; no exact description-token-length subset and no primitive claim |",
        "| R3 cross-checkpoint matrix | 27 axis rows over nine checkpoint/scoring settings | Complete: description transports within tested Qwen Instruct checkpoints, not across tested families |",
        "| R4 source identifiability | Nine original comparisons, lexical-prior diagnostic, exact cyclic label balance, query-aligned control, and a seven-profile score-margin audit | Complete: the hidden wrong-source lower bound stays positive after label balance, query alignment, and a fixed 1.5x odds separation threshold |",
        "| R5 recent novelty | Seven-paper comparison; full methods checked for four closest 2026 papers | Complete: defend four-way epistemic-role identifiability/topology, not generic source preference or linguistic sensitivity |",
        "| R6 multi-token robustness | 20-world full-sequence scoring for Qwen2.5-7B Instruct/Base, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct, DeepSeek-R1-Distill-Qwen-7B, and two wordpiece-disjoint Mistral vocabularies | Complete split result: the measurement gap survives every tested fixed two-token interface, including both Mistral vocabularies; magnitude and topology remain interface-sensitive |",
        "| R7 small-N robustness | sign-flip tests, standardized effects, scenario scatter, 480 leave-one-world-out fits | Complete: every non-null cell is 40/40 interval-class stable |",
        "| R11 model-family boundary | Llama-3.2-3B-Instruct on identical topology, exact-balanced-label, and query-aligned protocols, plus Mistral-7B-Instruct-v0.3 complete-sequence scoring | Complete split result: the measurement gap replicates across named independent architectures; topology does not transport uniformly and conflict amplification is not shared |",
        "",
        "## Stage 69 closure",
        "",
        "The authoritative prompt-identical control uses 11,520 rows and 40 worlds per model. "
        "The query-aligned hidden wrong-source gap is 7.14% [6.26%, 8.05%] for "
        "Qwen2.5-7B-Instruct and 25.94% [23.87%, 28.00%] for Llama-3.2-3B-Instruct. "
        "Explicit source conflict adds 1.78 percentage points [1.23, 2.32] for Qwen and "
        "0.95 points [-0.15, 2.05] for Llama; only the Qwen amplification gate passes.",
        "",
        "The original Stage 69 mixed-manifest audit is invalid and retained only as provenance. "
        "The authoritative Qwen-frozen manifest hash is "
        "`69fd31ca0c3e48cb672c0f4d7815d505ad9e225c77c01cdc7d0243c87ed9bc7e`; "
        "both final score files match it on 11,520/11,520 prompt hashes.",
        "",
        "## Stage 70 closure",
        "",
        "The Llama full-sequence control contains 720 exact-length rows over 20 independent "
        "worlds. Binary correctness is 67.50%, typed correctness is 43.19%, and the hidden "
        "wrong-source rate is 24.31% [15.14%, 33.61%]. Its difference from the matched "
        "single-token rate is -4.44 percentage points [-13.06, 4.72], p=0.355. All three "
        "full-sequence topology intervals include zero; the answer-interface measurement result "
        "transfers, while topology invariance does not.",
        "",
        "## Stage 71 closure",
        "",
        "The DeepSeek full-sequence control contains 720 exact-length rows over 20 independent "
        "worlds. Binary correctness is 79.86%, typed correctness is 66.81%, and the hidden "
        "wrong-source rate is 13.06% [7.92%, 20.14%]. Description order retains the positive "
        "Qwen direction, reference form remains unresolved, and negation/evidential wording "
        "reverses the focal Qwen direction. Because this checkpoint uses a Qwen-family backbone "
        "and tokenizer, it is an additional checkpoint result rather than independent-architecture evidence.",
        "",
        "## Stage 72 closure",
        "",
        "The Mistral full-sequence control contains 720 exact-length rows over 20 independent "
        "worlds. Binary correctness is 88.19%, typed correctness is 85.42%, and the hidden "
        "wrong-source rate is 2.78% [0.83%, 5.42%]. This adds an independent Mistral "
        "architecture replication of the measurement gap. Description and reference intervals "
        "include zero, while negation/evidential wording is negative; measurement transport "
        "therefore does not imply topology invariance.",
        "",
        "## Stage 73 closure",
        "",
        "The Qwen2.5-3B full-sequence control contains 720 exact-length rows over 20 independent "
        "worlds. Binary correctness is 55.42%, typed correctness is 38.33%, and the hidden "
        "wrong-source rate is 17.08% [7.22%, 29.31%]. Description order remains positive, "
        "while reference and negation/evidence intervals include zero. This is within-Qwen "
        "scale/checkpoint evidence, not an independent-family or causal scale result.",
        "",
        "## Stage 74 closure",
        "",
        "The second Mistral lexical profile contains the same 720 experimental identities over "
        "20 worlds but replaces all candidate wordpieces. Its hidden wrong-source rate is "
        "10.56% [5.00%, 17.22%], so the primary replication passes. The paired increase over "
        "profile A is 7.78 percentage points [2.22, 14.58]. Description order changes from "
        "unresolved to positive, reference remains unresolved, and negation/evidence remains "
        "negative. The gap therefore survives two frozen vocabularies, but its magnitude and "
        "topology are not vocabulary invariant.",
        "",
        "## Stage 75 closure",
        "",
        "At the frozen 1.5x odds threshold, all seven complete-sequence checkpoint/profile "
        "controls retain positive world-bootstrap lower bounds for typed wrong-source capture. "
        "Robust rates range from 1.67% to 21.11%, and 47.8% to 86.9% of the original hidden "
        "wrong-source cases survive. This rules out exact or near ties as a complete explanation, "
        "while remaining behavioral score separation rather than an internal mechanism or a "
        "pooled model-family prevalence estimate.",
        "",
        "## Ready internal surfaces, not integrated into the paper",
        "",
        "- R8: behavioral-only claim language is encoded in the claim/evidence matrix.",
        "- R9: internal-mechanism gate is false; no further activation experiments are warranted.",
        "- R10: validated measurement-gap robustness and complete-sequence topology-boundary figures are ready as standalone research artifacts.",
        "- R12: a validated internal rewrite specification fixes the hierarchy as measurement first, bounded construction effects second, and checkpoint/family boundaries third.",
        "",
        "These do not imply manuscript revision. Paper integration remains intentionally frozen.",
        "",
        "## Explicitly deferred or out of scope",
        "",
        "- R13 anonymous artifact: excluded. No package was created, inspected, or modified.",
        "- R14 unified compute ledger: deferred as reporting/package work, not a scientific blocker.",
        "- R15 template, page-limit, author, and submission administration: deferred with all paper work.",
        "- Human linguistic annotation: not started; claims were narrowed instead of rushing recruitment or ethics handling.",
        "",
        "## Current handoff boundary",
        "",
        "The evidence supports a COLING paper centered on a behavioral measurement contribution: "
        "binary accuracy can conceal typed wrong-source capture, including without explicit source "
        "conflict. It does not identify internal causal source selection, arbitrary-vocabulary "
        "invariance, natural-language prevalence, or universal model-family generality.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")

    action_rows = [
        {
            "review_item": "R1", "priority": "P0",
            "request": "independent replication of core typed arbitration",
            "status": "research_complete",
            "evidence": "Stage 58, 40 independent worlds and three prespecified axes",
            "decision_boundary": "description and negation/evidence pass for Qwen2.5-7B-Instruct; reference form does not",
        },
        {
            "review_item": "R2", "priority": "P0",
            "request": "construction purity and lexical confound audit",
            "status": "research_complete_bounded",
            "evidence": "720-pair strict task-invariance audit plus lexical diagnostics",
            "decision_boundary": "task semantics invariant; no exact description-token-length subset; controlled construction packages only",
        },
        {
            "review_item": "R3", "priority": "P0",
            "request": "cross-checkpoint core Gamma matrix and checkpoint-specific composition",
            "status": "research_complete",
            "evidence": "27 axis rows over nine checkpoint/scoring settings",
            "decision_boundary": "description transports only within tested Qwen Instruct checkpoints; no cross-family law",
        },
        {
            "review_item": "R4", "priority": "P0",
            "request": "accuracy versus intended-source disagreement",
            "status": "research_complete",
            "evidence": "nine original settings; lexical diagnostic; exact label balance; query-aligned and full-sequence controls",
            "decision_boundary": "binary accuracy hides typed wrong-source capture; behavioral answer interface only",
        },
        {
            "review_item": "R5", "priority": "P0",
            "request": "2025-2026 novelty comparison",
            "status": "research_complete",
            "evidence": "seven-paper landscape with full-method inspection of four closest 2026 papers",
            "decision_boundary": "novelty is four-way epistemic-role identifiability and topology; not source preference broadly",
        },
        {
            "review_item": "R6", "priority": "P1",
            "request": "multi-token robustness",
            "status": "research_complete_bounded",
            "evidence": "20-world full-sequence Qwen Instruct/Base, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct, DeepSeek-R1-Distill-Qwen-7B, and two wordpiece-disjoint Mistral vocabularies",
            "decision_boundary": "measurement gap survives every tested fixed two-token interface; Mistral magnitude and topology remain vocabulary-sensitive",
        },
        {
            "review_item": "R7", "priority": "P1",
            "request": "small-N permutation effect size scatter and outlier audit",
            "status": "research_complete",
            "evidence": "sign-flip tests, standardized effects, world scatter, and 480 leave-one-world-out fits",
            "decision_boundary": "all seven non-null cells preserve interval class under every single-world omission",
        },
        {
            "review_item": "R8", "priority": "P1",
            "request": "replace internal-governance wording with behavioral claims",
            "status": "internal_claim_gate_complete_manuscript_deferred",
            "evidence": "claim/evidence matrix internal-mechanism gate and forbidden wording",
            "decision_boundary": "only behavioral answer-source arbitration or preference is licensed",
        },
        {
            "review_item": "R9", "priority": "P1",
            "request": "demote activation-intervention line",
            "status": "no_new_research_authorized_manuscript_deferred",
            "evidence": "internal mechanism gate remains false",
            "decision_boundary": "no further activation experiments; manuscript placement awaits permission",
        },
        {
            "review_item": "R10", "priority": "P1",
            "request": "simplify Figure 1 around source identifiability",
            "status": "standalone_research_figures_complete_manuscript_deferred",
            "evidence": "validated source-identifiability schematic, measurement-gap robustness, and same-interface topology-boundary vector figures plus source data and captions",
            "decision_boundary": "paper figure replacement awaits permission",
        },
        {
            "review_item": "R11", "priority": "P1",
            "request": "justify model selection or add one family",
            "status": "research_complete",
            "evidence": "Llama identical-protocol single-token, exact-balanced, query-aligned, and full-sequence evaluations plus Mistral complete-sequence scoring",
            "decision_boundary": "measurement replicates in named Qwen/Llama/Mistral checkpoints; topology transport fails",
        },
        {
            "review_item": "R12", "priority": "P1",
            "request": "reduce contribution sprawl",
            "status": "internal_spine_complete_manuscript_deferred",
            "evidence": "16-claim bounded synthesis plus five validated, source-linked displays and the evidence-placement blueprint",
            "decision_boundary": "lead measurement; construction and checkpoint findings secondary; mechanism blocked",
        },
        {
            "review_item": "R13", "priority": "P2",
            "request": "anonymous reproducibility package",
            "status": "explicitly_out_of_scope",
            "evidence": "user instruction: do not handle submission package",
            "decision_boundary": "no package created, inspected, or modified",
        },
        {
            "review_item": "R14", "priority": "P2",
            "request": "compute reporting ledger",
            "status": "deferred_not_scientific_blocker",
            "evidence": "run artifacts exist but no unified reporting ledger is authorized",
            "decision_boundary": "do not divert into submission reporting while package work is out of scope",
        },
        {
            "review_item": "R15", "priority": "P0_admin",
            "request": "COLING template page limit and submission checks",
            "status": "explicitly_deferred",
            "evidence": "user instruction: do not modify paper",
            "decision_boundary": "paper directory not modified or compiled",
        },
    ]
    write_csv(ACTION_STATUS, action_rows)

    qwen = stage69["models"]["Qwen2.5-7B-Instruct"]
    llama = stage69["models"]["Llama-3.2-3B-Instruct"]
    decision = {
        "decision": "research_side_transfer_actions_closed_with_bounded_no_go_results",
        "date": "2026-10-01",
        "research_complete": ["R1", "R3", "R4", "R5", "R7", "R11"],
        "research_complete_bounded": ["R2", "R6"],
        "internal_claim_or_figure_ready_manuscript_deferred": ["R8", "R9", "R10", "R12"],
        "explicitly_out_of_scope_or_deferred": ["R13", "R14", "R15"],
        "paper_modified": False,
        "paper_compiled": False,
        "submission_package_created_inspected_or_modified": False,
        "human_annotation_started": False,
        "remaining_research_blocker": None,
        "remaining_goal_work": (
            "Manuscript restructuring and reader-facing integration remain intentionally "
            "deferred until the user permits paper changes."
        ),
        "strongest_supported_contribution": claims["measurement_claim"],
        "strongest_boundary": (
            "Behavioral answer-interface evidence only; explicit conflict amplification passes "
            "for Qwen2.5-7B-Instruct but not Llama-3.2-3B-Instruct. Llama full-sequence "
            "topology intervals are null; DeepSeek retains description direction but reverses "
            "negation/evidence and is not an independent architecture; Mistral independently "
            "replicates the measurement gap across two wordpiece-disjoint vocabularies, while "
            "the magnitude and description-order topology change across profiles. A frozen "
            "1.5x odds audit shows nonzero robust wrong-source capture in every tested profile, "
            "but no cross-profile pooled prevalence or mechanism is inferred."
        ),
        "query_aligned_control": {
            "status": "complete_prompt_identical_two_checkpoint_control",
            "n_rows_per_model": 11520,
            "n_worlds": 40,
            "manifest_sha256": stage69["provenance"]["frozen_manifest_sha256"],
            "aligned_hidden_wrong_source_rate": {
                "Qwen2.5-7B-Instruct": qwen["aligned_hidden_wrong_source_rate"],
                "Llama-3.2-3B-Instruct": llama["aligned_hidden_wrong_source_rate"],
            },
            "both_world_bootstrap_lower_bounds_positive": True,
            "conflict_amplification_pass": {
                "Qwen2.5-7B-Instruct": qwen["conflict_amplification_pass"],
                "Llama-3.2-3B-Instruct": llama["conflict_amplification_pass"],
            },
            "invalid_mixed_manifest_audit_excluded": True,
        },
        "complete_two_token_sequence_control": {
            "status": "complete_named_checkpoint_measurement_evidence_with_architecture_boundary",
            "llama_n_rows": stage70["n_rows"],
            "llama_n_worlds": stage70["n_worlds"],
            "llama_hidden_wrong_source_rate": stage70[
                "full_sequence_hidden_wrong_source_rate"
            ],
            "llama_hidden_world_bootstrap_ci": stage70["full_sequence_hidden_ci"],
            "llama_full_minus_single_rate": stage70["full_minus_single_hidden_rate"],
            "llama_full_minus_single_ci": stage70["full_minus_single_hidden_ci"],
            "all_llama_full_sequence_topology_intervals_include_zero": True,
            "deepseek_n_rows": stage71["n_rows"],
            "deepseek_n_worlds": stage71["n_worlds"],
            "deepseek_measurement_gap_pass": stage71["primary_gap_pass"],
            "deepseek_independent_architecture": False,
            "qwen25_3b_n_rows": stage73["n_rows"],
            "qwen25_3b_n_worlds": stage73["n_worlds"],
            "qwen25_3b_measurement_gap_pass": stage73["primary_gap_pass"],
            "qwen25_3b_independent_architecture": False,
            "mistral_n_rows": stage72["n_rows"],
            "mistral_n_worlds": stage72["n_worlds"],
            "mistral_measurement_gap_pass": stage72["primary_gap_pass"],
            "mistral_independent_architecture": True,
            "mistral_second_vocabulary_replication": stage74["primary_replication_pass"],
            "mistral_profile_delta_ci_includes_zero": stage74[
                "profile_delta_ci_includes_zero"
            ],
            "mistral_magnitude_vocabulary_sensitive": True,
            "measurement_gap_has_independent_architecture_replication": True,
            "topology_invariant_across_named_checkpoints": False,
            "arbitrary_vocabulary_invariance": False,
        },
        "wrong_source_margin_audit": {
            "status": stage75["decision"],
            "primary_odds_ratio": stage75["primary_odds_ratio"],
            "n_profiles": stage75["n_profiles"],
            "all_profile_bootstrap_lower_bounds_positive": len(
                stage75["positive_margin_replication_profiles"]
            ) == stage75["n_profiles"],
            "no_pooled_family_estimate": stage75["no_pooled_family_estimate"],
        },
        "forbidden": stage69["forbidden_claims"],
        "input_sha256": {
            str(CLAIMS.relative_to(ROOT)): sha256(CLAIMS),
            str(STAGE69.relative_to(ROOT)): sha256(STAGE69),
            str(STAGE70.relative_to(ROOT)): sha256(STAGE70),
            str(STAGE71.relative_to(ROOT)): sha256(STAGE71),
            str(STAGE72.relative_to(ROOT)): sha256(STAGE72),
            str(STAGE73.relative_to(ROOT)): sha256(STAGE73),
            str(STAGE74.relative_to(ROOT)): sha256(STAGE74),
            str(STAGE75.relative_to(ROOT)): sha256(STAGE75),
            str(REWRITE_SPEC.relative_to(ROOT)): sha256(REWRITE_SPEC),
        },
        "output_sha256": {
            str(DOC.relative_to(ROOT)): sha256(DOC),
            str(ACTION_STATUS.relative_to(ROOT)): sha256(ACTION_STATUS),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
