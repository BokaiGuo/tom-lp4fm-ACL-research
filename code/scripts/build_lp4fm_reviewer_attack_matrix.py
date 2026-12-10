#!/usr/bin/env python3
"""Generate the LP4FM linguistics/ML reviewer-defense matrix."""
from __future__ import annotations

import csv
import json
from pathlib import Path


OUT = Path("results/oral_readiness_pack_20260707/lp4fm_reviewer_attack_audit_20260804")


ROWS = [
    ("linguistics", "Accessibility is an undefined label for salience.", "Define accessibility operationally as the recoverable influence of a typed source on the answer margin under fixed latent events.", "Methods definition + typed topology interaction", "Do not claim a complete semantic theory of accessibility.", "definition_locked"),
    ("linguistics", "Reportative and factive predicates alter commitment or truth conditions, not only access.", "The dual reviewer-agent audit confirms event-state, answer-target, source-identity, truth-condition, scope, and reference preservation in 120/120 pairs, while commitment judgments agree in only 60/120. Commitment is therefore treated as part of the construction package, not as an isolated accessibility primitive.", "120-pair independent reviewer-agent audit", "No human validation, pure accessibility manipulation, or unique commitment operator claim.", "evidence_available_with_boundary"),
    ("linguistics", "Passive voice changes information structure and discourse coherence.", "The claim concerns compound constructional restriction, not a pure syntactic main effect; same-world active/passive pairs and validity judgments expose confounds.", "same-world construction factorial", "Do not equate voice with a single cognitive primitive.", "evidence_available"),
    ("linguistics", "The result is synthetic-English prompt engineering.", "The synthetic setting is used for source and event identifiability; generality is tested across realizations and explicitly bounded.", "four-realization replication + limitations", "No unrestricted English, multilingual, or human generality claim.", "evidence_available"),
    ("linguistics", "Why call this belief binding rather than ordinary instruction following?", "Typed conflict worlds hold the question and candidate ontology fixed while moving pressure among queried belief, reality, other-agent, and object sources.", "typed answer-controller arbitration", "Behavioral source control only; no human-like ToM attribution.", "evidence_available"),
    ("linguistics", "The construction labels are researcher-imposed.", "A blinded dual reviewer-agent audit preserves event state, answer target, and source identity in 120/120 pairs, but agreement on the primary changed dimension is only 20/120. We therefore analyze controlled construction packages rather than pure labeled primitives.", "independent reviewer-agent audit", "This is not human validation, and no unique linguistic dimension is identified for most pairs.", "evidence_available_with_boundary"),
    ("ml", "The saturation hypothesis is post-hoc.", "Discovery and confirmation are separated: the final 20 worlds have zero signature overlap and use a frozen inequality and gates.", "independent Stage-52 confirmation", "Operator selection remains unresolved.", "evidence_available"),
    ("ml", "16,700 prompt rows create pseudoreplication.", "The latent world is the sampling unit; all arms, lengths, and constructions remain clustered during bootstrap resampling.", "item-cluster bootstrap implementation", "No row-level independent-sample inference.", "evidence_available"),
    ("ml", "Weakest-link is not identified against average saturation.", "Both beat additivity on confirmation, while their direct comparison remains unresolved.", "model-comparison matrix", "Claim a saturating composition class, not a unique min/tropical operator.", "evidence_available"),
    ("ml", "One checkpoint cannot support an unqualified Foundation Models law.", "The exact 1,440-row protocol was frozen on Qwen3-8B. The directional residual failed while pooled predictor-control gains survived, establishing a partial checkpoint boundary rather than broad transfer.", "frozen Qwen3 replication + matched Qwen2.5 Base queue", "Avoid an unqualified plural law; use the Base/Instruct contrast only to distinguish family from instruction-tuning association.", "partial_boundary"),
    ("ml", "Qwen3 may only have a smaller logit scale.", "Positive affine gain would preserve residual sign and normalized geometry. Primitive-only five-fold affine transport fails both predicate gates against mean, shuffled, zero, and wrong-predicate controls.", "affine-gain invariance proposition and audit", "Claim downstream composition-shape rewiring, not a hidden-state mechanism.", "evidence_available"),
    ("ml", "Behavioral saturation implies a neural bottleneck circuit.", "The theorem is an input-output composition statement; older causal audits bound the mechanism at final readout.", "claim boundary + theorem-to-experiment map", "No hidden-state source-monitoring circuit or portable causal controller claim.", "evidence_available"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ("reviewer", "attack", "response", "evidence", "claim_boundary", "status")
    with (OUT / "reviewer_defense_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(fields); writer.writerows(ROWS)
    counts = {status: sum(row[-1] == status for row in ROWS) for status in sorted({row[-1] for row in ROWS})}
    decision = {
        "decision": "reviewer_attack_matrix_actionable",
        "n_attacks": len(ROWS),
        "status_counts": counts,
        "open_identification_holes": ["human linguistic validation", "unique changed-dimension identification"],
        "allowed_now": "Use evidence-available rows to revise the manuscript and track the two running gates separately.",
        "forbidden_now": "Do not answer open attacks with planned evidence or broaden claims before their gates complete.",
    }
    (OUT / "reviewer_attack_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    lines = ["# LP4FM reviewer attack audit", "", "| Reviewer | Attack | Defense | Boundary | Status |", "|---|---|---|---|---|"]
    for reviewer, attack, response, _evidence, boundary, status in ROWS:
        lines.append(f"| {reviewer} | {attack} | {response} | {boundary} | `{status}` |")
    (OUT / "reviewer_defense_matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
