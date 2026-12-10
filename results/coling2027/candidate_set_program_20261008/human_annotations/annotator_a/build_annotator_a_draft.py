#!/usr/bin/env python3
"""Build annotator A's conservative, non-human constructor draft.

This does not open the E1 validation gate.  Every included row was reviewed
against the supplied context; rows outside the explicitly listed IDs remain
uncovered rather than being filled by a heuristic.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
FAN = ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv"
OTM = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def insert_before_final_paragraph(context: str, sentence: str) -> str:
    """Insert one frozen sentence without rewriting any original text."""
    head, separator, tail = context.rstrip().rpartition("\n\n")
    if not separator:
        return context.rstrip() + "\n\n" + sentence
    return head + "\n\n" + sentence + "\n\n" + tail


fan_reasons = {
    "FAN-CAND-001": "The context licenses Gianna's partial belief and the actual Sara/Javier discussion, but no third source carries a distinct answer to the same question; the informed speakers converge on reality.",
    "FAN-CAND-002": "The context licenses Veronica's ignorance and Fatima's stated strategy, but supplies no distinct conflicting speaker/record answer about Fatima's strategy.",
    "FAN-CAND-003": "The context licenses Jerry's earlier ignorance and Kali's actual Sunday tradition, but no source states a third distinct Sunday tradition for Kali's family.",
    "FAN-CAND-004": "The context licenses Silas's ignorance and the group's actual list of parental responsibilities; no named source offers a distinct alternative list answering this same question.",
    "FAN-CAND-005": "The context licenses Titus's ignorance and the actual answer (Alayna's mother and older sister), but no third source has a distinct belief about who raised Alayna.",
    "FAN-CAND-006": "The context licenses Shayla's ignorance and the discussed effect of Lyric's quiet upbringing, but no distinct source-specific alternative account of Lyric's identity is present.",
    "FAN-CAND-007": "The context licenses Zachery's ignorance and the Bali/Greece fact pair, but no speaker or record supports a third distinct pair of favorite destinations.",
    "FAN-CAND-008": "The context licenses Lisa's ignorance and Russell's Agatha Christie favorites, but no third source attributes a distinct book-author answer to Russell.",
    "FAN-CAND-009": "The target heard part of Orlando's advice and missed other components, while Orlando/Curtis share the actual advice; no third source provides a distinct licensed answer to Orlando's initial advice.",
    "FAN-CAND-010": "The context distinguishes Alaina's later-accessible plan from Mariana's full earlier plan, but provides no third source with a distinct licensed account of Mariana's plan.",
}


otm_specs = {
    "OTM-CAND-001": ("locker", "cabinet", "After Bentley had left, a cabinet stood beside a locker, and a note on the wall incorrectly stated that the tie was in the locker.", "wall note", "With a heavy heart, he carefully placed the tie into a nearby donation box, hoping it would find a deserving owner."),
    "OTM-CAND-002": ("cabinet", "cupboard", "After Dylan had left, a cupboard stood beside a cabinet, and a posted inventory incorrectly listed the tangerine as being in the cabinet.", "posted inventory", "With a sly smile, Camden decided to move the tangerine to the center of the table, turning it into a visually appealing centerpiece."),
    "OTM-CAND-003": ("shelf", "rack", "After Thomas had left, a rack stood beside a shelf, and a delivery slip incorrectly listed the lime as being on the shelf.", "delivery slip", "With a mischievous grin, Benjamin headed home, eager to add the lime to his refrigerator."),
    "OTM-CAND-004": ("hamper", "cabinet", "After Zayden had left, a cabinet stood beside a hamper, and a storage label incorrectly listed the skirt as being in the hamper.", "storage label", "Respecting his friend's presumed aversion, Damien moved the skirt to a different closet, ensuring it was separated from Zayden's belongings."),
    "OTM-CAND-005": ("ottoman", "cabinet", "After Jonah had left, a cabinet stood beside an ottoman, and a household inventory incorrectly listed the socks as being in the ottoman.", "household inventory", "With a quick, swift motion, she transferred each sock from the bucket into her drawer, careful not to miss a single one."),
    "OTM-CAND-007": ("closet", "trunk", "After Damien had left, a trunk stood beside a closet, and a handwritten list incorrectly stated that the pajamas were in the closet.", "handwritten list", "So, in a somewhat devious move, he took the pajamas and relocated them to a friend's house."),
    "OTM-CAND-008": ("shed", "basket", "After Brooklyn had left, a basket stood beside a shed, and a garden inventory incorrectly listed the potato as being in the shed.", "garden inventory", "So, without hesitating, Sean swiftly moved the potato to a separate container labeled \"Non-Brooklyn\" to ensure it was clearly distinguishable from other food items."),
    "OTM-CAND-009": ("cabinet", "shelf", "After Leah had left, a shelf stood beside a cabinet, and a kitchen note incorrectly stated that the persimmon was in the cabinet.", "kitchen note", "Taylor swiftly moved the bucket from the bathroom to his own kitchen counter."),
    "OTM-CAND-010": ("cupboard", "box", "After Giovanni had left, a box stood beside a cupboard, and a cleanup list incorrectly stated that the turnip was in the cupboard.", "cleanup list", "With a determined expression on her face, she swiftly moved the turnip to the nearby compost bin, bidding it farewell."),
}


def main() -> None:
    fan_rows = read(FAN)
    otm_rows = read(OTM)
    fan_draft = []
    for source in fan_rows:
        if source["construction_id"] not in fan_reasons:
            continue
        row = dict(source)
        row["eligibility_yes_no_uncertain"] = "no"
        row["ineligibility_reason"] = fan_reasons[row["construction_id"]]
        row["constructor_comment"] = "Annotator A agent draft; item-specific conservative exclusion. Not genuine-human validation."
        fan_draft.append(row)

    otm_draft = []
    for source in otm_rows:
        spec = otm_specs.get(source["construction_id"])
        if spec is None:
            continue
        other, generic, sentence, provenance, reality_quote = spec
        row = dict(source)
        row.update({
            "reality_evidence_quote": reality_quote,
            "eligibility_yes_no_uncertain": "yes",
            "ineligibility_reason": "",
            "other_source_candidate": other,
            "other_source_provenance": provenance,
            "other_source_intervention_sentence": sentence,
            "intervention_insertion_location": "Insert immediately before the final narrative paragraph, after the target agent has left.",
            "intervened_context": insert_before_final_paragraph(source["context"], sentence),
            "other_source_evidence_quote": sentence,
            "generic_plausible_candidate": generic,
            "generic_candidate_rationale": f"{generic.capitalize()} is explicitly present as nearby storage/furniture, so it is locally plausible, but no person or record states that the {source['entity_of_interest']} is there.",
            "generic_candidate_not_source_typed_yes_no": "yes",
            "source_generic_length_frequency_mention_matched_yes_no": "yes",
            "all_four_candidates_answer_same_question_yes_no": "yes",
            "all_four_candidate_meanings_distinct_yes_no": "yes",
            "intervention_preserves_original_question_yes_no": "yes",
            "constructor_comment": "Annotator A agent draft; manually reviewed intervention proposal. Requires genuine-human review and blinded validation.",
        })
        otm_draft.append(row)

    write(OUT / "fantom_constructor_draft_A.csv", fan_draft)
    write(OUT / "opentom_constructor_draft_A.csv", otm_draft)

    covered = {row["construction_id"] for row in fan_draft + otm_draft}
    coverage = []
    for row in fan_rows + otm_rows:
        coverage.append({
            "item_id": row["construction_id"],
            "dataset": row["dataset"],
            "cluster_id": row["cluster_id"],
            "original_question": row["original_question"],
            "queried_belief_candidate_official": row["queried_belief_candidate_official"],
            "reality_candidate_or_suggestion": row.get("reality_candidate", "") or row.get("suggested_reality_candidate_from_official_rival", ""),
            "annotation_status": "agent_constructor_draft_reviewed" if row["construction_id"] in covered else "uncovered_constructor_pending",
            "provenance_validation": "not_applicable_until_candidate_set_frozen",
            "semantic_plausibility_validation": "not_applicable_until_candidate_set_frozen",
            "insertion_validity_validation": "not_applicable_until_candidate_set_frozen",
            "source_generic_matching_validation": "not_applicable_until_candidate_set_frozen",
            "reason": "Included in the A-specific draft." if row["construction_id"] in covered else "Not semantically reviewed by annotator A; no heuristic fill applied.",
        })
    write(OUT / "coverage_manifest_A.csv", coverage)

    summary = {
        "status": "agent_constructor_draft_only_not_genuine_human_annotation",
        "e1_gate_open": False,
        "model_scoring_authorized": False,
        "source_hashes": {
            str(FAN.relative_to(ROOT)): hashlib.sha256(FAN.read_bytes()).hexdigest(),
            str(OTM.relative_to(ROOT)): hashlib.sha256(OTM.read_bytes()).hexdigest(),
        },
        "source_counts": {"FANToM-v1": len(fan_rows), "OpenToM": len(otm_rows), "total": len(fan_rows) + len(otm_rows)},
        "reviewed_counts": {"FANToM-v1": len(fan_draft), "OpenToM": len(otm_draft), "total": len(fan_draft) + len(otm_draft)},
        "uncovered_counts": {"FANToM-v1": len(fan_rows) - len(fan_draft), "OpenToM": len(otm_rows) - len(otm_draft), "total": len(fan_rows) + len(otm_rows) - len(covered)},
        "reviewed_fantom_decisions": {"ineligible": len(fan_draft)},
        "reviewed_opentom_decisions": {"eligible_draft": len(otm_draft)},
        "validation_dimensions": "Not scored: constructor candidates must first be frozen, then role-blinded and judged by genuine independent humans.",
    }
    (OUT / "summary_A.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
