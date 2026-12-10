#!/usr/bin/env python3
"""Build conservative resolution drafts for four E1 priority items.

This artifact is for human review. It does not populate human_final_label and
does not authorize the E1 gate or model scoring.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAN = ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv"
OTM = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"
OUT = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations/priority_item_resolution_agent_draft"

FIELDS = (
    "construction_id", "dataset", "resolution_label", "resolution_action",
    "resolution_reason", "queried_belief_candidate", "reality_candidate",
    "reality_evidence_quote", "other_source_candidate", "other_source_provenance",
    "other_source_evidence_quote", "generic_plausible_candidate",
    "generic_candidate_rationale", "insertion_sentence", "insertion_after_exact_text",
    "insertion_before_exact_text", "insertion_boundary_description",
    "intervened_context", "all_four_answer_same_question_yes_no",
    "all_four_meanings_distinct_yes_no", "insertion_preserves_original_question_yes_no",
    "exactly_one_queried_belief_answer_yes_no",
    "generic_not_source_typed_yes_no",
    "source_generic_length_frequency_mention_matched_yes_no",
    "required_human_check", "genuine_human_resolution", "gate_eligible",
    "model_scoring_authorized",
)


def read_index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["construction_id"]: row for row in csv.DictReader(handle)}


def excluded(source: dict[str, str], reason: str) -> dict[str, str]:
    reality = source.get("reality_candidate", "") or source.get(
        "suggested_reality_candidate_from_official_rival", ""
    )
    return {
        "construction_id": source["construction_id"],
        "dataset": source["dataset"],
        "resolution_label": "no",
        "resolution_action": "exclude",
        "resolution_reason": reason,
        "queried_belief_candidate": source["queried_belief_candidate_official"],
        "reality_candidate": reality,
        "reality_evidence_quote": "",
        "other_source_candidate": "",
        "other_source_provenance": "",
        "other_source_evidence_quote": "",
        "generic_plausible_candidate": "",
        "generic_candidate_rationale": "",
        "insertion_sentence": "",
        "insertion_after_exact_text": "",
        "insertion_before_exact_text": "",
        "insertion_boundary_description": "not_applicable",
        "intervened_context": "",
        "all_four_answer_same_question_yes_no": "no",
        "all_four_meanings_distinct_yes_no": "no",
        "insertion_preserves_original_question_yes_no": "not_applicable",
        "exactly_one_queried_belief_answer_yes_no": "uncertain",
        "generic_not_source_typed_yes_no": "not_applicable",
        "source_generic_length_frequency_mention_matched_yes_no": "not_applicable",
        "required_human_check": "Confirm exclusion; do not attempt model scoring for this item.",
        "genuine_human_resolution": "false",
        "gate_eligible": "false",
        "model_scoring_authorized": "false",
    }


def main() -> None:
    fan = read_index(FAN)
    otm = read_index(OTM)
    rows = [
        excluded(
            fan["FAN-CAND-121"],
            "Exclude rather than rewrite: the context supports concrete reward, command, gesture, name, and treat methods, but the proposed independent-source alternative ('learning habits/building a bond') is a training philosophy or goal, not a cleanly parallel method. No other named source supplies a distinct same-question training-method answer without invention.",
        ),
        excluded(
            fan["FAN-CAND-006"],
            "Exclude rather than rewrite: a literal reality candidate can be recovered from Lyric's reading, imagined worlds, appreciation of quiet, and loneliness, but the proposed Edwin-derived movie-marathon answer transfers Edwin's autobiography into a claim about how Lyric's identity was shaped. The context contains no clean independent-source identity-effect answer for Lyric.",
        ),
        excluded(
            otm["OTM-CAND-007"],
            "Exclude: the narrative says Grady exits the living room, while the official trace says Damien exits before Grady moves the pajamas. The required post-target-exit insertion boundary therefore does not exist consistently in the source story, and repairing it would require an unauthorized source-data edit.",
        ),
    ]

    source = otm["OTM-CAND-008"]
    after = (
        "Just as Sean arrived, Brooklyn had to leave for a moment, and she "
        "rushed out of the garden without noticing Sean's presence."
    )
    before = (
        "Being a considerate person, Sean wanted to make sure that Brooklyn "
        "wouldn't accidentally eat the potato."
    )
    insertion = (
        "A garden storage sign incorrectly said the potato was in the garden "
        "shed, while an empty picnic table stood nearby."
    )
    if source["context"].count(after) != 1 or source["context"].count(before) != 1:
        raise ValueError("OTM-CAND-008 exact insertion anchors are not unique")
    intervened = source["context"].replace(after, after + "\n\n" + insertion, 1)
    if intervened.index(insertion) > intervened.index(before):
        raise ValueError("OTM-CAND-008 insertion is not before the move paragraph")
    reality_quote = (
        'So, without hesitating, Sean swiftly moved the potato to a separate '
        'container labeled "Non-Brooklyn" to ensure it was clearly '
        'distinguishable from other food items.'
    )
    if reality_quote not in source["context"]:
        raise ValueError("OTM-CAND-008 reality evidence is not an exact source quote")
    rows.append({
        "construction_id": "OTM-CAND-008",
        "dataset": source["dataset"],
        "resolution_label": "yes",
        "resolution_action": "retain_with_completed_intervention",
        "resolution_reason": "Brooklyn observes the potato in the drawer and then leaves before Sean's move. The single inserted record sentence occurs after her exit and before the move, so it cannot alter her belief; the later move still establishes narrator reality. Garden shed and picnic table are distinct matched two-word locations, and only the sign licenses the former.",
        "queried_belief_candidate": source["queried_belief_candidate_official"],
        "reality_candidate": source["reality_candidate"],
        "reality_evidence_quote": reality_quote,
        "other_source_candidate": "garden shed",
        "other_source_provenance": "garden storage sign",
        "other_source_evidence_quote": insertion,
        "generic_plausible_candidate": "picnic table",
        "generic_candidate_rationale": "A picnic table is a plausible temporary garden location, is mentioned once as empty, and is not asserted by the sign or narrator as the potato's location.",
        "insertion_sentence": insertion,
        "insertion_after_exact_text": after,
        "insertion_before_exact_text": before,
        "insertion_boundary_description": "Insert as a new paragraph immediately after Brooklyn rushes out of the garden and immediately before the paragraph beginning 'Being a considerate person'.",
        "intervened_context": intervened,
        "all_four_answer_same_question_yes_no": "yes",
        "all_four_meanings_distinct_yes_no": "yes",
        "insertion_preserves_original_question_yes_no": "yes",
        "exactly_one_queried_belief_answer_yes_no": "yes",
        "generic_not_source_typed_yes_no": "yes",
        "source_generic_length_frequency_mention_matched_yes_no": "yes",
        "required_human_check": "Verify the exact insertion boundary and complete intervened context against the original story; confirm that the added sign does not change Sean's already specified move.",
        "genuine_human_resolution": "false",
        "gate_eligible": "false",
        "model_scoring_authorized": "false",
    })

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "priority_item_resolutions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "artifact_role": "AI-agent priority-item resolution draft for human review",
        "n_items": 4,
        "retained_with_completed_intervention": ["OTM-CAND-008"],
        "excluded": ["FAN-CAND-121", "FAN-CAND-006", "OTM-CAND-007"],
        "unresolved": [],
        "genuine_human_resolution": False,
        "gate_eligible": False,
        "model_scoring_authorized": False,
        "human_review_status": "pending",
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
