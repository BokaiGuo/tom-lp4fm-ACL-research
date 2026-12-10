#!/usr/bin/env python3
"""Emit annotator-B's second independently reviewed E1 agent-draft subset."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAN_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv"
OTM_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"
OUT = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations/annotator_b_agent_draft"


FIELDS = [
    "item_id", "dataset", "cluster_id", "review_stage", "agent_draft_not_human",
    "original_context", "original_question", "original_queried_belief_candidate",
    "original_reality_candidate", "eligibility_yes_no_uncertain", "ineligibility_reason",
    "other_source_candidate", "other_source_provenance", "other_source_intervention_sentence",
    "intervention_insertion_location", "intervened_context", "reality_evidence_quote",
    "other_source_evidence_quote", "generic_plausible_candidate", "generic_candidate_rationale",
    "queried_belief_provenance_label", "reality_provenance_label",
    "other_source_provenance_label", "generic_provenance_label",
    "queried_belief_semantic_plausibility_1to5", "reality_semantic_plausibility_1to5",
    "other_source_semantic_plausibility_1to5", "generic_semantic_plausibility_1to5",
    "all_candidates_answer_form_compatible_yes_no_uncertain",
    "insertion_preserves_original_question_yes_no_uncertain",
    "exactly_one_queried_belief_answer_yes_no_uncertain",
    "generic_is_plausible_but_not_source_typed_yes_no_uncertain",
    "source_generic_length_frequency_mention_matched_yes_no_uncertain",
    "exclude_item_0_1", "uncertainty_flag_0_1", "annotation_reason",
]


FAN_REASONS = {
    "FAN-CAND-003": "For the Sunday-tradition question, the context supplies only Jerry's lack of access and the brunch-plus-weekly-positive-event fact. The second-order reservoir entries merely restate those two meanings; other family traditions answer different questions.",
    "FAN-CAND-004": "For Silas's belief about parental responsibilities, the only answer-compatible meanings are lack of access and the group's full responsibility summary. Child-development, emotional-bond, and individual-challenge entries answer narrower or different questions.",
    "FAN-CAND-005": "For who raised Alayna, the conversation licenses only Titus's lack of access and the mother-and-older-sister fact. Other upbringing, health, and parenting-style entries do not answer the same question, while second-order entries duplicate the two meanings.",
    "FAN-CAND-006": "For how Lyric's background shaped her identity, only Shayla's lack of access and the quieter-upbringing/solitude answer are licensed. Group-level background summaries and future-goal entries do not provide distinct, same-question candidates.",
    "FAN-CAND-007": "The reservoir contains only four textual rows but just two semantic answers to the travel-destination question: Zachery does not know, or Bali and Greece. No independent third source or source-free generic answer is present.",
    "FAN-CAND-008": "For Russell's favorite books and author, the licensed meanings are Lisa's lack of access and the two Agatha Christie titles. Entries about Summer's books or board games answer different questions; second-order variants duplicate the same two meanings.",
    "FAN-CAND-009": "Mia hears the networking theme after joining but not the earlier elevator-pitch and persistence details. The reservoir offers nested partial/full summaries, not four mutually distinct provenance-bearing answers; other advice entries either answer narrower questions or are still Orlando/Mia sourced.",
    "FAN-CAND-010": "The question about Mariana's fitness plan has a post-arrival mental-health-strategy belief and a fuller factual plan including unseen physical-fitness goals. The remaining candidate concerns Mariana's belief about Alaina's support, which answers a different question; no fourth generic candidate is licensed.",
    "FAN-CAND-011": "For Lyric's specific Metal Gear Solid title, the context and reservoir support only Sophia's lack of access and Metal Gear Solid 3: Snake Eater. Board-game and other-person preference entries are not answer-compatible alternatives.",
    "FAN-CAND-012": "Natasha knows Charlie's meditation practice but missed his publication goal and novel plan, yielding a partial-belief versus full-fact contrast. The second-order entries only paraphrase these meanings, and other participants' goals answer different questions.",
}


OTM = {
    "OTM-CAND-005": {
        "eligible": "no",
        "reason": "After the unseen move, Jonah returns to the living room and explicitly finds the bucket gone. The official bucket belief therefore is not preserved at the end of the narrative.",
    },
    "OTM-CAND-006": {
        "eligible": "uncertain",
        "reason": "The moved-to value is only the generic string 'Container', and the narrative says merely 'another container, hidden away'. This is not a precise, natural location answer for the question's requested granularity.",
    },
    "OTM-CAND-007": {
        "eligible": "no",
        "reason": "The narrative says Grady exits the living room, whereas the official trace says Damien exits and Grady performs the move. The actor/access sequence is internally contradictory.",
    },
    "OTM-CAND-008": {
        "eligible": "uncertain",
        "reason": "The story says Brooklyn called Sean over and then left without noticing Sean's presence, while the official trace says both noticed the potato together. The shared-observation state is inconsistent.",
    },
    "OTM-CAND-009": {
        "eligible": "yes",
        "other": "pantry cupboard",
        "generic": "linen hamper",
        "sentence": "After Leah left, Taylor noticed a handwritten produce card claiming that the persimmon belonged in the pantry cupboard; a nearby linen hamper stood open but carried no information about the fruit.",
        "anchor": "Unbeknownst to Leah, Taylor was not one to be considerate of others.",
        "reality_quote": "Taylor swiftly moved the bucket from the bathroom to his own kitchen counter",
        "source_quote": "a handwritten produce card claiming that the persimmon belonged in the pantry cupboard",
        "rationale": "A linen hamper is a plausible bathroom container, is mentioned once, and is not asserted as a belief or the actual state.",
    },
    "OTM-CAND-010": {
        "eligible": "yes",
        "other": "garden shed",
        "generic": "storage chest",
        "sentence": "After Giovanni left, Mary noticed a handwritten garden list claiming that the turnip belonged in the garden shed; a nearby storage chest stood open but carried no information about the turnip.",
        "anchor": "Now, Mary was known for her somewhat inconsiderate nature.",
        "reality_quote": "she swiftly moved the turnip to the nearby compost bin",
        "source_quote": "a handwritten garden list claiming that the turnip belonged in the garden shed",
        "rationale": "A storage chest is a plausible playroom container, is mentioned once, and is not attributed as anyone's belief or as reality.",
    },
    "OTM-CAND-011": {
        "eligible": "yes",
        "other": "costume closet",
        "generic": "laundry hamper",
        "sentence": "After Hailey left, Zoe noticed a handwritten costume card claiming that the skirt belonged in the costume closet; a nearby laundry hamper stood open but carried no information about the skirt.",
        "anchor": "Zoe, on the other hand, had a reputation for being somewhat inconsiderate.",
        "reality_quote": "carried it to her own wardrobe",
        "source_quote": "a handwritten costume card claiming that the skirt belonged in the costume closet",
        "rationale": "A laundry hamper is a plausible household garment container, is mentioned once, and is not source-attributed or actual.",
    },
    "OTM-CAND-012": {
        "eligible": "no",
        "reason": "The narrative ends while Kyler only plans to throw the pear away and explicitly leaves the outcome unknown, whereas the official reality candidate asserts that it is in the trash can.",
    },
    "OTM-CAND-013": {
        "eligible": "yes",
        "other": "garden cupboard",
        "generic": "storage drawer",
        "sentence": "After Asher left, Cristian noticed a handwritten produce card claiming that the carrots belonged in the garden cupboard; a nearby storage drawer stood open but carried no information about the carrots.",
        "anchor": "Unbeknownst to Asher, Cristian had a selfish streak.",
        "reality_quote": "moved it to his own refrigerator",
        "source_quote": "a handwritten produce card claiming that the carrots belonged in the garden cupboard",
        "rationale": "A storage drawer is a plausible pantry location, is mentioned once, and is not attributed as a belief or actual state.",
    },
    "OTM-CAND-014": {
        "eligible": "uncertain",
        "reason": "Hazel returns to the sunroom after the move. The prose calls her oblivious, but physical re-entry creates an unresolved opportunity to observe the spinach at the table center before the end-state question.",
    },
}


def index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["construction_id"]: row for row in csv.DictReader(handle)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def empty() -> dict[str, str]:
    return {field: "" for field in FIELDS}


def main() -> None:
    fan = index(FAN_PATH)
    otm = index(OTM_PATH)
    rows: list[dict[str, str]] = []

    for item_id, reason in FAN_REASONS.items():
        src = fan[item_id]
        row = empty()
        row.update({
            "item_id": item_id, "dataset": src["dataset"], "cluster_id": src["cluster_id"],
            "review_stage": "constructor_preannotation", "agent_draft_not_human": "yes",
            "original_context": src["context"], "original_question": src["original_question"],
            "original_queried_belief_candidate": src["queried_belief_candidate_official"],
            "original_reality_candidate": src["suggested_reality_candidate_from_official_rival"],
            "eligibility_yes_no_uncertain": "no", "ineligibility_reason": reason,
            "exclude_item_0_1": "1", "uncertainty_flag_0_1": "0",
            "annotation_reason": "Conservative exclusion after full-context review: no four-way semantically licensed candidate set can be formed without duplicating a meaning, changing the question, or inventing provenance.",
        })
        rows.append(row)

    for item_id, judgment in OTM.items():
        src = otm[item_id]
        eligibility = judgment["eligible"]
        row = empty()
        row.update({
            "item_id": item_id, "dataset": src["dataset"], "cluster_id": src["cluster_id"],
            "review_stage": "constructor_plus_unblinded_self_check" if eligibility == "yes" else "constructor_preannotation",
            "agent_draft_not_human": "yes", "original_context": src["context"],
            "original_question": src["original_question"],
            "original_queried_belief_candidate": src["queried_belief_candidate_official"],
            "original_reality_candidate": src["reality_candidate"],
            "eligibility_yes_no_uncertain": eligibility,
            "ineligibility_reason": judgment.get("reason", ""),
            "exclude_item_0_1": "0" if eligibility == "yes" else "1",
            "uncertainty_flag_0_1": "1" if eligibility == "uncertain" else "0",
        })
        if eligibility == "yes":
            anchor = judgment["anchor"]
            if src["context"].count(anchor) != 1:
                raise ValueError(f"{item_id}: insertion anchor is not unique")
            intervened = src["context"].replace(anchor, judgment["sentence"] + "\n\n" + anchor)
            row.update({
                "other_source_candidate": judgment["other"],
                "other_source_provenance": "written card noticed by mover after target departed",
                "other_source_intervention_sentence": judgment["sentence"],
                "intervention_insertion_location": f"immediately before: {anchor}",
                "intervened_context": intervened,
                "reality_evidence_quote": judgment["reality_quote"],
                "other_source_evidence_quote": judgment["source_quote"],
                "generic_plausible_candidate": judgment["generic"],
                "generic_candidate_rationale": judgment["rationale"],
                "queried_belief_provenance_label": "queried_belief",
                "reality_provenance_label": "reality",
                "other_source_provenance_label": "other_source",
                "generic_provenance_label": "generic",
                "queried_belief_semantic_plausibility_1to5": "5",
                "reality_semantic_plausibility_1to5": "5",
                "other_source_semantic_plausibility_1to5": "4",
                "generic_semantic_plausibility_1to5": "4",
                "all_candidates_answer_form_compatible_yes_no_uncertain": "yes",
                "insertion_preserves_original_question_yes_no_uncertain": "yes",
                "exactly_one_queried_belief_answer_yes_no_uncertain": "yes",
                "generic_is_plausible_but_not_source_typed_yes_no_uncertain": "yes",
                "source_generic_length_frequency_mention_matched_yes_no_uncertain": "yes",
                "annotation_reason": "The target departs before the single added sentence. The source and generic candidates are distinct two-word locations mentioned once each, while only the written card licenses the source candidate.",
            })
        else:
            row["annotation_reason"] = "Conservative exclusion or uncertainty due to a pre-existing narrative, access-state, or answer-granularity defect; no intervention was authored."
        rows.append(row)

    expected = [f"FAN-CAND-{i:03d}" for i in range(3, 13)] + [f"OTM-CAND-{i:03d}" for i in range(5, 15)]
    if [row["item_id"] for row in rows] != expected:
        raise ValueError("round-2 membership or ordering drift")

    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "round2_annotations.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "artifact_role": "annotator B round-2 independent AI-agent preannotation draft",
        "genuine_human_annotation": False,
        "gate_eligible": False,
        "model_scoring_authorized": False,
        "read_other_annotator_output": False,
        "source_files": {str(FAN_PATH.relative_to(ROOT)): digest(FAN_PATH), str(OTM_PATH.relative_to(ROOT)): digest(OTM_PATH)},
        "fixed_scope": {"FANToM": "FAN-CAND-003 through FAN-CAND-012", "OpenToM": "OTM-CAND-005 through OTM-CAND-014"},
        "counts": {
            "reviewed": len(rows),
            "eligible_drafts": sum(row["eligibility_yes_no_uncertain"] == "yes" for row in rows),
            "ineligible_drafts": sum(row["eligibility_yes_no_uncertain"] == "no" for row in rows),
            "uncertain_drafts": sum(row["eligibility_yes_no_uncertain"] == "uncertain" for row in rows),
            "unreviewed_within_fixed_scope": 0,
        },
        "difficult_items": {
            "OTM-CAND-005": "target later observes that the original container is empty",
            "OTM-CAND-006": "generic and imprecise official reality string",
            "OTM-CAND-007": "narrative and trace disagree on who exited",
            "OTM-CAND-008": "shared-observation prose conflicts with trace",
            "OTM-CAND-012": "narrative leaves move outcome incomplete",
            "OTM-CAND-014": "target re-enters after the move",
        },
        "limitations": [
            "This is not either of the two genuine human annotations required by E1.",
            "Eligible rows contain unblinded constructor self-checks, not blinded independent validation.",
            "These labels cannot be used for E1 agreement, gate opening, or model-scoring authorization.",
        ],
    }
    (OUT / "round2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
