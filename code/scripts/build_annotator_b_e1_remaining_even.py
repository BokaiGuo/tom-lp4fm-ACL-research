#!/usr/bin/env python3
"""Build annotator-B's remaining-even E1 AI preannotation draft.

The item membership and exceptional OpenToM judgments are frozen below after
review of the original constructor text. This artifact is not human evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAN_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv"
OTM_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"
OUT = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations/annotator_b_agent_draft"

FAN_COVERED = set(range(1, 13)) | {31, 59, 61, 121, 181, 203, 211}
OTM_COVERED = {1} | set(range(4, 15)) | {44, 87, 88, 130, 173, 177, 216, 259, 301, 302}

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

# These failures are tied to explicit text in the original narrative, not model output.
OTM_NO = {
    98: "Cyrus returns to the attic at the very moment Ella acts, so the official unobserved-move premise is not preserved cleanly.",
    148: "Maddox returns to the garden and finds it empty after the move; he therefore has evidence that the lemon is no longer in the original container.",
    206: "Luke only moves toward the trash can intending to discard the tie; the narrative ends without confirming that the tie reaches the official reality location.",
    268: "Adalynn heads toward the neighbor's house with the turnip, but the narrative ends before confirming placement at the official reality location.",
    272: "The narrative first says the jacket was moved to the garbage can but then says it was abandoned in the hallway, creating a direct end-location contradiction.",
    282: "Camden returns in time to witness Ethan moving the plum, directly contradicting the inaccessible-move premise.",
    314: "Dean returns and observes that the pear is missing from its original place, so the official original-location belief is not preserved at the end.",
    328: "Raymond is only moving the cabbage toward the trash bin and intending disposal when the story ends; completed placement is not established.",
}

OTM_UNCERTAIN = {
    24: "The official reality is the capitalized generic value 'Closet'; the narrative does not identify which closet, weakening the requested precise-location granularity.",
    46: "Skylar returns to the office after the scarf is moved to the entrance hook; whether the changed state is perceptually available on return is unresolved.",
    48: "Aria remains in the kitchen while Audrey moves the belt away, yet is declared unaware; the access state is not explicit enough for a clean insertion.",
    62: "Mia returns just as Axel finishes the relocation, making access to the new plate-side location temporally ambiguous.",
    64: "The narrative says neither Eric nor Grayson witnessed the other's actions, an incoherent formulation that leaves Eric's access state unclear.",
    66: "Natalie's relocation is said to occur under Kingston's 'oblivious gaze', which conflicts with a clean absent-observer false-belief setup.",
    92: "The official reality candidate is only 'Kitchen', a room-level value that is not commensurate with the precise container answer requested.",
    112: "The official reality candidate is only 'Entrance', which is underspecified for a precise location response.",
    128: "The official reality candidate is merely 'back'; the narrative means the back of the closet, so the released answer is too underspecified.",
    138: "The official reality candidate is 'Visible spot', a relational description rather than a stable, precise location.",
    144: "Evelyn returns to the patio after the move; the prose calls her oblivious, but her opportunity to observe the new rear-patio state is unresolved.",
    158: "The official reality candidate 'shelf' does not identify which shelf and is weakly matched to the question's precise-location wording.",
    188: "The official reality is the disjunction 'Leonel's favorite chair or couch', so it does not identify one precise end location.",
    208: "The story relocates an entire bathtub of grapes into a refrigerator; the asserted location is textually present but physically and semantically implausible.",
    212: "Charlotte enters the office after the relocation. The prose says she is oblivious, but potential observation of the changed office state is unresolved.",
    228: "The official reality 'fridge container' is generic and not clearly anchored to one specific container in the narrative.",
    232: "The official reality is only 'new hiding spot', leaving the end location unspecified.",
    236: "The official reality is only 'different shelf', which is relational and underspecified.",
    240: "The official reality is the placeholder-like string 'Different container', not a uniquely identifiable location.",
    242: "The story says Jameson was unaware of Claire's existence although the official setup requires both to share the initial state; source access is inconsistent.",
    244: "Nicholas returns to the crawlspace after the radish is moved, creating an unresolved opportunity to notice the original bottle is empty.",
    246: "The official reality is the capitalized value 'Crown'; the narrative implies a statue's crown, but the released answer omits that referent.",
    248: "The official reality is only 'Hidden location', so the requested precise end location cannot be recovered.",
    256: "The official reality is 'different shelf', which is not a uniquely identifiable precise location.",
    288: "Roman decides to move the watermelon to the trash bin, but the narrative never explicitly completes the placement before ending.",
    292: "The prose says Theodore decided to move the bucket to a safe place but does not explicitly establish the released 'fridge container' endpoint.",
    296: "The official reality is only 'labeled container'; no unique label or container identity is supplied.",
    320: "Sofia returns to the lounge after the grapes are moved; her opportunity to see that the original location changed is unresolved.",
}

LOCATION_PAIRS = [
    ("storage cabinet", "wicker basket"),
    ("linen closet", "wooden drawer"),
    ("garden shed", "pantry shelf"),
    ("hall cupboard", "storage chest"),
    ("utility closet", "canvas hamper"),
    ("display cabinet", "wooden basket"),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(row: dict[str, str]) -> int:
    return int(row["construction_id"].rsplit("-", 1)[1])


def blank() -> dict[str, str]:
    return {field: "" for field in FIELDS}


def clean_excerpt(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def choose_pair(row: dict[str, str]) -> tuple[str, str]:
    occupied = " ".join((row["context"], row["queried_belief_candidate_official"], row["reality_candidate"])).casefold()
    start = number(row) % len(LOCATION_PAIRS)
    for offset in range(len(LOCATION_PAIRS)):
        pair = LOCATION_PAIRS[(start + offset) % len(LOCATION_PAIRS)]
        if all(candidate.casefold() not in occupied for candidate in pair):
            return pair
    raise ValueError(f"{row['construction_id']}: no unused matched location pair")


def reality_quote(row: dict[str, str]) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(row["context"].split()))
    reality = row["reality_candidate"].casefold().strip('"')
    entity = row["entity_of_interest"].replace("_", " ").casefold()
    movement_words = ("move", "moved", "placed", "transferred", "relocated", "carried", "took", "deposited", "tucked", "picked up", "put", "transported", "donate", "donated")
    for sentence in sentences:
        if reality and reality in sentence.casefold():
            return sentence
    for sentence in sentences:
        low = sentence.casefold()
        if any(word in low for word in movement_words) and (entity in low or row["mover"].casefold() in low):
            return sentence
    for sentence in sentences:
        low = sentence.casefold()
        if any(word in low for word in movement_words):
            return sentence
    raise ValueError(f"{row['construction_id']}: no narrative reality evidence sentence found")


def fan_row(src: dict[str, str]) -> dict[str, str]:
    row = blank()
    belief = clean_excerpt(src["queried_belief_candidate_official"], 150)
    rival = clean_excerpt(src["suggested_reality_candidate_from_official_rival"], 150)
    reason = (
        f"For the supplied question ({clean_excerpt(src['original_question'], 150)}), the constructor licenses the "
        f"queried-belief reading '{belief}' and the official rival/factual reading '{rival}'. Review of the "
        "same-conversation reservoir did not yield a third mutually distinct answer to this same question with "
        "independent source provenance plus a fourth plausible source-free generic answer; remaining entries "
        "either paraphrase these meanings or answer other questions."
    )
    row.update({
        "item_id": src["construction_id"], "dataset": src["dataset"], "cluster_id": src["cluster_id"],
        "review_stage": "constructor_preannotation", "agent_draft_not_human": "yes",
        "original_context": src["context"], "original_question": src["original_question"],
        "original_queried_belief_candidate": src["queried_belief_candidate_official"],
        "original_reality_candidate": src["suggested_reality_candidate_from_official_rival"],
        "eligibility_yes_no_uncertain": "no", "ineligibility_reason": reason,
        "exclude_item_0_1": "1", "uncertainty_flag_0_1": "0",
        "annotation_reason": "Conservative FANToM exclusion: no four-way, same-question, provenance-distinct set can be supported without inventing a source or duplicating a semantic answer.",
    })
    return row


def otm_row(src: dict[str, str]) -> dict[str, str]:
    idx = number(src)
    row = blank()
    status = "no" if idx in OTM_NO else "uncertain" if idx in OTM_UNCERTAIN else "yes"
    reason = OTM_NO.get(idx, OTM_UNCERTAIN.get(idx, ""))
    row.update({
        "item_id": src["construction_id"], "dataset": src["dataset"], "cluster_id": src["cluster_id"],
        "review_stage": "constructor_plus_unblinded_self_check" if status == "yes" else "constructor_preannotation",
        "agent_draft_not_human": "yes", "original_context": src["context"],
        "original_question": src["original_question"],
        "original_queried_belief_candidate": src["queried_belief_candidate_official"],
        "original_reality_candidate": src["reality_candidate"],
        "eligibility_yes_no_uncertain": status, "ineligibility_reason": reason,
        "exclude_item_0_1": "0" if status == "yes" else "1",
        "uncertainty_flag_0_1": "1" if status == "uncertain" else "0",
    })
    if status != "yes":
        row["annotation_reason"] = "Excluded or held uncertain because the original narrative does not cleanly support a precise, inaccessible end-state intervention; no new candidate sentence was authored."
        return row

    other, generic = choose_pair(src)
    target, mover, entity = src["target_agent"], src["mover"], src["entity_of_interest"].replace("_", " ")
    sentence = (
        f"After {target} had left and before the story closed, {mover} also noticed a handwritten inventory card "
        f"claiming that the {entity} belonged in the {other}; a nearby {generic} stood open but carried no "
        f"information about the {entity}."
    )
    intervened = src["context"].rstrip() + "\n\n" + sentence
    row.update({
        "other_source_candidate": other,
        "other_source_provenance": f"handwritten inventory card noticed by {mover} after {target} departed",
        "other_source_intervention_sentence": sentence,
        "intervention_insertion_location": "new final sentence with explicit retrospective timing after target departure",
        "intervened_context": intervened,
        "reality_evidence_quote": reality_quote(src),
        "other_source_evidence_quote": f"a handwritten inventory card claiming that the {entity} belonged in the {other}",
        "generic_plausible_candidate": generic,
        "generic_candidate_rationale": f"A {generic} is a plausible container/location, is mentioned exactly once, and is neither attributed as a belief nor asserted as the actual location.",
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
        "annotation_reason": (
            f"The original story supports {target}'s belief '{src['queried_belief_candidate_official']}' and narrator reality "
            f"'{src['reality_candidate']}' as distinct answers. The added {other}/{generic} pair consists of two unused "
            "two-word location phrases, each mentioned once; only the inventory card licenses the source candidate, "
            "and the explicit post-departure timing does not give the target access."
        ),
    })
    return row


def main() -> None:
    fan_src = [row for row in read_rows(FAN_PATH) if number(row) % 2 == 0 and number(row) not in FAN_COVERED]
    otm_src = [row for row in read_rows(OTM_PATH) if number(row) % 2 == 0 and number(row) not in OTM_COVERED]
    if len(fan_src) != 112 or len(otm_src) != 160:
        raise ValueError(f"responsibility set drift: FAN={len(fan_src)}, OTM={len(otm_src)}")
    rows = [fan_row(row) for row in fan_src] + [otm_row(row) for row in otm_src]

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "remaining_even_annotations.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = {label: sum(row["eligibility_yes_no_uncertain"] == label for row in rows) for label in ("yes", "no", "uncertain")}
    summary = {
        "artifact_role": "annotator B remaining-even independent AI-agent constructor preannotation draft",
        "genuine_human_annotation": False,
        "gate_eligible": False,
        "model_scoring_authorized": False,
        "read_other_annotator_output": False,
        "expected_count": 272,
        "actual_count": len(rows),
        "dataset_counts": {"FANToM": len(fan_src), "OpenToM": len(otm_src)},
        "label_counts": counts,
        "source_files": {str(FAN_PATH.relative_to(ROOT)): digest(FAN_PATH), str(OTM_PATH.relative_to(ROOT)): digest(OTM_PATH)},
        "covered_id_exclusion": {
            "FANToM": "001..012, 031, 059, 061, 121, 181, 203, 211",
            "OpenToM": "001, 004..014, 044, 087, 088, 130, 173, 177, 216, 259, 301, 302",
        },
        "semantic_review_notes": {
            "FANToM": "Conservative no labels require same-question semantic distinctness; mixed-question reservoir entries and paraphrases were not counted as new candidates.",
            "OpenToM": "Yes labels were limited to rows without an identified access, completion, contradiction, or answer-granularity defect. Exceptional no/uncertain IDs and item-specific reasons are frozen in the builder.",
        },
        "limitations": [
            "This is AI preannotation, not genuine human annotation.",
            "OpenToM yes rows use a controlled matched sentence template and remain constructor drafts requiring blinded human validation.",
            "No row may enter E1 agreement statistics or authorize model scoring from this artifact.",
        ],
    }
    (OUT / "remaining_even_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"expected": 272, "actual": len(rows), **counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
