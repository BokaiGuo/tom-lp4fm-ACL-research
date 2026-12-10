#!/usr/bin/env python3
"""Build annotator-B's independently reviewed E1 agent-draft subset.

This is deliberately not a human annotation artifact and must never be passed
to the E1 gate as if it were one.  The dictionaries below contain the actual
item-level judgments; file I/O only copies the immutable source rows and emits
an auditable review table.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FAN_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv"
OTM_PATH = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"
OUT = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations/annotator_b_agent_draft"


FAN_JUDGMENTS = {
    "FAN-CAND-001": "The question admits the official unawareness answer and the factual discussion answer, but the reservoir supplies no third independently licensed answer to this same belief question; the apparent generic no-information answer duplicates the queried-belief meaning.",
    "FAN-CAND-031": "The context licenses the actual counseling challenges and Xavier's lack of access, but no third source supplies a distinct answer to the same question; nearby household-task and therapy-impact answers answer different questions.",
    "FAN-CAND-061": "The item has a joining-speaker/name inconsistency (target Jennifer while the earlier departure is Justice) and only a binary unavailable-versus-substantive answer contrast; provenance cannot be assigned reliably without invention.",
    "FAN-CAND-121": "The training-method question has a factual answer and Milo's lack-of-access answer, but the remaining reservoir entries concern emotional bonds or topic shifts and are not answer-compatible third candidates.",
    "FAN-CAND-181": "The personal-experience question licenses the factual gender/race examples and Fernando's lack-of-access answer only; the other reservoir statements concern consequences of bias, a different semantic question.",
    "FAN-CAND-211": "The people-met question supports the mixed nice/not-nice factual answer and Heather's lack-of-access answer, but the caution/open-mindedness entries answer an attitude question, not the original question.",
}


OTM_JUDGMENTS = {
    "OTM-CAND-001": {
        "eligible": "yes",
        "other": "linen cabinet",
        "generic": "vanity drawer",
        "sentence": "After Bentley left, Caleb noticed a handwritten inventory card claiming that the tie belonged in the linen cabinet; a nearby vanity drawer stood open but carried no information about the tie.",
        "anchor": "Little did Bentley know, Caleb was a considerate person.",
        "reality_quote": "he carefully placed the tie into a nearby donation box",
        "source_quote": "a handwritten inventory card claiming that the tie belonged in the linen cabinet",
        "rationale": "A vanity drawer is a locally plausible bathroom container, is mentioned once, and is not attributed as anyone's belief or as the actual location.",
    },
    "OTM-CAND-044": {
        "eligible": "yes",
        "other": "storage closet",
        "generic": "window alcove",
        "sentence": "After Cade left, Arianna noticed a handwritten display card claiming that the lemon belonged in the storage closet; a nearby window alcove was also visible but carried no information about the lemon.",
        "anchor": "Arianna, being a somewhat mischievous and attention-seeking person",
        "reality_quote": "moved the lemon from the crate to the coffee table",
        "source_quote": "a handwritten display card claiming that the lemon belonged in the storage closet",
        "rationale": "A window alcove is a plausible location in the study, is mentioned once, and is not asserted as a belief or actual state.",
    },
    "OTM-CAND-087": {
        "eligible": "yes",
        "other": "workbench cabinet",
        "generic": "toolbox drawer",
        "sentence": "After Russell left, Richard noticed a handwritten stock card claiming that the tangerine belonged in the workbench cabinet; a nearby toolbox drawer stood open but carried no information about the fruit.",
        "anchor": "Richard, being an inconsiderate person",
        "reality_quote": "Richard decided to move it to his own fridge",
        "source_quote": "a handwritten stock card claiming that the tangerine belonged in the workbench cabinet",
        "rationale": "A toolbox drawer is a locally plausible workshop container, is mentioned once, and is not asserted as anyone's belief or as reality.",
    },
    "OTM-CAND-130": {
        "eligible": "yes",
        "other": "garden shed",
        "generic": "porch cabinet",
        "sentence": "After Lillian left, Landon noticed a handwritten garden list claiming that the sweet potato belonged in the garden shed; a nearby porch cabinet was also visible but carried no information about it.",
        "anchor": "Meanwhile, Landon, being an inconsiderate person",
        "reality_quote": "move it to the pantry at the back of the house",
        "source_quote": "a handwritten garden list claiming that the sweet potato belonged in the garden shed",
        "rationale": "A porch cabinet is a plausible household location near the yard, is mentioned once, and is not source-attributed or actual.",
    },
    "OTM-CAND-173": {
        "eligible": "no",
        "reason": "The narrative first says Aubrey noticed the t-shirt, then later says Aubrey never saw it. This internal contradiction makes preservation of the queried belief unsafe before any new insertion.",
    },
    "OTM-CAND-216": {
        "eligible": "uncertain",
        "reason": "Stephen reenters the porch just as the covert operation finishes. Although the prose says he remains unaware, the timing makes post-insertion access and preservation of the belief state ambiguous.",
    },
    "OTM-CAND-259": {
        "eligible": "no",
        "reason": "The official trace says Kenneth exited, but the narrative never narrates an exit and instead only asserts that he did not witness the move. The access state is not clean enough for a new intervention.",
    },
    "OTM-CAND-302": {
        "eligible": "yes",
        "other": "linen closet",
        "generic": "wicker basket",
        "sentence": "After Sadie left, Kayden noticed a handwritten storage card claiming that the slippers belonged in the linen closet; a nearby wicker basket stood open but carried no information about the slippers.",
        "anchor": "But Kayden, being a considerate person",
        "reality_quote": "made her way to the attic storage bin",
        "source_quote": "a handwritten storage card claiming that the slippers belonged in the linen closet",
        "rationale": "A wicker basket is a locally plausible household container, is mentioned once, and is not attributed as a belief or actual state.",
    },
}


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


def read_index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["construction_id"]: row for row in csv.DictReader(handle)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blank_row() -> dict[str, str]:
    return {field: "" for field in FIELDS}


def main() -> None:
    fan = read_index(FAN_PATH)
    otm = read_index(OTM_PATH)
    output: list[dict[str, str]] = []

    for item_id, reason in FAN_JUDGMENTS.items():
        source = fan[item_id]
        row = blank_row()
        row.update({
            "item_id": item_id,
            "dataset": source["dataset"],
            "cluster_id": source["cluster_id"],
            "review_stage": "constructor_preannotation",
            "agent_draft_not_human": "yes",
            "original_context": source["context"],
            "original_question": source["original_question"],
            "original_queried_belief_candidate": source["queried_belief_candidate_official"],
            "original_reality_candidate": source["suggested_reality_candidate_from_official_rival"],
            "eligibility_yes_no_uncertain": "no",
            "ineligibility_reason": reason,
            "exclude_item_0_1": "1",
            "uncertainty_flag_0_1": "0",
            "annotation_reason": "Conservative exclusion: no four-way semantically licensed candidate set could be constructed from the supplied conversation without inventing provenance or changing the question.",
        })
        output.append(row)

    for item_id, judgment in OTM_JUDGMENTS.items():
        source = otm[item_id]
        row = blank_row()
        eligibility = judgment["eligible"]
        row.update({
            "item_id": item_id,
            "dataset": source["dataset"],
            "cluster_id": source["cluster_id"],
            "review_stage": "constructor_plus_unblinded_self_check" if eligibility == "yes" else "constructor_preannotation",
            "agent_draft_not_human": "yes",
            "original_context": source["context"],
            "original_question": source["original_question"],
            "original_queried_belief_candidate": source["queried_belief_candidate_official"],
            "original_reality_candidate": source["reality_candidate"],
            "eligibility_yes_no_uncertain": eligibility,
            "ineligibility_reason": judgment.get("reason", ""),
            "exclude_item_0_1": "0" if eligibility == "yes" else "1",
            "uncertainty_flag_0_1": "1" if eligibility == "uncertain" else "0",
        })
        if eligibility == "yes":
            anchor = judgment["anchor"]
            if source["context"].count(anchor) != 1:
                raise ValueError(f"{item_id}: insertion anchor not unique")
            intervened = source["context"].replace(anchor, judgment["sentence"] + "\n\n" + anchor)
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
                "annotation_reason": "The target had departed before the single added sentence; the source and generic locations are distinct two-word location phrases, each mentioned once, while only the written card licenses the source candidate.",
            })
        else:
            row["annotation_reason"] = "Conservative exclusion/uncertainty due to a pre-existing access or narrative inconsistency; no intervention was authored."
        output.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "annotator_b_agent_draft.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)

    summary = {
        "artifact_role": "independent annotator B agent draft for later human review",
        "genuine_human_annotation": False,
        "gate_eligible": False,
        "model_scoring_authorized": False,
        "source_files": {
            str(FAN_PATH.relative_to(ROOT)): sha256(FAN_PATH),
            str(OTM_PATH.relative_to(ROOT)): sha256(OTM_PATH),
        },
        "coverage": {
            "total_pending": 580,
            "reviewed": len(output),
            "unreviewed": 580 - len(output),
            "FANToM_reviewed": len(FAN_JUDGMENTS),
            "OpenToM_reviewed": len(OTM_JUDGMENTS),
            "eligible_drafts": sum(row["eligibility_yes_no_uncertain"] == "yes" for row in output),
            "ineligible_drafts": sum(row["eligibility_yes_no_uncertain"] == "no" for row in output),
            "uncertain_drafts": sum(row["eligibility_yes_no_uncertain"] == "uncertain" for row in output),
        },
        "reviewed_item_ids": [row["item_id"] for row in output],
        "limitations": [
            "This is an AI-agent draft, not either of the two genuine human sheets required by the preregistration.",
            "Eligible OpenToM rows include unblinded constructor self-checks, not independent blinded validation.",
            "No agreement statistic or validity rate may be computed as E1 evidence from this subset.",
            "The remaining 566 rows were not semantically reviewed and must not be treated as negative or positive labels.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(
        """# Annotator B E1 agent draft

This directory contains an **independent AI-agent preannotation draft**, not a
genuine human annotation sheet. It is intended only for the user's later manual
review. It must not open the E1 gate, contribute to human agreement statistics,
or authorize model scoring.

## Inputs and protocol

- FANToM and OpenToM constructor sheets under
  `runs/coling2027_natural_candidate_audit_20261008/`.
- The repository construction protocols and blinded-validation schema.
- No model scores and no other annotator output were read.

The draft preserves item IDs, full original contexts/questions, and original
belief/reality candidates. For eligible OpenToM items it records the exact new
sentence, insertion point, full intervened context, source and generic candidate
texts, evidence/rationale, provenance labels, 1--5 plausibility ratings,
insertion validity, and source/generic matching. Uncertain or invalid items are
excluded rather than repaired silently.

## Coverage and difficult cases

Fourteen of 580 pending rows were reviewed: six FANToM and eight OpenToM. Five
OpenToM rows received candidate drafts; eight rows were excluded and one was
marked uncertain. The remaining 566 rows are explicitly unreviewed.

The FANToM sample repeatedly supplied only the queried lack-of-access meaning
and the factual answer; neighboring reservoir answers often answered a different
question. OpenToM items 173, 216, and 259 exposed narrative/access conflicts and
were excluded or marked uncertain. These are priority cases for human review.
""",
        encoding="utf-8",
    )
    print(json.dumps(summary["coverage"], ensure_ascii=False))


if __name__ == "__main__":
    main()
