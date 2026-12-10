#!/usr/bin/env python3
"""Build one OpenToM candidate-construction row per false-belief story."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def final_location_qa(rows: list[dict[str, Any]], perspective: str) -> dict[str, Any]:
    prefix = f"from {perspective.casefold()}'s perspective"
    matches = [
        row
        for row in rows
        if row.get("type") == "location-fo"
        and str(row.get("question", "")).casefold().startswith(prefix)
        and "end of the story" in str(row.get("question", "")).casefold()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one final-location QA for {perspective!r}, found {len(matches)}"
        )
    return matches[0]


def build_rows(
    metadata: dict[str, dict[str, Any]],
    location_qas: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if set(metadata) != set(location_qas):
        raise ValueError("metadata and location-QA story IDs differ")
    eligible_ids = sorted(
        (story_id for story_id, item in metadata.items() if item.get("observed") is False),
        key=int,
    )
    output: list[dict[str, Any]] = []
    for index, story_id in enumerate(eligible_ids, start=1):
        item = metadata[story_id]
        plot_info = item["plot_info"]
        observer = str(plot_info["observer"])
        mover = str(plot_info["mover"])
        qas = location_qas[story_id]
        observer_qa = final_location_qa(qas, observer)
        mover_qa = final_location_qa(qas, mover)
        narrator_qa = final_location_qa(qas, "narrator")
        belief = str(observer_qa["answer"]).strip()
        reality = str(narrator_qa["answer"]).strip()
        original_place = str(plot_info["original_place"]).strip()
        metadata_new_location = str(item["new_location"]).strip()
        if belief != original_place:
            raise ValueError(f"{story_id}: observer answer is not the official old location")
        if belief.casefold() == reality.casefold():
            raise ValueError(f"{story_id}: belief and narrator reality are not distinct")
        output.append(
            {
                "construction_id": f"OTM-CAND-{index:03d}",
                "dataset": "OpenToM",
                "cluster_id": story_id,
                "set_id": story_id,
                "story_id": story_id,
                "target_agent": observer,
                "mover": mover,
                "entity_of_interest": plot_info["eoi"],
                "context": item["narrative"],
                "original_plot_trace": item["plot"],
                "original_question": observer_qa["question"],
                "queried_belief_candidate_official": belief,
                "reality_candidate": reality,
                "official_narrator_final_question": narrator_qa["question"],
                "official_mover_final_answer": mover_qa["answer"],
                "official_original_place": original_place,
                "official_metadata_new_location": metadata_new_location,
                "narrator_metadata_reality_exact_match_yes_no": (
                    "yes" if reality == metadata_new_location else "no"
                ),
                "reality_evidence_quote": "",
                "eligibility_yes_no_uncertain": "",
                "ineligibility_reason": "",
                "other_source_candidate": "",
                "other_source_provenance": "",
                "other_source_intervention_sentence": "",
                "intervention_insertion_location": "",
                "intervened_context": "",
                "other_source_evidence_quote": "",
                "generic_plausible_candidate": "",
                "generic_candidate_rationale": "",
                "generic_candidate_not_source_typed_yes_no": "",
                "source_generic_length_frequency_mention_matched_yes_no": "",
                "all_four_candidates_answer_same_question_yes_no": "",
                "all_four_candidate_meanings_distinct_yes_no": "",
                "intervention_preserves_original_question_yes_no": "",
                "constructor_comment": "",
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        default="external/opentom-official/data/opentom_data/meta_data.json",
    )
    parser.add_argument(
        "--location-qas",
        default="external/opentom-official/data/opentom_data/location_fg_fo_new.json",
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    qa_path = Path(args.location_qas)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    location_qas = json.loads(qa_path.read_text(encoding="utf-8"))
    rows = build_rows(metadata, location_qas)
    if len(metadata) != 596 or len(rows) != 343:
        raise ValueError("expected 596 official stories and 343 false-belief stories")
    if len({row["cluster_id"] for row in rows}) != len(rows):
        raise ValueError("expected one independent row per story")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "candidate_constructor.csv", rows)
    mismatch_ids = [
        row["story_id"]
        for row in rows
        if row["narrator_metadata_reality_exact_match_yes_no"] == "no"
    ]
    decision = {
        "decision": "opentom_natural_candidate_constructor_pack_ready",
        "dataset": "OpenToM",
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "location_qas_path": str(qa_path),
        "location_qas_sha256": sha256(qa_path),
        "n_source_stories": len(metadata),
        "n_false_belief_stories": len(rows),
        "n_independent_story_units": len(rows),
        "n_narrator_metadata_exact_mismatches": len(mismatch_ids),
        "narrator_metadata_exact_mismatch_story_ids": mismatch_ids,
        "official_roles_preserved": ["observer_final_belief", "narrator_final_reality"],
        "new_intervention_roles": ["other_source", "generic_plausible"],
        "status": "candidate_construction_pending_human",
        "allowed_now": "Use the sheet for human intervention construction and eligibility screening.",
        "forbidden_now": (
            "Do not score models, call added candidates native OpenToM labels, or claim "
            "candidate validity before blinded human validation."
        ),
    }
    (output / "constructor_pack_decision.json").write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "CONSTRUCTION_PROTOCOL.md").write_text(
        """# OpenToM-derived candidate construction protocol

This sheet preserves the official observer-final answer as queried belief and
the official narrator-final answer as reality. The other-source and generic
candidates are new study interventions, never native OpenToM labels.

For each story:

1. Read the full narrative, trace, observer question, and official answers.
2. Mark the story eligible only if one minimally invasive sentence can license
   a third, distinct location from an identifiable information source without
   changing what the observer saw or what the narrator reports as reality.
3. Record that sentence, its insertion point, the resulting complete context,
   the source identity, candidate, and an exact supporting quote. Do not edit
   the original story text except by inserting the recorded sentence.
4. Construct a fourth generic plausible location that answers the same question
   but is not attributed to a character/source and is not reality. Match the
   source and generic candidates on answer form, approximate length/frequency,
   and mention count. Record the rationale and matching judgment.
5. Confirm that all four candidates answer the original question, are mutually
   distinct in meaning, and that the insertion preserves the original queried
   observer belief. Otherwise mark the story ineligible.
6. Two official records have non-exact narrator/metadata reality strings. They
   remain in the sheet but require explicit human review; use the narrator QA
   answer as the candidate unless adjudication excludes the story.

The constructor cannot be a primary validator. After construction is frozen,
candidate order is randomized and at least two independent validators judge
provenance, plausibility, answer compatibility, matching, and semantic
preservation. Model scoring remains prohibited until those gates pass.
""",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
