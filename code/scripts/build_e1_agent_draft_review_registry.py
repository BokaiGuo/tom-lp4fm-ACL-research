#!/usr/bin/env python3
"""Merge all E1 AI-agent constructor drafts into a human-review registry.

The output deliberately preserves both drafts for double-annotated items and
never resolves disagreements. It is not a human annotation artifact and cannot
authorize the E1 gate or model scoring.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations"

SOURCES = (
    ("A2", "initial", BASE / "annotator_a2_agent_draft/annotations.csv", "A"),
    ("A2", "shared", BASE / "annotator_a2_agent_draft/round2_annotations.csv", "A"),
    ("A2", "remaining_odd", BASE / "annotator_a2_agent_draft/remaining_odd_annotations.csv", "A"),
    ("B", "initial", BASE / "annotator_b_agent_draft/annotator_b_agent_draft.csv", "B"),
    ("B", "shared", BASE / "annotator_b_agent_draft/round2_annotations.csv", "B"),
    ("B", "remaining_even", BASE / "annotator_b_agent_draft/remaining_even_annotations.csv", "B"),
)

ORIGINALS = (
    ROOT / "runs/coling2027_natural_candidate_audit_20261008/fantom_constructor/candidate_constructor.csv",
    ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv",
)

ADJUDICATION = BASE / "adjudicator_c_agent_draft/adjudication.csv"
PRIORITY_RESOLUTION = BASE / "priority_item_resolution_agent_draft/priority_item_resolutions.csv"

LONG_FIELDS = (
    "construction_id", "dataset", "cluster_id", "annotator", "batch",
    "eligibility_yes_no_uncertain", "ineligibility_reason",
    "queried_belief_candidate", "queried_belief_provenance",
    "queried_belief_plausibility_1to5", "reality_candidate",
    "reality_provenance", "reality_evidence_quote", "reality_plausibility_1to5",
    "other_source_candidate", "other_source_provenance", "other_source_evidence_quote",
    "other_source_plausibility_1to5", "generic_plausible_candidate",
    "generic_candidate_rationale", "generic_plausibility_1to5",
    "all_four_answer_same_question_yes_no_uncertain",
    "all_four_meanings_distinct_yes_no_uncertain", "insertion_sentence",
    "insertion_location", "insertion_preserves_original_question_yes_no_uncertain",
    "exactly_one_queried_belief_answer_yes_no_uncertain",
    "generic_not_source_typed_yes_no_uncertain",
    "source_generic_length_frequency_mention_matched_yes_no_uncertain",
    "comment", "source_file", "genuine_human_annotation", "gate_eligible",
    "model_scoring_authorized",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_a(row: dict[str, str], annotator: str, batch: str, path: Path) -> dict[str, str]:
    return {
        "construction_id": row["construction_id"],
        "dataset": row["dataset"],
        "cluster_id": "",
        "annotator": annotator,
        "batch": batch,
        "eligibility_yes_no_uncertain": row["eligibility_yes_no_uncertain"],
        "ineligibility_reason": row["ineligibility_reason"],
        "queried_belief_candidate": row["queried_belief_candidate"],
        "queried_belief_provenance": row["queried_belief_provenance"],
        "queried_belief_plausibility_1to5": row["queried_belief_plausibility_1to5"],
        "reality_candidate": row["reality_candidate"],
        "reality_provenance": row["reality_provenance"],
        "reality_evidence_quote": row["reality_evidence_quote"],
        "reality_plausibility_1to5": row["reality_plausibility_1to5"],
        "other_source_candidate": row["other_source_candidate"],
        "other_source_provenance": row["other_source_provenance"],
        "other_source_evidence_quote": row["other_source_evidence_quote"],
        "other_source_plausibility_1to5": row["other_source_plausibility_1to5"],
        "generic_plausible_candidate": row["generic_plausible_candidate"],
        "generic_candidate_rationale": row["generic_candidate_rationale"],
        "generic_plausibility_1to5": row["generic_plausibility_1to5"],
        "all_four_answer_same_question_yes_no_uncertain": row["all_four_answer_same_question_yes_no_uncertain"],
        "all_four_meanings_distinct_yes_no_uncertain": row["all_four_meanings_distinct_yes_no_uncertain"],
        "insertion_sentence": row["insertion_sentence"],
        "insertion_location": row["insertion_location"],
        "insertion_preserves_original_question_yes_no_uncertain": row["insertion_preserves_original_question_yes_no_uncertain"],
        "exactly_one_queried_belief_answer_yes_no_uncertain": row["exactly_one_queried_belief_answer_yes_no_uncertain"],
        "generic_not_source_typed_yes_no_uncertain": row["generic_not_source_typed_yes_no_uncertain"],
        "source_generic_length_frequency_mention_matched_yes_no_uncertain": row["source_generic_length_frequency_mention_matched_yes_no_uncertain"],
        "comment": row["comment"],
        "source_file": str(path.relative_to(ROOT)),
        "genuine_human_annotation": "false",
        "gate_eligible": "false",
        "model_scoring_authorized": "false",
    }


def normalize_b(row: dict[str, str], annotator: str, batch: str, path: Path) -> dict[str, str]:
    eligible = row["eligibility_yes_no_uncertain"] == "yes"
    return {
        "construction_id": row["item_id"],
        "dataset": row["dataset"],
        "cluster_id": row["cluster_id"],
        "annotator": annotator,
        "batch": batch,
        "eligibility_yes_no_uncertain": row["eligibility_yes_no_uncertain"],
        "ineligibility_reason": row["ineligibility_reason"],
        "queried_belief_candidate": row["original_queried_belief_candidate"],
        "queried_belief_provenance": row["queried_belief_provenance_label"],
        "queried_belief_plausibility_1to5": row["queried_belief_semantic_plausibility_1to5"],
        "reality_candidate": row["original_reality_candidate"],
        "reality_provenance": row["reality_provenance_label"],
        "reality_evidence_quote": row["reality_evidence_quote"],
        "reality_plausibility_1to5": row["reality_semantic_plausibility_1to5"],
        "other_source_candidate": row["other_source_candidate"],
        "other_source_provenance": row["other_source_provenance"],
        "other_source_evidence_quote": row["other_source_evidence_quote"],
        "other_source_plausibility_1to5": row["other_source_semantic_plausibility_1to5"],
        "generic_plausible_candidate": row["generic_plausible_candidate"],
        "generic_candidate_rationale": row["generic_candidate_rationale"],
        "generic_plausibility_1to5": row["generic_semantic_plausibility_1to5"],
        "all_four_answer_same_question_yes_no_uncertain": row["all_candidates_answer_form_compatible_yes_no_uncertain"],
        "all_four_meanings_distinct_yes_no_uncertain": "yes" if eligible else "",
        "insertion_sentence": row["other_source_intervention_sentence"],
        "insertion_location": row["intervention_insertion_location"],
        "insertion_preserves_original_question_yes_no_uncertain": row["insertion_preserves_original_question_yes_no_uncertain"],
        "exactly_one_queried_belief_answer_yes_no_uncertain": row["exactly_one_queried_belief_answer_yes_no_uncertain"],
        "generic_not_source_typed_yes_no_uncertain": row["generic_is_plausible_but_not_source_typed_yes_no_uncertain"],
        "source_generic_length_frequency_mention_matched_yes_no_uncertain": row["source_generic_length_frequency_mention_matched_yes_no_uncertain"],
        "comment": row["annotation_reason"],
        "source_file": str(path.relative_to(ROOT)),
        "genuine_human_annotation": "false",
        "gate_eligible": "false",
        "model_scoring_authorized": "false",
    }


def write_csv(path: Path, rows: list[dict[str, str]], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    original_rows = [row for path in ORIGINALS for row in read_csv(path)]
    original_ids = {row["construction_id"] for row in original_rows}
    if len(original_rows) != 580 or len(original_ids) != 580:
        raise ValueError("expected 580 unique source constructor rows")

    long_rows: list[dict[str, str]] = []
    for annotator, batch, path, schema in SOURCES:
        for row in read_csv(path):
            normalized = normalize_a(row, annotator, batch, path) if schema == "A" else normalize_b(row, annotator, batch, path)
            if normalized["eligibility_yes_no_uncertain"] not in {"yes", "no", "uncertain"}:
                raise ValueError(f"invalid eligibility: {normalized['construction_id']}")
            if not (normalized["ineligibility_reason"] or normalized["comment"]):
                raise ValueError(f"missing rationale: {normalized['construction_id']}")
            if normalized["eligibility_yes_no_uncertain"] == "yes":
                required = (
                    "queried_belief_candidate", "reality_candidate", "reality_evidence_quote",
                    "other_source_candidate", "other_source_provenance", "other_source_evidence_quote",
                    "generic_plausible_candidate", "generic_candidate_rationale",
                    "queried_belief_plausibility_1to5", "reality_plausibility_1to5",
                    "other_source_plausibility_1to5", "generic_plausibility_1to5",
                    "all_four_answer_same_question_yes_no_uncertain",
                    "all_four_meanings_distinct_yes_no_uncertain",
                    "insertion_preserves_original_question_yes_no_uncertain",
                    "exactly_one_queried_belief_answer_yes_no_uncertain",
                    "generic_not_source_typed_yes_no_uncertain",
                    "source_generic_length_frequency_mention_matched_yes_no_uncertain",
                )
                missing = [field for field in required if not normalized[field].strip()]
                if missing:
                    raise ValueError(f"{normalized['construction_id']} missing {missing}")
                candidates = [normalized[field].strip().casefold() for field in (
                    "queried_belief_candidate", "reality_candidate",
                    "other_source_candidate", "generic_plausible_candidate",
                )]
                if len(set(candidates)) != 4:
                    raise ValueError(f"non-distinct candidates: {normalized['construction_id']}")
            long_rows.append(normalized)

    by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in long_rows:
        by_id[row["construction_id"]].append(row)
    if set(by_id) != original_ids:
        raise ValueError("draft coverage does not exactly match original constructor pool")
    counts = Counter(len(rows) for rows in by_id.values())
    if counts != Counter({1: 559, 2: 21}):
        raise ValueError(f"unexpected per-item draft multiplicity: {counts}")

    source_by_id = {row["construction_id"]: row for row in original_rows}
    adjudications = {
        row["construction_id"]: row for row in read_csv(ADJUDICATION)
    } if ADJUDICATION.exists() else {}
    if adjudications and len(adjudications) != 11:
        raise ValueError("expected exactly 11 third-agent adjudications")
    priority_resolutions = {
        row["construction_id"]: row for row in read_csv(PRIORITY_RESOLUTION)
    } if PRIORITY_RESOLUTION.exists() else {}
    if priority_resolutions and len(priority_resolutions) != 4:
        raise ValueError("expected exactly four priority-item resolutions")
    registry_fields = (
        "construction_id", "dataset", "cluster_id", "n_agent_drafts",
        "annotator_a2_label", "annotator_b_label", "agent_labels_agree_yes_no_na",
        "third_agent_adjudication_label", "third_agent_supported_position",
        "third_agent_required_revision", "third_agent_adjudication_status",
        "priority_resolution_label", "priority_resolution_action",
        "priority_resolution_reason", "priority_resolution_required_human_check",
        "priority_resolution_status",
        "human_final_label", "human_review_status", "priority_reason",
        "genuine_human_annotation", "gate_eligible", "model_scoring_authorized",
    )
    registry = []
    for item_id in sorted(original_ids, key=lambda value: (value.split("-")[0], int(value.split("-")[-1]))):
        drafts = by_id[item_id]
        labels = {row["annotator"]: row["eligibility_yes_no_uncertain"] for row in drafts}
        agreement = "na"
        priority = "single_agent_draft_requires_human_review"
        if len(drafts) == 2:
            agreement = "yes" if len(set(labels.values())) == 1 else "no"
            priority = "double_draft_agreement" if agreement == "yes" else "double_draft_disagreement_priority"
        source = source_by_id[item_id]
        adjudication = adjudications.get(item_id, {})
        resolution = priority_resolutions.get(item_id, {})
        registry.append({
            "construction_id": item_id,
            "dataset": source["dataset"],
            "cluster_id": source["cluster_id"],
            "n_agent_drafts": str(len(drafts)),
            "annotator_a2_label": labels.get("A2", ""),
            "annotator_b_label": labels.get("B", ""),
            "agent_labels_agree_yes_no_na": agreement,
            "third_agent_adjudication_label": adjudication.get("adjudicated_label", ""),
            "third_agent_supported_position": adjudication.get("supported_position", ""),
            "third_agent_required_revision": adjudication.get("required_revision", ""),
            "third_agent_adjudication_status": "ai_draft_complete" if adjudication else "not_applicable",
            "priority_resolution_label": resolution.get("resolution_label", ""),
            "priority_resolution_action": resolution.get("resolution_action", ""),
            "priority_resolution_reason": resolution.get("resolution_reason", ""),
            "priority_resolution_required_human_check": resolution.get("required_human_check", ""),
            "priority_resolution_status": "ai_draft_complete" if resolution else "not_applicable",
            "human_final_label": "",
            "human_review_status": "pending",
            "priority_reason": priority,
            "genuine_human_annotation": "false",
            "gate_eligible": "false",
            "model_scoring_authorized": "false",
        })

    long_rows.sort(key=lambda row: (row["construction_id"].split("-")[0], int(row["construction_id"].split("-")[-1]), row["annotator"]))
    disagreement_ids = {
        row["construction_id"] for row in registry
        if row["agent_labels_agree_yes_no_na"] == "no"
    }
    if adjudications and set(adjudications) != disagreement_ids:
        raise ValueError("third-agent adjudications do not exactly match draft disagreements")
    expected_priority_ids = {
        "FAN-CAND-121", "FAN-CAND-006", "OTM-CAND-007", "OTM-CAND-008"
    }
    if priority_resolutions and set(priority_resolutions) != expected_priority_ids:
        raise ValueError("priority-item resolution membership mismatch")
    write_csv(BASE / "all_agent_draft_annotations_long.csv", long_rows, LONG_FIELDS)
    write_csv(BASE / "all_item_human_review_registry.csv", registry, registry_fields)

    double = [row for row in registry if row["n_agent_drafts"] == "2"]
    summary = {
        "artifact_role": "complete AI-agent constructor-draft registry for human review",
        "genuine_human_annotation": False,
        "gate_eligible": False,
        "model_scoring_authorized": False,
        "source_constructor_rows": len(original_rows),
        "unique_items_covered": len(by_id),
        "uncovered_items": len(original_ids - set(by_id)),
        "long_form_draft_rows": len(long_rows),
        "single_draft_items": counts[1],
        "double_draft_items": counts[2],
        "double_draft_agreements": sum(row["agent_labels_agree_yes_no_na"] == "yes" for row in double),
        "double_draft_disagreements": sum(row["agent_labels_agree_yes_no_na"] == "no" for row in double),
        "third_agent_adjudications": len(adjudications),
        "third_agent_adjudication_label_counts": dict(Counter(
            row["adjudicated_label"] for row in adjudications.values()
        )),
        "priority_item_resolutions": len(priority_resolutions),
        "priority_resolution_label_counts": dict(Counter(
            row["resolution_label"] for row in priority_resolutions.values()
        )),
        "draft_label_counts": dict(Counter(row["eligibility_yes_no_uncertain"] for row in long_rows)),
        "human_review_status": "pending_for_all_580_items",
        "next_valid_step": "Human-review and freeze constructor decisions; only then create randomized blinded validation sheets.",
    }
    (BASE / "all_annotation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
