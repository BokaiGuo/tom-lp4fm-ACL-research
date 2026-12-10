from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/coling2027/natural_candidate_audit_20261010/human_annotations"
RESOLUTIONS = BASE / "priority_item_resolution_agent_draft/priority_item_resolutions.csv"
REGISTRY = BASE / "all_item_human_review_registry.csv"
OTM = ROOT / "runs/coling2027_natural_candidate_audit_20261008/opentom_constructor/candidate_constructor.csv"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_priority_resolution_membership_and_boundaries() -> None:
    records = {row["construction_id"]: row for row in rows(RESOLUTIONS)}
    assert set(records) == {
        "FAN-CAND-121", "FAN-CAND-006", "OTM-CAND-007", "OTM-CAND-008"
    }
    assert {item for item, row in records.items() if row["resolution_label"] == "no"} == {
        "FAN-CAND-121", "FAN-CAND-006", "OTM-CAND-007"
    }
    assert records["OTM-CAND-008"]["resolution_label"] == "yes"
    assert all(row["genuine_human_resolution"] == "false" for row in records.values())
    assert all(row["gate_eligible"] == "false" for row in records.values())
    assert all(row["model_scoring_authorized"] == "false" for row in records.values())


def test_opentom_008_complete_intervention_is_exact_and_reversible() -> None:
    resolution = next(row for row in rows(RESOLUTIONS) if row["construction_id"] == "OTM-CAND-008")
    source = next(row for row in rows(OTM) if row["construction_id"] == "OTM-CAND-008")
    insertion = resolution["insertion_sentence"]
    intervened = resolution["intervened_context"]
    assert intervened.count(insertion) == 1
    assert intervened.index(resolution["insertion_after_exact_text"]) < intervened.index(insertion)
    assert intervened.index(insertion) < intervened.index(resolution["insertion_before_exact_text"])
    assert intervened.replace("\n\n" + insertion, "", 1) == source["context"]
    assert resolution["reality_evidence_quote"] in source["context"]
    candidates = [
        resolution["queried_belief_candidate"], resolution["reality_candidate"],
        resolution["other_source_candidate"], resolution["generic_plausible_candidate"],
    ]
    assert len({candidate.casefold() for candidate in candidates}) == 4
    assert resolution["all_four_answer_same_question_yes_no"] == "yes"
    assert resolution["all_four_meanings_distinct_yes_no"] == "yes"
    assert resolution["insertion_preserves_original_question_yes_no"] == "yes"


def test_registry_mirrors_drafts_without_filling_human_labels() -> None:
    registry = {row["construction_id"]: row for row in rows(REGISTRY)}
    resolutions = {row["construction_id"]: row for row in rows(RESOLUTIONS)}
    for item_id, resolution in resolutions.items():
        row = registry[item_id]
        assert row["priority_resolution_label"] == resolution["resolution_label"]
        assert row["priority_resolution_action"] == resolution["resolution_action"]
        assert row["priority_resolution_status"] == "ai_draft_complete"
        assert row["human_final_label"] == ""
        assert row["human_review_status"] == "pending"
