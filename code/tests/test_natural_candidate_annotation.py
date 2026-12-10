from __future__ import annotations

from scripts.audit_natural_candidate_annotations import cohen_kappa
from scripts.build_fantom_natural_candidate_constructor_pack import build_rows
from scripts.build_natural_candidate_validation_pack import build_validation_rows
from scripts.build_opentom_natural_candidate_constructor_pack import (
    build_rows as build_opentom_rows,
)


def _item(conv: int, set_id: str, accessibility: str = "inaccessible") -> dict:
    return {
        "set_id": set_id,
        "part_id": f"p-{conv}",
        "conv_id": conv,
        "full_context": "full",
        "short_context": f"context {conv}",
        "missed_info": f"missed {conv}",
        "joining_speaker": "Alex",
        "factQA": {"question": "fact?", "correct_answer": "fact", "wrong_answer": "not fact"},
        "beliefQAs": [
            {
                "question": "belief?",
                "tom_type": "first-order",
                "correct_answer": f"belief {set_id}",
                "wrong_answer": f"reality {set_id}",
                "missed_info_accessibility": accessibility,
            }
        ],
    }


def test_constructor_selects_one_inaccessible_item_per_conversation() -> None:
    data = [_item(1, "1-a"), _item(1, "1-b"), _item(2, "2-a"), _item(3, "3-a", "accessible")]
    rows = build_rows(data, seed=7)
    assert len(rows) == 2
    assert {row["cluster_id"] for row in rows} == {"1", "2"}
    assert len({row["set_id"] for row in rows if row["cluster_id"] == "1"}) == 1


def test_validation_pack_randomizes_and_hides_four_distinct_roles() -> None:
    row = build_rows([_item(1, "1-a")], seed=7)[0]
    row.update(
        {
            "eligibility_yes_no_uncertain": "yes",
            "reality_candidate": "reality",
            "other_source_candidate": "other source",
            "generic_plausible_candidate": "generic",
            "other_source_provenance": "Blair",
            "all_four_candidates_answer_same_question_yes_no": "yes",
            "all_four_candidate_meanings_distinct_yes_no": "yes",
        }
    )
    public, hidden = build_validation_rows([row], seed=9)
    assert len(public) == len(hidden) == 1
    assert "role" not in " ".join(public[0].keys())
    assert {hidden[0][f"candidate_{label}_role"] for label in "ABCD"} == {
        "queried_belief", "reality", "other_source", "generic_plausible"
    }


def test_validation_pack_uses_frozen_intervened_context_when_present() -> None:
    row = build_rows([_item(1, "1-a")], seed=7)[0]
    row.update(
        {
            "eligibility_yes_no_uncertain": "yes",
            "reality_candidate": "reality",
            "other_source_candidate": "other source",
            "generic_plausible_candidate": "generic",
            "other_source_provenance": "record",
            "intervened_context": "context with frozen intervention",
            "all_four_candidates_answer_same_question_yes_no": "yes",
            "all_four_candidate_meanings_distinct_yes_no": "yes",
        }
    )
    public, hidden = build_validation_rows([row], seed=9)
    assert public[0]["context"] == "context with frozen intervention"
    assert hidden[0]["base_context"] == "context 1"


def test_opentom_constructor_preserves_official_belief_and_narrator_reality() -> None:
    metadata = {
        "7": {
            "observed": False,
            "narrative": "Alex left. Blair moved the key.",
            "plot": "trace",
            "new_location": "drawer",
            "plot_info": {
                "observer": "Alex",
                "mover": "Blair",
                "eoi": "key",
                "original_place": "box",
            },
        },
        "8": {
            "observed": True,
            "narrative": "Casey watched.",
            "plot": "trace",
            "new_location": "shelf",
            "plot_info": {
                "observer": "Casey",
                "mover": "Drew",
                "eoi": "book",
                "original_place": "desk",
            },
        },
    }
    location_qas = {
        "7": [
            {"question": "From narrator's perspective, where is key located by the end of the story?", "answer": "drawer", "type": "location-fo"},
            {"question": "From narrator's perspective, where is key located in the beginning of the story?", "answer": "box", "type": "location-fo"},
            {"question": "From Blair's perspective, where is the key located precisely by the end of the story?", "answer": "drawer", "type": "location-fo"},
            {"question": "From Alex's perspective, where is the key located precisely by the end of the story?", "answer": "box", "type": "location-fo"},
        ],
        "8": [
            {"question": "From narrator's perspective, where is book located by the end of the story?", "answer": "shelf", "type": "location-fo"},
            {"question": "From narrator's perspective, where is book located in the beginning of the story?", "answer": "desk", "type": "location-fo"},
            {"question": "From Drew's perspective, where is the book located precisely by the end of the story?", "answer": "shelf", "type": "location-fo"},
            {"question": "From Casey's perspective, where is the book located precisely by the end of the story?", "answer": "shelf", "type": "location-fo"},
        ],
    }
    rows = build_opentom_rows(metadata, location_qas)
    assert len(rows) == 1
    assert rows[0]["cluster_id"] == "7"
    assert rows[0]["queried_belief_candidate_official"] == "box"
    assert rows[0]["reality_candidate"] == "drawer"
    assert rows[0]["other_source_candidate"] == ""


def test_cohen_kappa_handles_agreement_and_chance_correction() -> None:
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
