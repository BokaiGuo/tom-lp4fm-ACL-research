from __future__ import annotations

import pytest

from scripts.map_option_free_generations import map_exact, map_rows, normalize_answer


def _candidate() -> dict[str, str]:
    return {
        "item_id": "x1",
        "dataset": "OpenToM",
        "context": "context",
        "question": "where?",
        "queried_belief": "The Basket",
        "reality": "top shelf",
        "other_source": "glass cabinet",
        "generic_plausible": "side drawer",
        "queried_belief_aliases_json": '["basket"]',
        "reality_aliases_json": "[]",
        "other_source_aliases_json": "[]",
        "generic_plausible_aliases_json": "[]",
    }


def test_normalizer_applies_only_frozen_surface_operations() -> None:
    assert normalize_answer('  “TOP   Shelf.”  ') == "top shelf"
    assert normalize_answer("The Basket") == "the basket"
    assert normalize_answer("basket") != normalize_answer("the basket")


def test_exact_mapping_uses_frozen_aliases_and_leaves_novel_text_unresolved() -> None:
    assert map_exact("`basket!`", _candidate()) == (
        "queried_belief",
        "normalized_exact",
    )
    assert map_exact("probably the top shelf", _candidate()) == (
        "unresolved",
        "requires_blind_human",
    )


def test_mapping_rejects_alias_collisions_across_roles() -> None:
    candidate = _candidate()
    candidate["reality_aliases_json"] = '["basket"]'
    with pytest.raises(ValueError, match="multiple roles"):
        map_exact("basket", candidate)


def test_unresolved_pack_excludes_audit_scores() -> None:
    generations = [
        {
            "generation_id": "model::OpenToM::x1::sample_1",
            "item_id": "x1",
            "dataset": "OpenToM",
            "model_id": "model",
            "cluster_id": "story",
            "decoding_id": "sample_1",
            "generation_text": "somewhere else",
        }
    ]
    mapped, unresolved = map_rows(generations, [_candidate()])
    assert mapped[0]["generation_role"] == "unresolved"
    assert len(unresolved) == 1
    assert unresolved[0]["generation_id"] == generations[0]["generation_id"]
    assert unresolved[0]["decoding_id"] == "sample_1"
    assert not any("score" in field or "audit" in field for field in unresolved[0])


def test_candidate_lookup_is_dataset_scoped() -> None:
    first = _candidate()
    second = dict(first)
    second["dataset"] = "FANToM"
    second["queried_belief"] = "green room"
    generations = [{
        "generation_id": "m::FANToM::x1::greedy",
        "item_id": "x1", "dataset": "FANToM", "model_id": "m",
        "cluster_id": "c", "decoding_id": "greedy",
        "generation_text": "green room",
    }]
    mapped, unresolved = map_rows(generations, [first, second])
    assert not unresolved
    assert mapped[0]["generation_role"] == "queried_belief"
