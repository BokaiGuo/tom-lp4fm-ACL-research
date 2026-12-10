from __future__ import annotations

import json

import torch

from scripts.analyze_synthetic_rewrite_factorial import (
    composition_by_world,
    holm_adjust,
    language_effects,
    rewrite_instability_by_world,
)
from scripts.build_synthetic_rewrite_factorial_manifest import (
    LEXICAL_PACKS,
    ORDERS,
    PROVENANCE,
    REFERENCES,
    SCHEMAS,
    audit,
    build_rows,
)
from scripts.run_synthetic_rewrite_factorial import ROLES, extract_scores


class TwoTokenTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.strip().split())))


def test_manifest_has_144_independent_worlds_and_6912_rows() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    report = audit(rows, {"amber box"})
    assert report["complete"]
    assert len(rows) == 144 * len(PROVENANCE) * len(ORDERS) * len(REFERENCES) * 4
    assert {row["event_schema"] for row in rows} == set(SCHEMAS)
    assert len({row["lexical_pack_id"] for row in rows}) == sum(map(len, LEXICAL_PACKS.values()))


def test_rewrite_block_preserves_candidates_mentions_and_question_distances() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    block = [
        row for row in rows
        if row["world_id"] == "srf-1-p1-00"
        and row["provenance_condition"] == "other_agent"
        and row["lexical_rotation_id"] == 0
    ]
    assert len(block) == 4
    assert len({row["candidate_answers_json"] for row in block}) == 1
    assert len({row["candidate_distance_to_question_tokens_json"] for row in block}) == 1
    assert all(set(json.loads(row["candidate_mention_counts_json"]).values()) == {2} for row in block)
    for reference in REFERENCES:
        selected = [row for row in block if row["reference_form"] == reference]
        assert len({(row["target_name_surface_count"], row["controlled_pronoun_surface_count"]) for row in selected}) == 1


def test_event_first_is_actually_event_initial_and_pronoun_keeps_first_antecedent() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    event = next(row for row in rows if row["world_id"] == "srf-1-p1-00" and row["provenance_condition"] == "generic" and row["description_order"] == "event_first" and row["reference_form"] == "controlled_pronoun" and row["lexical_rotation_id"] == 0)
    assert event["prompt"].index("redirected") < event["prompt"].index("pickup message")
    assert event["target_name_surface_count"] == 2  # antecedent plus question
    assert event["controlled_pronoun_surface_count"] == 2


def test_sequence_scoring_uses_both_answer_tokens() -> None:
    answers = [{role: [2 * index, 2 * index + 1] for index, role in enumerate(ROLES)}]
    logits = torch.zeros((4, 3, 16))
    for index, role in enumerate(ROLES):
        logits[index, 0, answers[0][role][0]] = index + 1
        logits[index, 1, answers[0][role][1]] = index + 1
        logits[index, 2, 15] = 100
    scores, pieces = extract_scores(logits, answers)[0]
    assert max(scores, key=scores.get) == ROLES[-1]
    assert all(len(pieces[role]) == 2 for role in ROLES)


def test_analysis_recovers_language_effects_and_zero_additive_residual() -> None:
    records = []
    for world_index in range(8):
        for provenance in PROVENANCE:
            for order in ORDERS:
                for reference in REFERENCES:
                    for rotation in range(4):
                        v = (1.0 if order == "event_first" else 0.0) + (-0.5 if reference == "controlled_pronoun" else 0.0)
                        records.append({
                            "world_id": f"w{world_index}",
                            "event_schema": "schema",
                            "lexical_pack_id": "pack",
                            "provenance": provenance,
                            "order": order,
                            "reference": reference,
                            "rotation": str(rotation),
                            "vulnerability": v,
                        })
    effects, _ = language_effects(records, seed=1, resamples=1000)
    assert effects["event_first_minus_belief_first"]["estimate"] == 1.0
    assert effects["controlled_pronoun_minus_explicit_name"]["estimate"] == -0.5
    assert set(composition_by_world(records).values()) == {0.0}
    assert set(rewrite_instability_by_world(records).values()) == {1.5}


def test_holm_adjustment_is_monotone_and_bounded() -> None:
    adjusted = holm_adjust({"a": 0.01, "b": 0.04})
    assert adjusted == {"a": 0.02, "b": 0.04}
