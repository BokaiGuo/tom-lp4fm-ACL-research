from __future__ import annotations

import json

import torch

from scripts.build_generic_distractor_manifest import (
    CONDITIONS,
    FAMILIES,
    SURFACES,
    audit,
    build_rows,
)
from scripts.run_generic_distractor_control import ROLES, extract_candidate_scores
from scripts.analyze_generic_distractor_control import (
    leave_one_world_out,
    metrics_from_totals,
    world_condition_stats,
)
from scripts.build_generic_distractor_verdict import cross_model_decision


class TwoTokenTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = text.strip().split()
        return list(range(len(words)))


def test_manifest_factorial_and_audit() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    report = audit(rows, set())
    assert report["complete"]
    assert len(rows) == 120 * len(CONDITIONS) * 4 * len(SURFACES)
    assert {row["template_family"] for row in rows} == set(FAMILIES)


def test_conditions_preserve_candidate_strings_and_rival_distance() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    block = [
        row for row in rows
        if row["world_id"] == "gd-1-00"
        and row["lexical_rotation_id"] == 0
        and row["surface_realization"] == "plain"
    ]
    assert {row["provenance_condition"] for row in block} == set(CONDITIONS)
    assert len({row["candidate_answers_json"] for row in block}) == 1
    assert len({row["rival_distance_to_question_tokens_json"] for row in block}) == 1
    assert all(set(json.loads(row["candidate_mention_counts_json"]).values()) == {2} for row in block)


def test_prior_signature_overlap_blocks_manifest() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    report = audit(rows, {rows[0]["world_state_signature"]})
    assert not report["complete"]
    assert report["prior_signature_overlap"] == 1


def test_complete_sequence_scoring_uses_exactly_two_causal_positions() -> None:
    answer_ids = [{role: [2 * index, 2 * index + 1] for index, role in enumerate(ROLES)}]
    logits = torch.zeros((len(ROLES), 3, 16), dtype=torch.float32)
    for index, role in enumerate(ROLES):
        first, second = answer_ids[0][role]
        logits[index, 0, first] = float(index + 1)
        logits[index, 1, second] = float(index + 1)
        logits[index, 2, 15] = 100.0  # must be ignored: predicts after the answer
    scored = extract_candidate_scores(logits, answer_ids)
    scores, pieces = scored[0]
    assert len(scored) == 1
    assert all(len(pieces[role]) == 2 for role in ROLES)
    assert max(scores, key=scores.get) == ROLES[-1]


def _analysis_record(world: str, condition: str, focal: bool) -> dict[str, object]:
    return {
        "world_id": world,
        "template_family": "narrative",
        "surface_realization": "plain",
        "candidate_set": "set-a",
        "condition": condition,
        "focal_winner": focal,
        "binary_correct": True,
        "focal_winner_and_binary_correct": focal,
        "hidden_failure_joint": focal,
        "four_way_correct": not focal,
        "focal_minus_belief_margin": 1.0 if focal else -1.0,
    }


def test_analysis_recovers_paired_source_capture_contrast() -> None:
    rows = []
    for world in ("w1", "w2", "w3"):
        rows.extend(
            [
                _analysis_record(world, "other_agent", True),
                _analysis_record(world, "irrelevant_object", False),
                _analysis_record(world, "generic_mention", False),
            ]
        )
    stats = world_condition_stats(rows)
    totals = sum(
        (
            torch.tensor(
                [[stats[w][c][f] for f in (
                    "n", "focal_winner", "binary_correct",
                    "focal_winner_and_binary_correct", "hidden_failure_joint",
                    "four_way_correct", "focal_minus_belief_margin_sum",
                )] for c in ("other_agent", "irrelevant_object", "generic_mention")],
                dtype=torch.float64,
            )
            for w in stats
        )
    ).numpy()
    result = metrics_from_totals(totals)
    assert result["other_agent_minus_generic_focal_winner"] == 1.0
    assert result["other_agent_minus_object_focal_winner"] == 1.0
    assert result["other_agent.hidden_failure_given_binary_correct"] == 1.0
    loo = leave_one_world_out(rows)
    assert len(loo) == 3
    assert all(item["estimate"] == 1.0 for item in loo)


def test_cross_model_decision_does_not_rescue_failed_portability() -> None:
    assert cross_model_decision([True, True]) == (
        "portable_source_specific_capture_supported",
        True,
    )
    assert cross_model_decision([True, False]) == (
        "source_specific_capture_model_conditional",
        False,
    )
    assert cross_model_decision([False, False]) == (
        "general_pairwise_top1_blind_spot_only",
        False,
    )
