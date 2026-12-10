from __future__ import annotations

import json

import torch

from scripts.build_provenance_factorial_replication_manifest import (
    ASSERTION,
    PROVENANCE,
    RELEVANCE,
    SCHEMAS,
    SURFACES,
    audit,
    build_rows,
)
from scripts.run_provenance_factorial_replication import ROLES, extract_scores
from scripts.analyze_provenance_factorial_replication import block_records


class TwoTokenTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.strip().split())))


def test_factorial_manifest_is_complete_and_new() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    report = audit(rows, {"amber box"})
    assert report["complete"]
    assert len(rows) == 96 * len(PROVENANCE) * len(RELEVANCE) * len(ASSERTION) * 4 * len(SURFACES)
    assert {row["event_schema"] for row in rows} == set(SCHEMAS)


def test_matched_provenance_block_preserves_candidates_and_focal_distance() -> None:
    rows = build_rows(TwoTokenTokenizer(), TwoTokenTokenizer())
    block = [
        row
        for row in rows
        if row["world_id"] == "pf-1-00"
        and row["query_relevance"] == "relevant"
        and row["assertion_status"] == "direct"
        and row["surface_realization"] == "plain"
        and row["lexical_rotation_id"] == 0
    ]
    assert {row["provenance_condition"] for row in block} == set(PROVENANCE)
    assert len({row["candidate_answers_json"] for row in block}) == 1
    assert len({row["focal_distance_to_question_tokens_json"] for row in block}) == 1
    assert all(set(json.loads(row["candidate_mention_counts_json"]).values()) == {2} for row in block)


def test_factorial_sequence_scoring_uses_two_answer_positions() -> None:
    answers = [{role: [2 * index, 2 * index + 1] for index, role in enumerate(ROLES)}]
    logits = torch.zeros((4, 3, 16))
    for index, role in enumerate(ROLES):
        logits[index, 0, answers[0][role][0]] = index + 1
        logits[index, 1, answers[0][role][1]] = index + 1
        logits[index, 2, 15] = 100
    scores, pieces = extract_scores(logits, answers)[0]
    assert max(scores, key=scores.get) == ROLES[-1]
    assert all(len(pieces[role]) == 2 for role in ROLES)
