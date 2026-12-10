from __future__ import annotations

import json

from scripts.analyze_legacy_candidate_set_translation import row_metrics


def _row(scores: dict[str, float]) -> dict[str, str]:
    return {"stimulus_id": "x", "candidate_logprobs_json": json.dumps(scores)}


def test_hidden_failure_requires_pairwise_pass_and_fullset_fail() -> None:
    metrics = row_metrics(
        _row(
            {
                "queried_belief": 2.0,
                "reality": 1.0,
                "other_agent": 3.0,
                "object_distractor": 0.0,
            }
        )
    )
    assert metrics["query_belief_over_reality"] == 1
    assert metrics["query_belief_fullset_top1"] == 0
    assert metrics["pairwise_preserved_fullset_displaced"] == 1
    assert metrics["query_belief_vulnerability"] == 1.0
    assert metrics["winner_provenance"] == "other_agent"


def test_strict_fullset_correctness_rejects_ties() -> None:
    metrics = row_metrics(
        _row(
            {
                "queried_belief": 2.0,
                "reality": 1.0,
                "other_agent": 2.0,
                "object_distractor": 0.0,
            }
        )
    )
    assert metrics["query_belief_fullset_top1"] == 0
    assert metrics["winner_provenance"] == "tie:queried_belief+other_agent"
