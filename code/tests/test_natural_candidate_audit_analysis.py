from __future__ import annotations

import json

import pytest

from scripts.analyze_natural_candidate_audit import item_records, paired_model_comparison


def scored_rows(item: str, belief: float, reality: float, other: float, generic: float) -> list[dict[str, str]]:
    scores = {"queried_belief": belief, "reality": reality, "other_source": other, "generic_plausible": generic}
    output = []
    for interface, roles in {
        "pairwise": ("queried_belief", "reality"),
        "provenance_augmented": ("queried_belief", "reality", "other_source"),
        "generic_augmented": ("queried_belief", "reality", "generic_plausible"),
        "full_audit": tuple(scores),
    }.items():
        subset = {role: scores[role] for role in roles}
        output.append({
            "dataset": "OpenToM", "item_id": item, "cluster_id": item, "interface": interface,
            "primary_sequence_logprobs_json": json.dumps(subset),
            "mean_token_logprobs_json": json.dumps(subset),
            "contextual_calibrated_logprobs_json": json.dumps(subset),
        })
    return output


def test_item_record_detects_hidden_failure() -> None:
    record = item_records(scored_rows("i1", -1, -2, 0, -3))[0]
    assert record["pairwise_correct"] == 1
    assert record["full_set_correct"] == 0
    assert record["hidden_failure"] == 1
    assert record["runner_up_provenance"] == "other_source"


def test_full_set_tie_is_strictly_incorrect() -> None:
    record = item_records(scored_rows("tie", 0, -1, 0, -2))[0]
    assert record["pairwise_correct"] == 1
    assert record["full_set_correct"] == 0
    assert record["hidden_failure"] == 1


def test_duplicate_interface_is_rejected() -> None:
    rows = scored_rows("dup", 0, -1, -2, -3)
    with pytest.raises(ValueError, match="duplicate interface"):
        item_records(rows + [dict(rows[0])])


def test_paired_model_comparison_detects_material_rank_reversal() -> None:
    left, right = [], []
    for index in range(30):
        left.extend(item_records(scored_rows(f"i{index}", 0, -1, 1, -2)))
        if index < 20:
            right.extend(item_records(scored_rows(f"i{index}", 1, 0, -2, -3)))
        else:
            right.extend(item_records(scored_rows(f"i{index}", -0.5, 0, -2, -3)))
    report = paired_model_comparison(left, right, seed=1, resamples=200)
    assert report["conclusion_change"]["rank_reversal"]
    assert report["conclusion_change"]["material_at_least_5pp_difference_in_differences"]
