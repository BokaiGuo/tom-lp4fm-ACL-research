from __future__ import annotations

import math

from scripts.analyze_typed_generation_bridge import annotate, metrics


def row(
    generated: str,
    belief: float = -1.0,
    reality: float = -2.0,
    other: float = -0.5,
) -> dict[str, str]:
    return {
        "stimulus_id": generated,
        "crossed_item_id": "w",
        "belief_logprob": str(belief),
        "reality_logprob": str(reality),
        "other_agent_logprob": str(other),
        "object_distractor_logprob": "-3.0",
        "generation_mapping_status": "mapped_unique",
        "generation_mapped_source_kind": generated,
    }


def test_output_hidden_capture_conditioned_on_binary_score() -> None:
    records = annotate([row("other_agent"), row("queried_belief")])
    result = metrics(records)
    assert result["binary_sequence_accuracy"] == 1.0
    assert result["generated_wrong_given_binary"] == 0.5
    assert result["generated_wrong_joint"] == 0.5


def test_typed_choice_mapping_status_counts_as_mapped() -> None:
    records = annotate(
        [
            {**row("queried_belief"), "generation_mapping_status": "mapped_typed_label"},
            {**row("reality"), "generation_mapping_status": "mapped_typed_choice"},
        ]
    )
    assert metrics(records)["mapping_rate"] == 1.0


def test_high_margin_uses_frozen_one_point_five_odds() -> None:
    records = annotate(
        [row("other_agent", belief=-1.0, reality=-1.0 - math.log(1.5) - 0.01)]
    )
    assert records[0]["high_margin_binary_correct"]
    assert records[0]["generated_wrong_given_high_margin"]


def test_interface_ladder_and_hidden_failure_risk_difference() -> None:
    records = annotate(
        [
            row("other_agent"),
            row("reality"),
            row("reality", other=-3.0),
            row("queried_belief", other=-3.0),
        ]
    )
    result = metrics(records)
    assert result["binary_sequence_accuracy"] == 1.0
    assert result["full_set_sequence_accuracy"] == 0.5
    assert result["generation_accuracy"] == 0.25
    assert result["hidden_failure_given_binary"] == 0.5
    assert result["generation_error_given_hidden_failure"] == 1.0
    assert result["generation_error_given_no_hidden_failure"] == 0.5
    assert result["audit_generation_risk_difference"] == 0.5


def test_unmapped_rows_are_excluded_not_treated_as_non_errors() -> None:
    hidden_mapped = row("other_agent")
    hidden_unmapped = {
        **row("other_agent"),
        "stimulus_id": "unmapped-hidden",
        "generation_mapping_status": "unmapped",
    }
    correct_mapped = row("queried_belief", other=-3.0)
    result = metrics(annotate([hidden_mapped, hidden_unmapped, correct_mapped]))
    assert result["generation_error_given_hidden_failure"] == 1.0
    assert result["generated_wrong_given_binary"] == 0.5


def test_full_set_tie_is_not_counted_as_correct() -> None:
    record = annotate([row("queried_belief", belief=-1.0, other=-1.0)])[0]
    assert record["sequence_winner"] == "tie"
    assert record["full_set_correct"] is False
    assert record["hidden_failure"] is True
