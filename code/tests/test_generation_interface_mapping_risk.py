from __future__ import annotations

from scripts.analyze_generation_interface_strata import (
    is_mapping_valid as strata_mapping_valid,
    mapped_generation_error as strata_generation_error,
    summarize,
)
from scripts.compare_generation_interface_variants import (
    is_mapping_valid as variant_mapping_valid,
    mapped_generation_error as variant_generation_error,
    rates,
)


def row(
    stimulus_id: str,
    *,
    hidden: bool,
    mapping_status: str,
    generated_source: str,
) -> dict[str, str]:
    return {
        "stimulus_id": stimulus_id,
        "crossed_item_id": "world-1",
        "belief_logprob": "-1.0",
        "reality_logprob": "-2.0",
        "other_agent_logprob": "-0.5" if hidden else "-3.0",
        "object_distractor_logprob": "-4.0",
        "generation_mapping_status": mapping_status,
        "generation_mapped_source_kind": generated_source,
    }


def test_strata_mapping_helpers_distinguish_unmapped_from_correct() -> None:
    mapped_error = row(
        "mapped-error",
        hidden=True,
        mapping_status="mapped_unique",
        generated_source="other_agent",
    )
    mapped_correct = row(
        "mapped-correct",
        hidden=False,
        mapping_status="mapped_unique",
        generated_source="queried_belief",
    )
    unmapped = row(
        "unmapped",
        hidden=True,
        mapping_status="unmapped",
        generated_source="",
    )

    assert strata_mapping_valid(mapped_error) is True
    assert strata_mapping_valid(unmapped) is False
    assert strata_generation_error(mapped_error) is True
    assert strata_generation_error(mapped_correct) is False
    assert strata_generation_error(unmapped) is None


def test_strata_risk_excludes_unmapped_hidden_row_from_denominator() -> None:
    rows = [
        row(
            "hidden-mapped-error",
            hidden=True,
            mapping_status="mapped_unique",
            generated_source="other_agent",
        ),
        row(
            "hidden-unmapped",
            hidden=True,
            mapping_status="unmapped",
            generated_source="",
        ),
        row(
            "visible-mapped-correct",
            hidden=False,
            mapping_status="mapped_unique",
            generated_source="queried_belief",
        ),
    ]

    result = summarize(rows)

    assert result["hidden_failures"] == 2
    assert result["mapped"] == 2
    assert result["generation_error_given_hidden"] == 1.0
    assert result["generation_error_given_no_hidden"] == 0.0
    assert result["risk_difference"] == 1.0


def test_variant_mapping_helpers_distinguish_unmapped_from_correct() -> None:
    mapped_error = row(
        "mapped-error",
        hidden=True,
        mapping_status="mapped_unique",
        generated_source="other_agent",
    )
    mapped_correct = row(
        "mapped-correct",
        hidden=False,
        mapping_status="mapped_unique",
        generated_source="queried_belief",
    )
    unmapped = row(
        "unmapped",
        hidden=True,
        mapping_status="unmapped",
        generated_source="",
    )

    assert variant_mapping_valid(mapped_error) is True
    assert variant_mapping_valid(unmapped) is False
    assert variant_generation_error(mapped_error) is True
    assert variant_generation_error(mapped_correct) is False
    assert variant_generation_error(unmapped) is None


def test_variant_risk_excludes_unmapped_hidden_row_from_denominator() -> None:
    rows = {
        item["stimulus_id"]: item
        for item in [
            row(
                "hidden-mapped-error",
                hidden=True,
                mapping_status="mapped_unique",
                generated_source="other_agent",
            ),
            row(
                "hidden-unmapped",
                hidden=True,
                mapping_status="unmapped",
                generated_source="",
            ),
            row(
                "visible-mapped-correct",
                hidden=False,
                mapping_status="mapped_unique",
                generated_source="queried_belief",
            ),
        ]
    }

    result = rates(rows)

    assert result["hidden_failures"] == 2
    assert result["mapped"] == 2
    assert result["generation_error_given_hidden"] == 1.0
    assert result["generation_error_given_no_hidden"] == 0.0
    assert result["risk_difference"] == 1.0
