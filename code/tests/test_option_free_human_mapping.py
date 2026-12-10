from __future__ import annotations

from scripts.audit_option_free_human_mapping import merge_mappings
from scripts.map_option_free_generations import HUMAN_MAPPING_FIELD


def _mapped(item: str, role: str) -> dict[str, str]:
    return {
        "model_id": "m", "dataset": "OpenToM", "item_id": item,
        "cluster_id": item, "decoding_id": "greedy", "generation_role": role,
        "mapping_method": "normalized_exact" if role != "unresolved" else "requires_blind_human",
    }


def _human(item: str, label: str) -> dict[str, str]:
    return {
        "model_id": "m", "dataset": "OpenToM", "item_id": item,
        "decoding_id": "greedy", HUMAN_MAPPING_FIELD: label,
    }


def test_two_mapper_agreement_and_adjudication_are_merged() -> None:
    mapped = [_mapped("i0", "queried_belief"), _mapped("i1", "unresolved"), _mapped("i2", "unresolved")]
    first = [_human("i1", "other_source"), _human("i2", "ambiguous")]
    second = [_human("i1", "other_source"), _human("i2", "abstention")]
    adjudicator = [_human("i1", ""), _human("i2", "ambiguous")]
    rows, decision = merge_mappings(mapped, first, second, adjudicator)
    by_item = {row["item_id"]: row for row in rows}
    assert decision["generation_mapping_complete"]
    assert by_item["i1"]["mapping_method"] == "blind_human_agreement"
    assert by_item["i2"]["generation_role"] == "ambiguous"
    assert by_item["i2"]["generation_mapped"] == 1


def test_unresolvable_stays_in_coverage_denominator() -> None:
    rows, decision = merge_mappings(
        [_mapped("i1", "unresolved")],
        [_human("i1", "unresolvable")],
        [_human("i1", "unresolvable")],
    )
    assert rows[0]["generation_mapped"] == 0
    assert decision["final_mapping_coverage"] == 0


def test_zero_unresolved_rows_complete_without_human_sheets() -> None:
    rows, decision = merge_mappings(
        [_mapped("i0", "queried_belief"), _mapped("i1", "reality")],
        [],
        [],
    )
    assert decision["generation_mapping_complete"] is True
    assert decision["n_human_mapped"] == 0
    assert decision["final_mapping_coverage"] == 1.0
    assert all(row["generation_mapped"] == 1 for row in rows)
