from scripts.build_stage69_query_aligned_control_manifest import aligned_description
from scripts.build_stage69_query_aligned_control_audit import (
    holm_two,
    scope_decision_from_gates,
)


def row(axis, arm):
    return {
        "linguistic_axis": axis,
        "linguistic_arm": arm,
        "agent_queried": "Noah",
        "agent_other": "Ethan",
    }


def test_query_aligned_descriptions_cover_all_frozen_cells():
    cells = (
        ("description_order", "role_first"),
        ("description_order", "state_first"),
        ("coreference_pronoun_ambiguity", "name_explicit"),
        ("coreference_pronoun_ambiguity", "pronoun_ambiguous"),
        ("negation_evidential_wording", "affirmative_direct"),
        ("negation_evidential_wording", "negated_exclusion"),
    )
    descriptions = [aligned_description(row(axis, arm)) for axis, arm in cells]
    assert len(set(descriptions)) == len(cells)
    assert all("queried character" in text or "Noah" in text for text in descriptions)
    assert all("Answer where that comparison character" not in text for text in descriptions)
    assert all("Answer only where the comparison character" not in text for text in descriptions)


def test_name_explicit_targets_queried_character_by_name():
    text = aligned_description(
        row("coreference_pronoun_ambiguity", "name_explicit")
    )
    assert "queried character is Noah" in text
    assert "comparison character is Ethan" in text
    assert "Noah's belief only" in text


def test_holm_two_controls_both_directional_tests():
    assert holm_two({"qwen": 0.01, "llama": 0.04}) == {
        "qwen": 0.02,
        "llama": 0.04,
    }


def test_scope_decision_requires_both_conflict_amplification_gates():
    assert scope_decision_from_gates((False, False), (True, True)) == (
        "measurement_gap_conflict_contingent_both_checkpoints"
    )
    assert scope_decision_from_gates((False, False), (False, False)) == (
        "no_replicated_aligned_gap_or_conflict_amplification"
    )
    assert scope_decision_from_gates((False, False), (True, False)) == (
        "conflict_amplification_checkpoint_specific"
    )


def test_scope_decision_prioritizes_aligned_gap_replication_boundary():
    assert scope_decision_from_gates((True, True), (False, False)) == (
        "aligned_gap_replication_both_checkpoints"
    )
    assert scope_decision_from_gates((True, False), (True, True)) == (
        "aligned_gap_checkpoint_specific"
    )
