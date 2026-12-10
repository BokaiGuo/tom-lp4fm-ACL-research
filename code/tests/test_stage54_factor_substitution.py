from scripts.build_stage54_coreference_operator_manifest import construction_cells, description
from scripts.build_stage54_factor_substitution_gate import mobius


def test_construction_lattice_has_twelve_cells():
    cells = construction_cells()
    assert len(cells) == 12
    assert len(set(cells)) == 12


def test_coreference_factor_changes_referent_form():
    row = {"agent_queried": "Mira", "agent_other": "Noah"}
    explicit = description(row, "affirmative_direct", 0)
    ambiguous = description(row, "affirmative_direct", 1)
    assert "Noah" in explicit
    assert "their" in ambiguous
    assert explicit != ambiguous


def test_third_order_mobius_is_zero_for_additive_costs():
    cost = {(v, e, c): 2 * v + 3 * e - c for v in (0, 1) for e in (0, 1) for c in (0, 1)}
    assert mobius(cost) == 0.0


def test_third_order_mobius_recovers_joint_interaction():
    cost = {
        (v, e, c): 2 * v + 3 * e - c + 7 * v * e * c
        for v in (0, 1)
        for e in (0, 1)
        for c in (0, 1)
    }
    assert mobius(cost) == 7.0
