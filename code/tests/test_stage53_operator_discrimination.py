from scripts.build_stage53_operator_discrimination_gate import predictions
from scripts.build_stage53_ternary_operator_manifest import construction_cells, description


def test_ternary_lattice_has_eight_boolean_cells_per_predicate_family():
    cells = construction_cells()
    assert len(cells) == 12
    assert {(v, e, o) for v, e, o, predicate in cells if predicate == "shared"} == {
        (0, 0, 0),
        (0, 0, 1),
        (1, 0, 0),
        (1, 0, 1),
    }
    assert {(v, e, o) for v, e, o, predicate in cells if predicate == "reportative"} == {
        (0, 1, 0),
        (0, 1, 1),
        (1, 1, 0),
        (1, 1, 1),
    }


def test_order_factor_reverses_clauses_without_changing_content():
    for arm in ("affirmative_direct", "negated_exclusion"):
        target_first = description(arm, 0)
        exclusion_first = description(arm, 1)
        assert target_first.split(". ")[0] != exclusion_first.split(". ")[0]
        normalize = lambda text: sorted(part.rstrip(".") for part in text.split(". "))
        assert normalize(target_first) == normalize(exclusion_first)


def test_pairwise_only_prediction_is_mobius_zero_triple():
    cost = {
        (0, 0, 0): 0.0,
        (1, 0, 0): 2.0,
        (0, 1, 0): 3.0,
        (0, 0, 1): 1.0,
        (1, 1, 0): 4.0,
        (1, 0, 1): 2.5,
        (0, 1, 1): 3.5,
        (1, 1, 1): 4.0,
    }
    predicted = predictions(cost)["pairwise_only"]
    assert predicted == 4.0
    assert predicted != predictions(cost)["additive"]
