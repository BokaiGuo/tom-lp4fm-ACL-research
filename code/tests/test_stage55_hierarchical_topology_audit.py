from scripts.build_stage55_hierarchical_topology_audit import random_intercept_decomposition


def test_random_intercept_separates_item_and_within_item_variance():
    values = {
        "a::reportative": 1.0,
        "a::factive": 3.0,
        "b::reportative": 9.0,
        "b::factive": 11.0,
    }
    result = random_intercept_decomposition(values)
    assert result["n_items"] == 2
    assert result["n_item_predicate_observations"] == 4
    assert result["item_variance"] == 32.0
    assert result["residual_variance"] == 4.0 / 3.0
