from __future__ import annotations

import json

from scripts.build_option_free_prediction_table import REWRITE_CELLS, rewrite_sensitivity, score_features


def score_rows() -> list[dict[str, str]]:
    rows = []
    for interface, scores in {
        "pairwise": {"queried_belief": -1, "reality": -2},
        "provenance_augmented": {"queried_belief": -1, "reality": -2, "other_source": 0},
        "generic_augmented": {"queried_belief": -1, "reality": -2, "generic_plausible": -3},
        "full_audit": {"queried_belief": -1, "reality": -2, "other_source": 0, "generic_plausible": -3},
    }.items():
        rows.append({
            "dataset": "OpenToM", "item_id": "i1", "cluster_id": "c1", "interface": interface,
            "primary_sequence_logprobs_json": json.dumps(scores),
            "raw_candidate_token_details_json": json.dumps({role: {"token_count_with_terminator": 3} for role in scores}),
        })
    return rows


def test_score_features_build_hidden_failure_predictors() -> None:
    features = score_features(score_rows())[("OpenToM", "i1")]
    assert features["pairwise_correct"] == 1
    assert features["hidden_failure"] == 1
    assert features["runner_up_provenance"] == "other_source"
    assert features["audit_vulnerability"] == 1


def test_rewrite_sensitivity_is_max_minus_min_vulnerability() -> None:
    rows = []
    for (order, form), value in zip(sorted(REWRITE_CELLS), (-1, 0, 1, 2), strict=True):
        rows.append({
            "dataset": "OpenToM", "item_id": "i1",
            "description_order": order, "reference_form": form,
            "primary_sequence_logprobs_json": json.dumps({
                "queried_belief": 0, "reality": value, "other_source": value - 1, "generic_plausible": value - 2,
            }),
        })
    assert rewrite_sensitivity(rows)[("OpenToM", "i1")] == 3


def test_tied_full_set_is_hidden_failure_regardless_of_key_order():
    rows = score_rows()
    rows[-1]["primary_sequence_logprobs_json"] = json.dumps(
        {"queried_belief": -1, "reality": -2, "other_source": -1, "generic_plausible": -3}
    )
    assert score_features(rows)[("OpenToM", "i1")]["hidden_failure"] == 1


def test_duplicate_pair_and_missing_rewrite_cells_are_rejected():
    import pytest

    rows = score_rows()
    with pytest.raises(ValueError, match="one paired"):
        score_features([*rows, rows[0]])
    rewrite = dict(rows[-1], description_order="belief_first", reference_form="explicit_name")
    with pytest.raises(ValueError, match="Duplicate"):
        rewrite_sensitivity([rewrite] * 4)
    with pytest.raises(ValueError, match="four frozen cells"):
        rewrite_sensitivity([rewrite])
