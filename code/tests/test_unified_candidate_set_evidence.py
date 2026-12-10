from __future__ import annotations

from scripts.analyze_unified_candidate_set_evidence import annotated_record, bootstrap, metrics


def test_annotation_distinguishes_pairwise_from_full_set_failure() -> None:
    row = annotated_record("w1", {
        "queried_belief": -1.0,
        "reality": -2.0,
        "focal": -0.5,
        "neutral": -3.0,
    })
    assert row["pairwise_correct"] == 1.0
    assert row["full_set_correct"] == 0.0
    assert row["hidden_failure"] == 1.0
    assert row["winner"] == "focal"
    assert row["vulnerability"] == 0.5


def test_cluster_bootstrap_uses_cluster_count_not_row_count() -> None:
    rows = [
        annotated_record("w1", {"queried_belief": -1, "reality": -2, "focal": -3, "neutral": -4}),
        annotated_record("w1", {"queried_belief": -1, "reality": -2, "focal": 0, "neutral": -4}),
        annotated_record("w2", {"queried_belief": -1, "reality": -2, "focal": -3, "neutral": -4}),
    ]
    report = bootstrap(rows, seed=1, resamples=200)
    assert report["pairwise_accuracy"]["n_clusters"] == 2
    assert metrics(rows)["hidden_failure_given_pairwise_correct"] == 1 / 3
