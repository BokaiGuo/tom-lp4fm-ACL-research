from __future__ import annotations

import pandas as pd

from scripts.analyze_cross_dataset_option_free_prediction import analyze_model


def test_fit_is_fantom_only_and_evaluation_is_opentom_clustered() -> None:
    rows = []
    for dataset, n in (("FANToM-v1", 80), ("OpenToM", 60)):
        for index in range(n):
            hidden = int(index % 4 == 0)
            error = int((hidden and index % 3 != 0) or (not hidden and index % 17 == 0))
            rows.append({
                "item_id": f"{dataset}-{index}",
                "dataset": dataset,
                "model_id": "model",
                "cluster_id": f"{dataset}-c{index}",
                "pairwise_correct": 1,
                "hidden_failure": hidden,
                "audit_vulnerability": 1.0 if hidden else -1.0,
                "pairwise_margin": 0.2,
                "runner_up_provenance": "other_source" if hidden else "reality",
                "rewrite_sensitivity": 0.5 if hidden else 0.0,
                "candidate_frequency": 0.1,
                "answer_token_length": 2,
                "generation_mapped": 1,
                "generation_role": "other_source" if error else "queried_belief",
                "generation_error": error,
            })
    report = analyze_model(pd.DataFrame(rows), "model", seed=1, resamples=100)
    assert report["n_train_clusters"] == 80
    assert report["n_test_clusters"] == 60
    assert report["locked_test"]["risk_difference"]["estimate"] > 0
    assert "full_audit" in report["frozen_fit"]
