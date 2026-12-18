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

    perturbed = pd.DataFrame(rows)
    locked = perturbed["dataset"] == "OpenToM"
    perturbed.loc[locked, "generation_error"] = 1 - perturbed.loc[locked, "generation_error"]
    perturbed.loc[locked, "generation_role"] = perturbed.loc[locked, "generation_error"].map(
        {0: "queried_belief", 1: "other_source"}
    )
    perturbed.loc[locked, "pairwise_margin"] *= 1000
    replay = analyze_model(perturbed, "model", seed=1, resamples=100)
    assert report["frozen_fit"] == replay["frozen_fit"]
    assert report["frozen_source_class_fit"] == replay["frozen_source_class_fit"]
    assert report["locked_test"]["risk_difference"] != replay["locked_test"]["risk_difference"]


def test_registry_binds_item_identity_and_common_panel_membership(tmp_path) -> None:
    import hashlib
    import json

    import pytest

    from scripts.analyze_cross_dataset_option_free_prediction import validate_registry

    registry = tmp_path / "cluster_registry.csv"
    registry.write_text("dataset,construction_id,cluster_id\nFANToM-v1,item,001\n")
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps(dict(
        decision="cross_dataset_option_free_registry_frozen_pre_generation",
        registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),
    )))
    valid = pd.DataFrame([dict(dataset="FANToM-v1", item_id="item", cluster_id="001", model_id="A")])
    assert validate_registry(decision, valid)["n_observed_clusters"] == 1
    with pytest.raises(ValueError, match="outside"):
        validate_registry(decision, valid.assign(item_id="another item"))
    registry.write_text(registry.read_text() + "OpenToM,locked,002\n")
    payload = json.loads(decision.read_text())
    payload["registry_sha256"] = hashlib.sha256(registry.read_bytes()).hexdigest()
    decision.write_text(json.dumps(payload))
    mismatched = pd.concat([valid, pd.DataFrame([
        dict(dataset="OpenToM", item_id="locked", cluster_id="002", model_id="B")
    ])])
    with pytest.raises(ValueError, match="share"):
        validate_registry(decision, mismatched)
