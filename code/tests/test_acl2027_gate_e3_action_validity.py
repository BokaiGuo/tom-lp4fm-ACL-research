from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_acl2027_gate_e3_action_validity import analyze, validate_rows


CONTRACT_PATH = ROOT / "acl2027_workspace/gate_e3_action_validity_contract_20261120.json"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def authorized_contract() -> dict:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    contract["authorization"]["human_validation_gate_pass"] = True
    contract["authorization"]["scoring_authorized"] = True
    contract["thresholds"]["minimum_locked_test_worlds_per_cell"] = 60
    contract["thresholds"]["bootstrap_resamples"] = 300
    contract["thresholds"]["incremental_log_loss_improvement_min"] = 0.001
    contract["thresholds"]["screening_recall_gain_min"] = 0.02
    return contract


def rows() -> list[dict]:
    counts = {"discovery": 100, "validation": 70, "locked_test": 90}
    output = []
    for split_index, (split, count) in enumerate(counts.items()):
        for index in range(count):
            # Failure is driven by an audit variable, while baseline features are
            # deliberately balanced and non-predictive.
            failure = int((index + split_index) % 4 in (0, 1))
            hidden = failure
            winner = "other_agent" if failure else "queried_belief"
            world = f"{split}-world-{index:03d}"
            output.append(
                {
                    "dataset_id": "natural_action_fixture",
                    "model_id": "frozen-model",
                    "model_revision": "revision-1",
                    "endpoint_id": "belief_conditioned_action",
                    "split": split,
                    "world_id": world,
                    "template_family": f"{split}-template-{index:03d}",
                    "lexicon_family": f"{split}-lexicon-{index:03d}",
                    "action_failure": failure,
                    "action_mapping_status": "mapped",
                    "human_gold_verified": True,
                    "pairwise_margin": float((index % 7) - 3),
                    "answer_length": float(2 + (index % 3)),
                    "candidate_frequency": float(index % 5),
                    "H": hidden,
                    "V": 2.0 if failure else -2.0,
                    "W": winner,
                    "world_semantics_sha256": digest(f"semantics-{world}"),
                    "action_key_sha256": digest(f"action-{world}"),
                    "prompt_sha256": digest(f"prompt-{world}"),
                    "renderer_version": "fixture-renderer-v1",
                }
            )
    return output


def result_payload(items: list[dict]) -> dict:
    return {
        "schema_version": "1.0",
        "evidence_class": "human_validated_natural_action_result",
        "human_validation_gate_pass": True,
        "scoring_authorized": True,
        "contract_sha256": "fixture-mutated-contract",
        "renderer_version": "fixture-renderer-v1",
        "rows": items,
    }


def test_repository_contract_is_fail_closed_and_inference_only() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert contract["authorization"]["scoring_authorized"] is False
    assert contract["authorization"]["human_validation_gate_pass"] is False
    assert contract["scope"]["target_model_parameter_updates"] is False
    assert contract["scope"]["pretraining"] is False
    assert contract["scope"]["fine_tuning"] is False
    assert contract["scope"]["locked_test_fit_forbidden"] is True


def test_clear_audit_signal_passes_fixture_gate() -> None:
    contract = authorized_contract()
    verdict = analyze(contract, result_payload(rows()))
    assert verdict["gate_e3_pass"] is True
    assert verdict["target_model_parameters_updated"] is False
    cell = verdict["cells"][0]
    assert cell["incremental_prediction_pass"] is True
    assert cell["screening_utility_pass"] is True
    assert cell["locked_test"]["incremental_log_loss_improvement_interval"][0] > 0


def test_repository_contract_refuses_execution_without_human_gate() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="human validation"):
        analyze(contract, result_payload(rows()))


def test_split_axis_leakage_is_rejected() -> None:
    contract = authorized_contract()
    items = rows()
    discovery = next(row for row in items if row["split"] == "discovery")
    locked = next(row for row in items if row["split"] == "locked_test")
    locked["lexicon_family"] = discovery["lexicon_family"]
    with pytest.raises(ValueError, match="Split leakage"):
        validate_rows(contract, items)


def test_low_mapping_coverage_cannot_pass() -> None:
    contract = authorized_contract()
    items = rows()
    for index, row in enumerate(items):
        if index % 5 == 0:
            row["action_mapping_status"] = "unmapped"
            row["action_failure"] = None
            row["human_gold_verified"] = False
    verdict = analyze(contract, result_payload(items))
    assert verdict["gate_e3_pass"] is False
    assert verdict["cells"][0]["coverage_pass"] is False


def test_locked_test_size_is_fail_closed() -> None:
    contract = authorized_contract()
    contract["thresholds"]["minimum_locked_test_worlds_per_cell"] = 100
    with pytest.raises(ValueError, match="mapped locked worlds"):
        analyze(contract, result_payload(rows()))


def test_locked_test_labels_are_not_named_as_features() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    named_features = set(contract["feature_sets"]["baseline"]) | set(
        contract["feature_sets"]["audit_increment"]
    )
    assert "action_failure" not in named_features
    assert "locked_test_labels" in contract["feature_sets"]["prohibited"]

