from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_acl2027_gate_a_representation_value import (
    AUTHORIZATION_SCHEMA,
    CALIBRATION_BINS,
    DEFAULT_SURFACE_COLUMNS,
    DISCOVERY_CROSSFIT_MAX_FOLDS,
    SOURCE_FREQUENCY_QUANTILE_BINS,
    validate_authorization,
)
from scripts.validate_acl2027_gate_a_authorization_template import (
    EXPECTED_EXECUTION_COUNTS,
    EXPECTED_RIDGE_GRID,
    EXPECTED_REGULARIZATION_GRID,
    EXPECTED_THRESHOLDS,
    build_promotion_template,
    load_contract,
    validate_contract,
)

CONTRACT_PATH = (
    REPO_ROOT
    / "acl2027_workspace/gate_a_representation_value_contract_20261120.json"
)


def current_contract() -> dict:
    return load_contract(CONTRACT_PATH)


def test_current_local_template_is_valid_but_cannot_authorize_scoring() -> None:
    payload = current_contract()

    assert validate_contract(payload, REPO_ROOT) == []
    assert payload["schema_version"] == AUTHORIZATION_SCHEMA
    assert payload["status"] == "locally_frozen_scoring_unauthorized"
    assert payload["scoring_authorized"] is False
    assert payload["claim_eligible"] is False
    assert payload["external_timestamp"] is None
    assert payload["surface_feature_columns"] == list(DEFAULT_SURFACE_COLUMNS)
    assert payload["regularization_grid"] == EXPECTED_REGULARIZATION_GRID
    assert payload["ridge_grid"] == EXPECTED_RIDGE_GRID
    assert payload["thresholds"] == EXPECTED_THRESHOLDS
    assert payload["execution_counts"] == EXPECTED_EXECUTION_COUNTS
    assert payload["analysis_settings"] == {
        "random_seed": 20261120,
        "calibration_bins": CALIBRATION_BINS,
        "discovery_crossfit_max_folds": DISCOVERY_CROSSFIT_MAX_FOLDS,
        "source_frequency_quantile_bins": SOURCE_FREQUENCY_QUANTILE_BINS,
    }


def test_runner_parses_template_but_fails_closed_before_external_successor() -> None:
    payload = current_contract()
    placeholder = (
        REPO_ROOT
        / "runs/acl2027_fresh_controlled_corpus_draft_20261120/fresh_controlled_corpus.jsonl"
    )

    authorized, reasons, thresholds = validate_authorization(
        payload,
        {
            "sample_manifest": placeholder,
            "activation_npz": placeholder,
            "behavioral_surface_features": placeholder,
        },
        list(DEFAULT_SURFACE_COLUMNS),
        EXPECTED_REGULARIZATION_GRID,
        EXPECTED_RIDGE_GRID,
        EXPECTED_EXECUTION_COUNTS["permutations"],
        EXPECTED_EXECUTION_COUNTS["bootstrap_resamples"],
        20261120,
        {
            "fixture": False,
            "data_class": "real_fixed_checkpoint_forward_pass",
            "extraction_position": "final_query_token_before_any_candidate_continuation",
        },
    )

    assert authorized is False
    assert thresholds == EXPECTED_THRESHOLDS
    assert "authorization_status_not_frozen_scoring_authorized" in reasons
    assert "scoring_authorized_is_not_true" in reasons
    assert "claim_eligible_is_not_true" in reasons
    assert "external_timestamp_missing_or_incomplete" in reasons


@pytest.mark.parametrize(
    "field",
    [
        "target_model_updates_allowed",
        "pretraining_allowed",
        "continued_pretraining_allowed",
        "fine_tuning_allowed",
        "lora_allowed",
        "weight_editing_allowed",
        "optimizer_steps_allowed",
        "checkpoint_substitution_allowed",
    ],
)
def test_target_model_update_or_training_permission_is_rejected(field: str) -> None:
    payload = current_contract()
    payload["target_model_policy"][field] = True

    errors = validate_contract(payload, REPO_ROOT)

    assert f"target_model_policy.{field}_must_be_false" in errors


def test_missing_external_timestamp_and_local_authorization_are_both_rejected() -> None:
    payload = current_contract()
    payload.update(
        {
            "status": "frozen_scoring_authorized",
            "scoring_authorized": True,
            "claim_eligible": True,
            "external_timestamp": None,
        }
    )

    errors = validate_contract(payload, REPO_ROOT)

    assert "local_template_must_not_authorize_scoring" in errors
    assert "authorized_contract_requires_external_timestamp" in errors


def test_fabricated_external_registration_is_rejected() -> None:
    payload = current_contract()
    payload["external_timestamp"] = {
        "kind": "local_test",
        "uri": "https://invalid.example/fabricated",
        "timestamp_utc": "2026-11-20T00:00:00Z",
    }

    errors = validate_contract(payload, REPO_ROOT)

    assert "local_template_must_not_contain_external_timestamp" in errors


def test_fixture_or_mock_contract_is_rejected() -> None:
    payload = current_contract()
    payload["fixture"] = True
    payload["data_class"] = "fixture"

    errors = validate_contract(payload, REPO_ROOT)

    assert "fixture_must_be_false" in errors
    assert "data_class_must_target_real_fixed_checkpoint_forward_pass" in errors


def test_locked_test_selection_is_rejected() -> None:
    payload = current_contract()
    payload["selection_frozen_before_locked_test"] = False
    payload["selection_policy"]["locked_test_used_for_selection"] = True

    errors = validate_contract(payload, REPO_ROOT)

    assert "selection_frozen_before_locked_test_must_be_true" in errors
    assert "locked_test_used_for_selection_must_be_false" in errors


def test_source_hash_drift_is_rejected() -> None:
    payload = current_contract()
    payload["frozen_sources"]["fresh_controlled_corpus"]["sha256"] = "0" * 64

    errors = validate_contract(payload, REPO_ROOT)

    assert any(
        error.startswith("frozen_source_hash_mismatch:fresh_controlled_corpus")
        for error in errors
    )


@pytest.mark.parametrize(
    ("section", "field", "replacement", "error"),
    [
        (
            "thresholds",
            "heldout_log_loss_improvement_lcb_min",
            0.0,
            "thresholds_do_not_match_frozen_gate_a_contract",
        ),
        (
            "execution_counts",
            "permutations",
            498,
            "execution_counts_do_not_match_frozen_gate_a_contract",
        ),
    ],
)
def test_frozen_analysis_values_cannot_drift(
    section: str, field: str, replacement: object, error: str
) -> None:
    payload = current_contract()
    payload[section][field] = replacement

    assert error in validate_contract(payload, REPO_ROOT)


def test_surface_columns_and_grids_are_exact_not_supersets() -> None:
    payload = current_contract()
    payload["surface_feature_columns"].append("extra_surface_proxy")
    payload["regularization_grid"] = [0.1, 1.0]

    errors = validate_contract(payload, REPO_ROOT)

    assert "surface_feature_columns_do_not_match_runner_contract" in errors
    assert "regularization_grid_do_not_match_frozen_gate_a_contract" in errors


def test_promotion_template_is_deterministic_and_never_self_authorizes() -> None:
    payload = current_contract()

    first = build_promotion_template(payload)
    second = build_promotion_template(copy.deepcopy(payload))

    assert first == second
    assert first["status"] == "external_timestamped_successor_required"
    assert first["scoring_authorized"] is False
    assert first["claim_eligible"] is False
    assert first["external_timestamp"] is None
    assert first["input_artifacts"] == payload["input_artifacts"]
    assert first["thresholds"] == EXPECTED_THRESHOLDS


def test_contract_json_is_canonical_round_trip_data() -> None:
    payload = current_contract()

    assert json.loads(json.dumps(payload, sort_keys=True)) == payload


def test_validator_cli_runs_directly_from_repository_root() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(
                REPO_ROOT
                / "scripts/validate_acl2027_gate_a_authorization_template.py"
            ),
            str(CONTRACT_PATH),
            "--repo-root",
            str(REPO_ROOT),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["valid_local_unauthorized_template"] is True
    assert report["scoring_authorized"] is False
