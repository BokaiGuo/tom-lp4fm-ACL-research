from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_acl2027_gate_a_representation_value import (
    AUTHORIZATION_SCHEMA,
    CALIBRATION_BINS,
    DEFAULT_SURFACE_COLUMNS,
    DISCOVERY_CROSSFIT_MAX_FOLDS,
    InputValidationError,
    SOURCE_FREQUENCY_QUANTILE_BINS,
    analyze_gate_a,
    jointly_permute_labels_within_world,
    load_activation_npz,
    validate_authorization,
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(
    root: Path,
    *,
    overlap_world: bool = False,
    activation_fixture: bool = True,
) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(19)
    manifest_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    activation_rows: list[np.ndarray] = []
    stimulus_ids: list[str] = []
    winner_classes = ["belief", "reality", "other_agent"]

    for split_index, split in enumerate(("discovery", "validation", "locked_test")):
        for world_index in range(6):
            world = f"{split}-world-{world_index}"
            if overlap_world and split == "validation" and world_index == 0:
                world = "discovery-world-0"
            for rewrite_index in range(4):
                stimulus_id = f"{split}-{world_index}-{rewrite_index}"
                winner = winner_classes[(world_index + rewrite_index) % 3]
                hidden = int(winner != "belief")
                template = f"{split}-template-{world_index % 2}"
                lexicon = f"{split}-lexicon-{world_index % 3}"
                rewrite = f"{split}-rewrite-{rewrite_index % 2}"
                manifest_rows.append(
                    {
                        "stimulus_id": stimulus_id,
                        "world_id": world,
                        "split": split,
                        "template_family": template,
                        "lexicon_family": lexicon,
                        "rewrite_family": rewrite,
                    }
                )
                pairwise_margin = float(rng.normal())
                feature_rows.append(
                    {
                        "stimulus_id": stimulus_id,
                        "world_id": world,
                        "template_family": template,
                        "lexicon_family": lexicon,
                        "rewrite_family": rewrite,
                        "H": hidden,
                        "W": winner,
                        "pairwise_margin": pairwise_margin,
                        "answer_token_length": 1.0 + (rewrite_index % 2),
                        "answer_token_frequency": float(10 + world_index * 3 + rewrite_index),
                        "mention_count": float(1 + rewrite_index % 3),
                        "mention_position": float(rewrite_index),
                        "evidence_order": "early" if rewrite_index % 2 == 0 else "late",
                    }
                )
                winner_signal = np.array(
                    [winner == value for value in winner_classes], dtype=float
                )
                activation_rows.append(
                    np.concatenate(
                        [
                            np.array([hidden * 2.0 - 1.0]),
                            winner_signal * 2.0 - 0.5,
                            rng.normal(scale=0.15, size=4),
                        ]
                    )
                )
                stimulus_ids.append(stimulus_id)

    manifest_path = root / "sample_manifest.csv"
    features_path = root / "features.csv"
    activations_path = root / "activations.npz"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    pd.DataFrame(feature_rows).to_csv(features_path, index=False)
    activations = np.vstack(activation_rows)
    metadata = {
        "fixture": activation_fixture,
        "data_class": (
            "fixture" if activation_fixture else "real_fixed_checkpoint_forward_pass"
        ),
        "extraction_position": "final_query_token_before_any_candidate_continuation",
    }
    np.savez_compressed(
        activations_path,
        stimulus_id=np.asarray(stimulus_ids),
        layer_04=activations + rng.normal(scale=0.02, size=activations.shape),
        layer_08=activations,
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    return manifest_path, activations_path, features_path


def run_fixture(
    paths: tuple[Path, Path, Path], authorization: Path | None = None
) -> dict:
    manifest, activations, features = paths
    return analyze_gate_a(
        manifest,
        activations,
        features,
        authorization,
        c_grid=[0.1, 1.0],
        ridge_grid=[0.1, 1.0],
        permutations=8,
        bootstrap_resamples=20,
        seed=41,
    )


def complete_authorization(
    root: Path,
    paths: tuple[Path, Path, Path],
    *,
    fixture: bool,
) -> Path:
    manifest, activations, features = paths
    payload = {
        "schema_version": AUTHORIZATION_SCHEMA,
        "status": "frozen_scoring_authorized",
        "scoring_authorized": True,
        "claim_eligible": True,
        "fixture": fixture,
        "data_class": "real_fixed_checkpoint_forward_pass",
        "selection_frozen_before_locked_test": True,
        "checkpoint_identity_verified": True,
        "analysis_settings": {
            "random_seed": 41,
            "calibration_bins": CALIBRATION_BINS,
            "discovery_crossfit_max_folds": DISCOVERY_CROSSFIT_MAX_FOLDS,
            "source_frequency_quantile_bins": SOURCE_FREQUENCY_QUANTILE_BINS,
        },
        "external_timestamp": {
            "kind": "test_fixture_timestamp",
            "uri": "https://invalid.example/fixture",
            "timestamp_utc": "2026-11-20T00:00:00Z",
        },
        "input_artifacts": {
            "sample_manifest": {"sha256": file_sha256(manifest)},
            "activation_npz": {"sha256": file_sha256(activations)},
            "behavioral_surface_features": {"sha256": file_sha256(features)},
        },
        "surface_feature_columns": list(DEFAULT_SURFACE_COLUMNS),
        "regularization_grid": [0.1, 1.0],
        "ridge_grid": [0.1, 1.0],
        "required_transfer_axes": [
            "lexicon_family",
            "template_family",
            "rewrite_family",
        ],
        "thresholds": {
            "heldout_log_loss_improvement_lcb_min": 0.0,
            "calibration_improvement_lcb_min": 0.0,
            "permutation_alpha": 0.05,
            "reverse_r2_improvement_min": 0.0,
            "transfer_log_loss_improvement_min": 0.0,
            "frequency_matched_log_loss_improvement_min": 0.0,
            "min_locked_test_rows": 1,
            "min_locked_test_worlds": 2,
            "min_rows_per_target_class": 2,
            "min_permutations": 99,
            "min_bootstrap_resamples": 200,
        },
    }
    path = root / "authorization.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_fixture_runs_all_diagnostics_but_fails_closed(tmp_path: Path) -> None:
    result = run_fixture(write_fixture(tmp_path))

    assert result["verdict"]["scientific_gate_pass"] is False
    assert result["verdict"]["status"] == "fail_closed_unauthorized_or_fixture"
    assert result["claim_eligible"] is False
    assert set(result["target_results"]) == {"H", "W"}
    assert result["target_results"]["H"]["discovery_group_crossfit"]["evaluable"] is True
    assert result["target_results"]["W"]["target_type"] == "exact_multinomial"
    assert set(result["transfer_slices"]["H"]) == {
        "lexicon_family",
        "template_family",
        "rewrite_family",
    }
    assert result["within_world_label_permutation"]["evaluable"] is True
    assert result["reverse_prediction"]
    assert result["selection_freeze"]["locked_test_used_for_selection"] is False
    assert result["input_audit"]["locked_test_labels"] == {
        "opened": True,
        "selection_sha256_at_open": result["selection_freeze"]["sha256"],
        "opened_after_selection_freeze": True,
    }


def test_fixture_flag_prevents_promotion_even_with_permissive_thresholds(
    tmp_path: Path,
) -> None:
    paths = write_fixture(tmp_path)
    authorization = complete_authorization(tmp_path, paths, fixture=True)
    result = run_fixture(paths, authorization)

    assert result["authorization"]["authorized"] is False
    assert "authorization_does_not_explicitly_mark_fixture_false" in result[
        "authorization"
    ]["reasons"]
    assert "activation_metadata_does_not_explicitly_mark_fixture_false" in result[
        "authorization"
    ]["reasons"]
    assert result["verdict"]["scientific_gate_pass"] is False

    payload = json.loads(authorization.read_text(encoding="utf-8"))
    _, _, metadata = load_activation_npz(paths[1])
    authorized, reasons, _ = validate_authorization(
        payload,
        {
            "sample_manifest": paths[0],
            "activation_npz": paths[1],
            "behavioral_surface_features": paths[2],
        },
        list(DEFAULT_SURFACE_COLUMNS),
        [0.1, 1.0],
        [0.1, 1.0],
        99,
        200,
        41,
        metadata,
    )
    assert authorized is False
    assert set(reasons) == {
        "authorization_does_not_explicitly_mark_fixture_false",
        "activation_metadata_does_not_explicitly_mark_fixture_false",
        "activation_metadata_data_class_not_real_fixed_checkpoint_forward_pass",
    }


def test_joint_world_permutation_preserves_each_worlds_joint_label_multiset() -> None:
    frame = pd.DataFrame(
        {
            "split": ["discovery"] * 6,
            "world_id": ["a"] * 3 + ["b"] * 3,
            "H": [0, 1, 1, 0, 1, 0],
            "W": ["b", "r", "o", "r", "o", "b"],
        }
    )
    permuted, changed = jointly_permute_labels_within_world(frame, seed=5)

    assert changed > 0
    for world in ("a", "b"):
        before = sorted(
            map(tuple, frame.loc[frame.world_id == world, ["H", "W"]].to_numpy())
        )
        after = sorted(
            map(tuple, permuted.loc[permuted.world_id == world, ["H", "W"]].to_numpy())
        )
        assert before == after


def test_world_overlap_is_rejected_before_model_fitting(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path, overlap_world=True)
    with pytest.raises(InputValidationError, match="world_id is not split-disjoint"):
        run_fixture(paths)


def test_locked_test_changes_cannot_change_frozen_selection(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    paths_a = write_fixture(first_root)
    result_a = run_fixture(paths_a)

    manifest_b, activations_b, features_b = write_fixture(second_root)
    features = pd.read_csv(features_b)
    locked_ids = set(
        pd.read_csv(manifest_b).query("split == 'locked_test'")["stimulus_id"]
    )
    mask = features["stimulus_id"].isin(locked_ids)
    features.loc[mask, "H"] = 1 - features.loc[mask, "H"].astype(int)
    rotation = {"belief": "reality", "reality": "other_agent", "other_agent": "belief"}
    features.loc[mask, "W"] = features.loc[mask, "W"].map(rotation)
    features.to_csv(features_b, index=False)
    with np.load(activations_b, allow_pickle=False) as source:
        values = {key: source[key].copy() for key in source.files}
    stimulus = [str(value) for value in values["stimulus_id"].tolist()]
    locked_positions = [index for index, value in enumerate(stimulus) if value in locked_ids]
    for key in ("layer_04", "layer_08"):
        values[key][locked_positions] += 50.0
    np.savez_compressed(activations_b, **values)
    result_b = run_fixture((manifest_b, activations_b, features_b))

    assert result_a["selection_freeze"]["sha256"] == result_b["selection_freeze"]["sha256"]
    assert result_a["selection_freeze"]["record"] == result_b["selection_freeze"]["record"]


def test_surface_target_leakage_is_rejected(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    authorization = complete_authorization(tmp_path, paths, fixture=True)
    payload = json.loads(authorization.read_text(encoding="utf-8"))
    payload["surface_feature_columns"].append("H")
    authorization.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InputValidationError, match="target, split, or identifier leakage"):
        run_fixture(paths, authorization)


def test_incomplete_authorization_fails_closed_without_crashing(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path)
    authorization = tmp_path / "incomplete_authorization.json"
    authorization.write_text(
        json.dumps(
            {
                "schema_version": AUTHORIZATION_SCHEMA,
                "surface_feature_columns": list(DEFAULT_SURFACE_COLUMNS),
                "thresholds": {"permutation_alpha": None},
            }
        ),
        encoding="utf-8",
    )

    result = run_fixture(paths, authorization)
    assert result["authorization"]["authorized"] is False
    assert result["verdict"]["scientific_gate_pass"] is False
    assert any(
        reason.startswith("thresholds_incomplete:")
        for reason in result["authorization"]["reasons"]
    )
