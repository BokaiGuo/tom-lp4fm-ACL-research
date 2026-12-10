from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.analyze_acl2027_gate_d_g6_structural_context import (
    CONTRACT_SCHEMA,
    analyze_gate_d_g6,
    canonical_sha256,
    validate_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN_CONTRACT = (
    REPO_ROOT / "acl2027_workspace/gate_d_g6_structural_context_contract_20261120.json"
)
CONTROLS = ("random_same_layer", "high_activation", "magnitude_matched")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_tables(
    root: Path,
    *,
    model_ids: tuple[str, ...] = ("model-a",),
    break_causal_for: str | None = None,
    break_behavior_for: str | None = None,
    reuse_locked_representation: bool = False,
) -> tuple[Path, Path, Path]:
    behavior_rows: list[dict[str, object]] = []
    representation_rows: list[dict[str, object]] = []
    causal_rows: list[dict[str, object]] = []
    split_sizes = {"discovery": 12, "validation": 8, "locked_test": 10}

    for model_index, model_id in enumerate(model_ids):
        for split_index, (split, world_count) in enumerate(split_sizes.items()):
            for world_index in range(world_count):
                world_id = f"{model_id}-{split}-world-{world_index}"
                pair_id = f"{model_id}-{split}-pair-{world_index}"
                template = f"template-{split}"
                lexicon = f"lexicon-{split}"
                representation = (
                    "representation-discovery"
                    if reuse_locked_representation and split == "locked_test"
                    else f"representation-{split}"
                )
                for arm_index, context_arm in enumerate(("baseline", "regrouped")):
                    risk = arm_index
                    stimulus_id = f"{pair_id}-{context_arm}"
                    if break_behavior_for == model_id and split == "locked_test":
                        risk = (world_index + arm_index) % 2
                    winner = "reality" if risk else "queried_belief"
                    behavior_rows.append(
                        {
                            "stimulus_id": stimulus_id,
                            "pair_id": pair_id,
                            "world_id": world_id,
                            "split": split,
                            "model_id": model_id,
                            "template_family": template,
                            "lexicon_family": lexicon,
                            "representation_family": representation,
                            "rewrite_family": f"rewrite-{split_index % 2}",
                            "context_arm": context_arm,
                            "expected_direction": 1,
                            "expected_post_winner": "reality",
                            "H": risk,
                            "W": winner,
                            "V": -1.5 + 3.0 * risk + 0.01 * world_index,
                            "pairwise_margin": 0.02 * ((world_index % 3) - 1),
                            "answer_token_length": 1 + world_index % 2,
                            "answer_token_frequency": 10 + world_index % 4,
                            "mention_count": 1 + world_index % 3,
                            "mention_position": world_index % 5,
                            "token_count": 80 + world_index % 7,
                            "lexical_similarity": 0.1 * (world_index % 4),
                            "evidence_order": f"order-{world_index % 2}",
                            "source_relation_type": "conflict" if arm_index else "aligned",
                            "hierarchy_distance": float(arm_index),
                            "relation_depth": 1.0 + arm_index,
                        }
                    )
                    representation_rows.append(
                        {
                            "stimulus_id": stimulus_id,
                            "pair_id": pair_id,
                            "world_id": world_id,
                            "split": split,
                            "model_id": model_id,
                            "context_arm": context_arm,
                            "expected_direction": 1,
                            "relation_alignment": -0.8 + 1.8 * arm_index,
                            "representation_family": representation,
                        }
                    )
                    selected_effect = 0.1 + 1.2 * arm_index
                    if break_causal_for == model_id:
                        selected_effect = 0.05
                    for comparison_arm in ("selected", *CONTROLS):
                        causal_effect = (
                            selected_effect
                            if comparison_arm == "selected"
                            else 0.04 + 0.005 * CONTROLS.index(comparison_arm)
                        )
                        causal_rows.append(
                            {
                                "stimulus_id": stimulus_id,
                                "pair_id": pair_id,
                                "world_id": world_id,
                                "split": split,
                                "model_id": model_id,
                                "context_arm": context_arm,
                                "expected_direction": 1,
                                "comparison_arm": comparison_arm,
                                "causal_effect": causal_effect,
                                "component_selection_freeze_sha256": "a" * 64,
                            }
                        )

    behavior_path = root / "behavior.csv"
    representation_path = root / "representation.csv"
    causal_path = root / "causal.csv"
    pd.DataFrame(behavior_rows).to_csv(behavior_path, index=False)
    pd.DataFrame(representation_rows).to_csv(representation_path, index=False)
    pd.DataFrame(causal_rows).to_csv(causal_path, index=False)
    return behavior_path, representation_path, causal_path


def _authorized_contract(root: Path) -> Path:
    payload = json.loads(CHECKED_IN_CONTRACT.read_text(encoding="utf-8"))
    payload["status"] = "externally_timestamped_and_authorized"
    payload["authorization"] = {
        "scientific_analysis_authorized": True,
        "external_timestamp": {
            "kind": "test-only-immutable-record",
            "uri": "test://gate-d-g6-contract",
            "timestamp_utc": "2026-11-20T00:00:00Z",
        },
    }
    payload["analysis"]["hierarchy_permutation_resamples"] = 39
    payload["analysis"]["minimum_scientific_permutation_resamples"] = 999
    payload["analysis"]["world_cluster_bootstrap_resamples"] = 99
    payload["analysis"]["minimum_rows_per_transfer_slice"] = 8
    payload["thresholds"]["hierarchy_permutation_alpha"] = 0.1
    path = root / "authorized_contract.json"
    _write_json(path, payload)
    return path


def _run_manifest(
    root: Path,
    contract_path: Path,
    inputs: tuple[Path, Path, Path],
    *,
    model_ids: tuple[str, ...] = ("model-a",),
    fixture: bool = True,
) -> Path:
    behavior_path, representation_path, causal_path = inputs
    upstream = {
        gate: {
            "claim_eligible": True,
            "gate_pass": True,
            "artifact_sha256": character * 64,
        }
        for gate, character in zip(("G0", "A", "B", "C"), "bcde", strict=True)
    }
    models = []
    for index, model_id in enumerate(model_ids):
        models.append(
            {
                "model_id": model_id,
                "model_family": f"family-{index}",
                "exact_revision": f"revision-{index}",
                "weights_manifest_sha256": "1" * 64,
                "config_sha256": "2" * 64,
                "tokenizer_sha256": "3" * 64,
                "precision": "bf16",
                "data_class": "fixture" if fixture else "real_fixed_checkpoint_forward_pass",
                "fixture": fixture,
                "mock_fallback_used": False,
                "target_model_parameters_updated": False,
                "parameter_update_count": 0,
                "no_grad_or_inference_mode": True,
                "pre_run_weight_fingerprint": "4" * 64,
                "post_run_weight_fingerprint": "4" * 64,
            }
        )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    surface_columns = (
        contract["table_contract"]["surface_numeric_columns"]
        + contract["table_contract"]["surface_categorical_columns"]
    )
    relation_columns = (
        contract["table_contract"]["relation_numeric_columns"]
        + contract["table_contract"]["relation_categorical_columns"]
    )
    payload = {
        "schema_version": "acl2027_gate_d_g6_run_manifest_v1",
        "status": "externally_timestamped_and_authorized",
        "contract_sha256": _sha256(contract_path),
        "fixture": fixture,
        "scientific_analysis_authorized": True,
        "external_timestamp": {
            "kind": "test-only-immutable-record",
            "uri": "test://gate-d-g6-run",
            "timestamp_utc": "2026-11-20T00:00:01Z",
        },
        "inputs": {
            "behavior": {"path": behavior_path.name, "sha256": _sha256(behavior_path)},
            "representation": {
                "path": representation_path.name,
                "sha256": _sha256(representation_path),
            },
            "causal": {"path": causal_path.name, "sha256": _sha256(causal_path)},
        },
        "renderer": {
            "renderer_id": "fixture-renderer",
            "renderer_sha256": "5" * 64,
            "prompt_schema_sha256": "6" * 64,
            "scorer_sha256": "7" * 64,
            "final_query_token_verified": True,
        },
        "models": models,
        "upstream_gates": upstream,
        "analysis_freeze": {
            "surface_columns_sha256": canonical_sha256(surface_columns),
            "relation_columns_sha256": canonical_sha256(relation_columns),
            "context_pairing_sha256": "a" * 64,
            "component_selection_freeze_sha256": "a" * 64,
        },
    }
    path = root / "run_manifest.json"
    _write_json(path, payload)
    return path


def _run_fixture(
    tmp_path: Path,
    *,
    model_ids: tuple[str, ...] = ("model-a",),
    break_causal_for: str | None = None,
    break_behavior_for: str | None = None,
    reuse_locked_representation: bool = False,
) -> dict[str, object]:
    contract_path = _authorized_contract(tmp_path)
    inputs = _make_tables(
        tmp_path,
        model_ids=model_ids,
        break_causal_for=break_causal_for,
        break_behavior_for=break_behavior_for,
        reuse_locked_representation=reuse_locked_representation,
    )
    manifest_path = _run_manifest(
        tmp_path, contract_path, inputs, model_ids=model_ids, fixture=True
    )
    return analyze_gate_d_g6(contract_path, manifest_path, tmp_path)


def test_checked_in_contract_is_valid_but_cannot_authorize_scientific_pass() -> None:
    contract = json.loads(CHECKED_IN_CONTRACT.read_text(encoding="utf-8"))

    assert contract["schema_version"] == CONTRACT_SCHEMA
    assert validate_contract(contract) == []
    assert contract["status"] == "locally_frozen_pending_external_timestamp"
    assert contract["authorization"]["scientific_analysis_authorized"] is False
    assert contract["authorization"]["external_timestamp"] is None


def test_fixture_can_exercise_diagnostics_but_never_pass_scientific_gate(
    tmp_path: Path,
) -> None:
    verdict = _run_fixture(tmp_path)
    model = verdict["model_results"]["model-a"]

    assert model["diagnostic_gate_d_pass"] is True
    assert model["diagnostic_gate_g6_pass"] is True
    assert model["scientific_gate_d_pass"] is False
    assert model["scientific_gate_g6_pass"] is False
    assert verdict["claim_eligible"] is False
    assert verdict["fixture"] is True
    assert verdict["pooled_universal_effect_reported"] is False


def test_reports_relation_value_and_hierarchy_null_for_h_w_and_v(tmp_path: Path) -> None:
    verdict = _run_fixture(tmp_path)
    relation = verdict["model_results"]["model-a"]["relation_beyond_surface"]

    assert set(relation["targets"]) == {"H", "W", "V"}
    for target in ("H", "W", "V"):
        assert relation["targets"][target]["locked_test_advantage"] > 0
        assert relation["targets"][target]["hierarchy_permutation_p_value"] <= 0.1
    assert relation["surface_baseline_is_complete"] is True


def test_context_linkage_requires_behavior_representation_and_causal_alignment(
    tmp_path: Path,
) -> None:
    verdict = _run_fixture(tmp_path, break_causal_for="model-a")
    model = verdict["model_results"]["model-a"]

    assert model["context_linkage"]["behavior_direction_pass"] is True
    assert model["context_linkage"]["representation_direction_pass"] is True
    assert model["context_linkage"]["causal_direction_pass"] is False
    assert model["context_linkage"]["coherent_three_way_linkage_pass"] is False
    assert model["diagnostic_gate_d_pass"] is False
    assert model["diagnostic_gate_g6_pass"] is False
    assert "geometry_alone_cannot_promote_mechanistic_claim" in model["claim_boundary"]


def test_heldout_lexicon_template_and_representation_transfer_are_separate(
    tmp_path: Path,
) -> None:
    verdict = _run_fixture(tmp_path)
    transfer = verdict["model_results"]["model-a"]["heldout_transfer"]

    assert set(transfer) >= {"lexicon_family", "template_family", "representation_family"}
    assert transfer["lexicon_family"]["pass"] is True
    assert transfer["template_family"]["pass"] is True
    assert transfer["representation_family"]["pass"] is True
    assert transfer["all_required_axes_pass"] is True


def test_reused_representation_family_fails_closed(tmp_path: Path) -> None:
    verdict = _run_fixture(tmp_path, reuse_locked_representation=True)
    model = verdict["model_results"]["model-a"]

    assert model["heldout_transfer"]["representation_family"]["pass"] is False
    assert model["diagnostic_gate_g6_pass"] is False
    assert any(
        "representation_family_not_disjoint" in error
        for error in model["validation_errors"]
    )


def test_models_are_analyzed_separately_and_one_failure_is_not_pooled_away(
    tmp_path: Path,
) -> None:
    verdict = _run_fixture(
        tmp_path,
        model_ids=("model-a", "model-b"),
        break_causal_for="model-b",
    )

    assert verdict["model_results"]["model-a"]["diagnostic_gate_g6_pass"] is True
    assert verdict["model_results"]["model-b"]["diagnostic_gate_g6_pass"] is False
    assert verdict["named_panel_conjunction"]["diagnostic_gate_g6_all_models_pass"] is False
    assert verdict["pooled_universal_effect_reported"] is False
    assert verdict["universal_effect_claim_allowed"] is False


def test_hash_mismatch_and_incomplete_model_metadata_fail_closed(tmp_path: Path) -> None:
    contract_path = _authorized_contract(tmp_path)
    inputs = _make_tables(tmp_path)
    manifest_path = _run_manifest(tmp_path, contract_path, inputs, fixture=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inputs"]["behavior"]["sha256"] = "f" * 64
    manifest["models"][0].pop("exact_revision")
    _write_json(manifest_path, manifest)

    verdict = analyze_gate_d_g6(contract_path, manifest_path, tmp_path)

    assert verdict["claim_eligible"] is False
    assert verdict["named_panel_conjunction"]["scientific_gate_d_all_models_pass"] is False
    assert any("behavior" in error and "hash" in error for error in verdict["validation_errors"])
    assert any("exact_revision" in error for error in verdict["validation_errors"])


def test_behavior_failure_cannot_be_rescued_by_representation_geometry(
    tmp_path: Path,
) -> None:
    verdict = _run_fixture(tmp_path, break_behavior_for="model-a")
    model = verdict["model_results"]["model-a"]

    assert model["context_linkage"]["representation_direction_pass"] is True
    assert model["relation_beyond_surface"]["pass"] is False
    assert model["diagnostic_gate_d_pass"] is False
    assert model["scientific_gate_d_pass"] is False


def test_cross_table_pairing_metadata_mismatch_fails_before_analysis(
    tmp_path: Path,
) -> None:
    contract_path = _authorized_contract(tmp_path)
    inputs = _make_tables(tmp_path)
    behavior_path, representation_path, causal_path = inputs
    representation = pd.read_csv(representation_path)
    representation.loc[0, "world_id"] = "wrong-world"
    representation.to_csv(representation_path, index=False)
    manifest_path = _run_manifest(
        tmp_path,
        contract_path,
        (behavior_path, representation_path, causal_path),
        fixture=True,
    )

    verdict = analyze_gate_d_g6(contract_path, manifest_path, tmp_path)

    assert "representation_behavior_metadata_mismatch:world_id" in verdict[
        "validation_errors"
    ]
    assert verdict["model_results"]["model-a"]["diagnostic_gate_d_pass"] is False

