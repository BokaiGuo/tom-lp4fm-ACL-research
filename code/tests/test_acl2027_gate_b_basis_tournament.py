from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_acl2027_gate_b_basis_tournament.py"
CONTRACT_PATH = (
    ROOT / "acl2027_workspace" / "gate_b_basis_tournament_contract_20261120.json"
)
SPEC = importlib.util.spec_from_file_location("gate_b_basis_tournament", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_contract() -> dict:
    contract = MODULE.load_json(CONTRACT_PATH)
    analysis = contract["analysis"]
    analysis["world_cluster_bootstrap_resamples"] = 100
    analysis["minimum_validation_worlds_per_basis_outcome"] = 4
    analysis["minimum_seeds"] = 2
    analysis["minimum_rewrite_families"] = 2
    analysis["minimum_stability_pairs_per_basis_outcome_comparison"] = 2
    return contract


def build_fixture(tmp_path: Path) -> tuple[dict, dict]:
    contract = _fixture_contract()
    split = tmp_path / "split.json"
    _write_json(
        split,
        {
            "test_labels_sealed": True,
            "disjoint_axes": ["world_id", "template_family", "lexicon_family"],
        },
    )
    gate_a = tmp_path / "gate_a.json"
    _write_json(
        gate_a,
        {
            "claim_eligible": True,
            "verdict": {"scientific_gate_pass": True},
        },
    )

    basis_manifests = []
    for basis in MODULE.BASES:
        basis_artifact = tmp_path / f"{basis}.basis.json"
        _write_json(basis_artifact, {"basis_id": basis, "fixture": True})
        activation = tmp_path / f"{basis}.activation.bin"
        activation.write_bytes(f"fixture activation {basis}".encode())
        metadata = tmp_path / f"{basis}.metadata.json"
        _write_json(
            metadata,
            {
                "schema_version": "activation_metadata_v1",
                "data_class": "fixture",
                "fixture": True,
                "mock_fallback_used": False,
                "model_id": "model-a",
                "model_revision": "revision-a",
                "tokenizer_sha256": "a" * 64,
                "precision": "bfloat16",
                "extraction_position": (
                    "final_query_token_before_any_candidate_continuation"
                ),
                "activation_row_count": 64,
                "prompt_manifest_sha256": "b" * 64,
            },
        )
        manifest = {
            "basis_id": basis,
            "basis_artifact_path": str(basis_artifact),
            "basis_artifact_sha256": _sha(basis_artifact),
            "activation_artifact_path": str(activation),
            "activation_artifact_sha256": _sha(activation),
            "activation_metadata_path": str(metadata),
            "activation_metadata_sha256": _sha(metadata),
            "model_id": "model-a",
            "model_revision": "revision-a",
            "tokenizer_sha256": "a" * 64,
            "precision": "bfloat16",
            "data_class": "fixture",
            "fixture": True,
            "mock_fallback_used": False,
            "target_model_weights_modified": False,
            "selection_split": "discovery",
            "tuning_split": "validation",
            "locked_test_used_for_selection_or_tuning": False,
            "selection_freeze_sha256": _sha(basis_artifact),
            "layer_scope": ["layer_08", "layer_12"],
            "causal_budget_units": 4,
            "effective_rank_or_scalar_units": 4,
            "discovery_prompt_count": 120,
            "intervention_compute_units": 64.0,
            "intervention_position": (
                "final_query_token_before_candidate_continuation"
            ),
            "alternative_equivalent_selection_count": 1,
        }
        basis_manifests.append(manifest)

    stability_records = []
    for basis in MODULE.BASES:
        for outcome in MODULE.OUTCOME_CLASSES:
            for comparison in MODULE.STABILITY_COMPARISONS:
                for pair in range(2):
                    stability_records.append(
                        {
                            "basis_id": basis,
                            "comparison_type": comparison,
                            "outcome_class": outcome,
                            "pair_id": f"{basis}-{outcome}-{comparison}-{pair}",
                            "split_used": MODULE.STABILITY_SPLITS[comparison],
                            "component_similarity": 0.9,
                            "functional_effect_correlation": 0.9,
                            "effect_sign_agreement": 1.0,
                            "source_artifact_sha256": hashlib.sha256(
                                f"{basis}:{outcome}:{comparison}:{pair}".encode()
                            ).hexdigest(),
                        }
                    )

    common_signature = MODULE.matched_budget_signature(basis_manifests[0])
    effect_rows = []
    for basis in MODULE.BASES:
        selection_sha = next(
            row["selection_freeze_sha256"]
            for row in basis_manifests
            if row["basis_id"] == basis
        )
        for outcome in MODULE.OUTCOME_CLASSES:
            observed = "queried_belief" if outcome == "correct" else "other_agent"
            for world_index in range(4):
                world = f"{outcome}-world-{world_index}"
                for rewrite_index in range(2):
                    rewrite = f"rewrite-{rewrite_index}"
                    for seed in range(2):
                        prompt_sha = hashlib.sha256(
                            f"{outcome}:{world}:{rewrite}:{seed}".encode()
                        ).hexdigest()
                        for arm in MODULE.ARMS:
                            selected = arm == "selected"
                            effect_rows.append(
                                {
                                    "basis_id": basis,
                                    "comparison_arm": arm,
                                    "outcome_class": outcome,
                                    "split": "validation",
                                    "world_id": world,
                                    "template_family": f"template-{outcome}",
                                    "lexicon_family": f"lexicon-{outcome}",
                                    "rewrite_family": rewrite,
                                    "seed": seed,
                                    "observed_winner": observed,
                                    "intervention_winner": (
                                        observed if selected else "different_winner"
                                    ),
                                    "exact_winner_match": int(selected),
                                    "effect_value": 1.0 if selected else 0.0,
                                    "selection_freeze_sha256": selection_sha,
                                    "budget_signature_sha256": common_signature,
                                    "layer_scope": ["layer_08", "layer_12"],
                                    "causal_budget_units": 4,
                                    "effective_rank_or_scalar_units": 4,
                                    "discovery_prompt_count": 120,
                                    "intervention_compute_units": 64.0,
                                    "intervention_position": (
                                        "final_query_token_before_candidate_continuation"
                                    ),
                                    "prompt_sha256": prompt_sha,
                                    "component_set_sha256": hashlib.sha256(
                                        f"{basis}:{arm}:{world}:{rewrite}:{seed}".encode()
                                    ).hexdigest(),
                                }
                            )

    run = {
        "schema_version": MODULE.RUN_SCHEMA_VERSION,
        "contract_sha256": _sha(CONTRACT_PATH),
        "fixture": True,
        "evidence_class": "software_validation_fixture",
        "mock_fallback_used": False,
        "authorization": {
            "scoring_authorized": True,
            "activation_extraction_authorized": True,
            "intervention_authorized": True,
            "external_timestamp": {
                "uri": "https://invalid.example/software-fixture",
                "timestamp_utc": "2026-11-20T00:00:00Z",
            },
        },
        "selection_frozen_before_analysis": True,
        "locked_test_labels_opened": False,
        "locked_test_rows_used": 0,
        "design_contract_path": str(
            ROOT / "acl2027_workspace" / "acl2027_inference_only_design_contract_20261120.json"
        ),
        "design_contract_sha256": _sha(
            ROOT / "acl2027_workspace" / "acl2027_inference_only_design_contract_20261120.json"
        ),
        "split_manifest_path": str(split),
        "split_manifest_sha256": _sha(split),
        "gate_a_decision": {"path": str(gate_a), "sha256": _sha(gate_a)},
        "basis_manifests": basis_manifests,
        "stability_records": stability_records,
        "effect_rows": effect_rows,
    }
    return contract, run


def analyze_fixture(tmp_path: Path) -> dict:
    contract, run = build_fixture(tmp_path)
    return MODULE.analyze_gate_b(
        contract,
        run,
        artifact_root=ROOT,
        contract_hash_verified=True,
    )


def test_fixture_exercises_diagnostics_but_cannot_pass_gate_b(tmp_path: Path) -> None:
    verdict = analyze_fixture(tmp_path)

    assert verdict["diagnostic_stable_bases"] == list(MODULE.BASES)
    assert verdict["scientific_gate_b_pass"] is False
    assert verdict["claim_eligible"] is False
    assert verdict["scientifically_licensed_stable_bases"] == []
    assert verdict["status"] == "fail_closed_unauthorized_or_fixture"
    assert "run_fixture_not_explicitly_false" in verdict["authorization"]["reasons"]
    assert verdict["basis_winner"] is None


def test_correct_and_hidden_error_fidelity_remain_separate(tmp_path: Path) -> None:
    verdict = analyze_fixture(tmp_path)
    for basis in MODULE.BASES:
        fidelity = verdict["basis_results"][basis]["separate_fidelity"]
        assert set(fidelity) == {"correct", "hidden_error"}
        assert fidelity["correct"]["exact_winner_fidelity"] == 1.0
        assert fidelity["hidden_error"]["exact_winner_fidelity"] == 1.0
        assert "pooled" not in fidelity
        assert verdict["basis_results"][basis]["unique_localization"][
            "supported"
        ] is False


def test_budget_mismatch_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["basis_manifests"][1]["causal_budget_units"] = 5
    run["basis_manifests"][1]["effective_rank_or_scalar_units"] = 5
    with pytest.raises(MODULE.InputValidationError, match="Matched basis budget"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_locked_test_effect_row_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["effect_rows"][0]["split"] = "locked_test"
    with pytest.raises(MODULE.InputValidationError, match="locked test remains sealed"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_missing_control_arm_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["effect_rows"] = [
        row
        for index, row in enumerate(run["effect_rows"])
        if not (index == 1 and row["comparison_arm"] == "random_same_layer")
    ]
    with pytest.raises(MODULE.InputValidationError, match="Incomplete matched controls"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_control_layer_budget_mismatch_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    control = next(
        row
        for row in run["effect_rows"]
        if row["comparison_arm"] == "random_same_layer"
    )
    control["layer_scope"] = ["layer_04", "layer_12"]
    with pytest.raises(MODULE.InputValidationError, match="unmatched layer/rank/compute"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_artifact_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["basis_manifests"][0]["activation_artifact_sha256"] = "0" * 64
    with pytest.raises(MODULE.InputValidationError, match="Hash mismatch"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_target_weight_modification_is_rejected(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["basis_manifests"][0]["target_model_weights_modified"] = True
    with pytest.raises(MODULE.InputValidationError, match="modified target-model weights"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_selection_stability_must_not_use_locked_test(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    run["stability_records"][0]["split_used"] = "locked_test"
    with pytest.raises(MODULE.InputValidationError, match="must use discovery"):
        MODULE.analyze_gate_b(contract, run, artifact_root=ROOT)


def test_permissive_fixture_contract_still_cannot_promote_fixture(tmp_path: Path) -> None:
    contract, run = build_fixture(tmp_path)
    contract["status"] = "externally_timestamped_and_authorized"
    contract["claim_eligible"] = True
    for field in (
        "scoring_authorized",
        "activation_extraction_authorized",
        "intervention_authorized",
    ):
        contract["authorization"][field] = True
    verdict = MODULE.analyze_gate_b(
        contract,
        run,
        artifact_root=ROOT,
        contract_hash_verified=True,
    )
    assert verdict["scientific_gate_b_pass"] is False
    assert any(
        reason.endswith("activation_fixture_not_false")
        for reason in verdict["authorization"]["reasons"]
    )
