from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_acl2027_gate_e_conjunction import (
    MANIFEST_SCHEMA,
    SUBGATES,
    build_gate_e_verdict,
    canonical_sha256,
    sha256,
    validate_contract,
)


CHECKED_CONTRACT = (
    ROOT / "acl2027_workspace/gate_e_conjunction_contract_20261120.json"
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_evidence(root: Path, name: str, value: str) -> dict[str, str]:
    path = root / name
    path.write_text(value, encoding="utf-8")
    return {"path": name, "sha256": sha256(path)}


def make_artifact(
    gate: str,
    contract: dict[str, Any],
    boundary: dict[str, Any],
    inputs: dict[str, dict[str, str]],
    dependencies: dict[str, dict[str, str]],
    *,
    declared_pass: bool = True,
    evidence_mismatch: bool = False,
    claim_eligible: bool = True,
    fixture: bool = False,
    human_gate_pass: bool = True,
) -> dict[str, Any]:
    spec = contract["subgates"][gate]
    artifact: dict[str, Any] = {
        "artifact_type": spec["artifact_type"],
        "evidence_class": (
            "wrong_evidence_class" if evidence_mismatch else spec["evidence_class"]
        ),
        "claim_eligible": claim_eligible,
        "fixture": fixture,
        "target_model_parameters_updated": False,
        "renderer_model_boundary_verified": True,
        spec["pass_field"]: declared_pass,
        "study_boundary": boundary,
        "study_boundary_sha256": canonical_sha256(boundary),
        "evaluated_model_ids": sorted(
            model["model_id"] for model in boundary["model_panel"]["models"]
        ),
        "input_artifacts": inputs,
        "dependencies": dependencies,
    }
    if spec["decision_field"]:
        artifact[spec["decision_field"]] = (
            spec["pass_decision"] if declared_pass else f"{gate.lower()}_failed"
        )
    if gate == "E1":
        artifact["genuine_human_validation"] = {
            "decision": (
                "natural_candidate_human_validity_gate_pass"
                if human_gate_pass
                else "natural_candidate_human_validity_gate_fail"
            ),
            "gate_pass": human_gate_pass,
            "genuine_independent_humans": human_gate_pass,
            "independent_annotators": 2,
            "human_adjudicators": 1,
            "provenance_cohen_kappa": 0.86,
            "insertion_validity_agreement": 0.84,
            "gate_artifact_sha256": boundary["natural_data"][
                "human_validation_gate_sha256"
            ],
        }
    if gate == "E4":
        artifact["transport_boundary"] = {
            "renderer_interface_boundary_predeclared": True,
            "model_family_boundary_predeclared": True,
            "renderer_hash_match": True,
            "interface_transport_pass": True,
            "model_family_transport_pass": True,
            "primary_renderer_sha256": boundary["renderer"]["renderer_sha256"],
            "tested_interfaces": [
                {
                    "interface_id": "offline_sequence_scoring",
                    "renderer_sha256": boundary["renderer"]["renderer_sha256"],
                },
                {
                    "interface_id": "option_free_generation",
                    "renderer_sha256": "a" * 64,
                },
            ],
            "evaluated_model_families": sorted(
                {model["model_family"] for model in boundary["model_panel"]["models"]}
            ),
            "boundary_manifest_sha256": inputs["transport_boundary_manifest"][
                "sha256"
            ],
        }
    return artifact


def build_fixture(
    root: Path,
    *,
    contract_authorized: bool,
    manifest_fixture: bool,
    declared_fail_gate: str | None = None,
    evidence_mismatch_gate: str | None = None,
    claim_ineligible_gate: str | None = None,
    artifact_fixture_gate: str | None = None,
    human_gate_pass: bool = True,
    boundary_mismatch_gate: str | None = None,
    dependency_mismatch_gate: str | None = None,
    input_hash_mismatch_gate: str | None = None,
) -> tuple[Path, Path]:
    contract = json.loads(CHECKED_CONTRACT.read_text(encoding="utf-8"))
    if contract_authorized:
        contract["status"] = "externally_timestamped_active"
        contract["authorization"] = {
            "scientific_gate_pass_authorized": True,
            "external_timestamp": {
                "kind": "unit_test_fixture",
                "uri": "https://invalid.example/gate-e-test",
                "timestamp_utc": "2026-11-20T00:00:00Z",
            },
            "reason": "unit test only",
        }
    contract_path = root / "contract.json"
    write_json(contract_path, contract)

    human_gate = write_evidence(root, "human_gate.json", "human gate\n")
    candidate_key = write_evidence(root, "candidate_key.csv", "candidate,key\n")
    adjudication = write_evidence(root, "adjudication.json", "adjudication\n")
    renderer = write_evidence(root, "renderer.json", "renderer\n")
    model_panel = write_evidence(root, "model_panel.json", "model panel\n")
    e2_source = write_evidence(root, "e2_source.csv", "option free\n")
    e3_source = write_evidence(root, "e3_source.csv", "action endpoint\n")
    transport_manifest = write_evidence(
        root, "transport_boundary_manifest.json", "transport boundary\n"
    )

    boundary = {
        "renderer": {
            "renderer_id": "natural_candidate_renderer",
            "renderer_version": "v1",
            "renderer_sha256": renderer["sha256"],
            "prompt_schema_sha256": "1" * 64,
        },
        "model_panel": {
            "panel_id": "frozen-two-family-panel",
            "panel_sha256": model_panel["sha256"],
            "models": [
                {
                    "model_id": "model-a",
                    "model_family": "family-a",
                    "exact_revision": "revision-a",
                    "config_sha256": "2" * 64,
                    "tokenizer_sha256": "3" * 64,
                },
                {
                    "model_id": "model-b",
                    "model_family": "family-b",
                    "exact_revision": "revision-b",
                    "config_sha256": "4" * 64,
                    "tokenizer_sha256": "5" * 64,
                },
            ],
        },
        "natural_data": {
            "candidate_key_sha256": candidate_key["sha256"],
            "human_validation_gate_sha256": human_gate["sha256"],
            "adjudication_sha256": adjudication["sha256"],
            "dataset_ids": ["FANToM", "OpenToM"],
        },
    }
    common_inputs = {
        "renderer": renderer,
        "model_panel": model_panel,
    }
    input_sets = {
        "E1": {
            **common_inputs,
            "human_validation_gate": human_gate,
            "candidate_key": candidate_key,
            "adjudication": adjudication,
        },
        "E2": {**common_inputs, "option_free_prediction_table": e2_source},
        "E3": {**common_inputs, "action_result_table": e3_source},
        "E4": {
            **common_inputs,
            "transport_boundary_manifest": transport_manifest,
        },
    }
    if input_hash_mismatch_gate:
        first_role = next(iter(input_sets[input_hash_mismatch_gate]))
        input_sets[input_hash_mismatch_gate][first_role] = {
            **input_sets[input_hash_mismatch_gate][first_role],
            "sha256": "0" * 64,
        }

    artifact_paths: dict[str, Path] = {}
    artifact_hashes: dict[str, str] = {}
    for gate in SUBGATES:
        gate_boundary = copy.deepcopy(boundary)
        if boundary_mismatch_gate == gate:
            gate_boundary["renderer"]["renderer_version"] = "mismatched-v2"
        dependencies = {
            dependency: {"artifact_sha256": artifact_hashes[dependency]}
            for dependency in contract["subgates"][gate]["dependencies"]
        }
        if dependency_mismatch_gate == gate and dependencies:
            first_dependency = next(iter(dependencies))
            dependencies[first_dependency]["artifact_sha256"] = "f" * 64
        artifact = make_artifact(
            gate,
            contract,
            gate_boundary,
            input_sets[gate],
            dependencies,
            declared_pass=declared_fail_gate != gate,
            evidence_mismatch=evidence_mismatch_gate == gate,
            claim_eligible=claim_ineligible_gate != gate,
            fixture=artifact_fixture_gate == gate,
            human_gate_pass=human_gate_pass,
        )
        path = root / f"{gate.lower()}_verdict.json"
        write_json(path, artifact)
        artifact_paths[gate] = path
        artifact_hashes[gate] = sha256(path)

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "status": "frozen_gate_e_input_manifest",
        "contract_sha256": sha256(contract_path),
        "fixture": manifest_fixture,
        "scientific_gate_evaluation_authorized": True,
        "external_timestamp": {
            "kind": "unit_test_fixture",
            "uri": "https://invalid.example/gate-e-inputs",
            "timestamp_utc": "2026-11-20T00:00:00Z",
        },
        "subgate_artifacts": {
            gate: {
                "path": artifact_paths[gate].name,
                "sha256": artifact_hashes[gate],
            }
            for gate in SUBGATES
        },
        "expected_boundary_hashes": {
            "study_boundary_sha256": canonical_sha256(boundary),
            "renderer_sha256": boundary["renderer"]["renderer_sha256"],
            "model_panel_sha256": boundary["model_panel"]["panel_sha256"],
        },
    }
    manifest_path = root / "input_manifest.json"
    write_json(manifest_path, manifest)
    return contract_path, manifest_path


def test_checked_in_contract_is_structurally_valid_but_not_authorized() -> None:
    contract = json.loads(CHECKED_CONTRACT.read_text(encoding="utf-8"))
    assert validate_contract(contract) == []
    assert contract["authorization"]["scientific_gate_pass_authorized"] is False
    assert contract["authorization"]["external_timestamp"] is None


def test_all_four_valid_subgate_conjuncts_still_cannot_pass_fixture_manifest(
    tmp_path: Path,
) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert result["all_four_subgates_reported_separately"] is True
    assert set(result["subgates"]) == set(SUBGATES)
    assert result["all_four_subgate_conjuncts_pass"] is True
    assert result["input_manifest"]["authorization"]["authorized"] is False
    assert result["gate_e_pass"] is False
    assert result["claim_eligible"] is False


def test_checked_in_untimestamped_contract_forces_fail_closed(tmp_path: Path) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=False,
        manifest_fixture=False,
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert result["all_four_subgate_conjuncts_pass"] is True
    assert result["contract"]["authorization"]["authorized"] is False
    assert result["gate_e_pass"] is False


def test_one_failed_subgate_breaks_conjunction_and_downstream_dependency(
    tmp_path: Path,
) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
        declared_fail_gate="E2",
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert result["subgates"]["E1"]["subgate_conjunct_pass"] is True
    assert result["subgates"]["E2"]["subgate_conjunct_pass"] is False
    assert result["subgates"]["E3"]["subgate_conjunct_pass"] is True
    assert result["subgates"]["E4"]["dependencies_satisfied"] is False
    assert result["subgates"]["E4"]["subgate_conjunct_pass"] is False
    assert result["gate_e_pass"] is False


def test_human_gate_failure_blocks_e1_e2_e3_and_e4(tmp_path: Path) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
        human_gate_pass=False,
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert "human_validation_gate_not_passed" in result["subgates"]["E1"][
        "validation_errors"
    ]
    assert all(
        result["subgates"][gate]["subgate_conjunct_pass"] is False
        for gate in SUBGATES
    )


def test_hash_and_dependency_mismatches_fail_closed(tmp_path: Path) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
        dependency_mismatch_gate="E2",
        input_hash_mismatch_gate="E3",
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert "dependency_hash_mismatch:E1" in result["subgates"]["E2"][
        "validation_errors"
    ]
    assert any(
        error.startswith("input_artifact_hash_or_existence_failure:")
        for error in result["subgates"]["E3"]["validation_errors"]
    )
    assert result["gate_e_pass"] is False


def test_evidence_claim_and_fixture_checks_are_independent(tmp_path: Path) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
        evidence_mismatch_gate="E1",
        claim_ineligible_gate="E2",
        artifact_fixture_gate="E3",
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert "evidence_class_mismatch" in result["subgates"]["E1"][
        "validation_errors"
    ]
    assert "claim_eligible_not_true" in result["subgates"]["E2"][
        "validation_errors"
    ]
    assert "artifact_fixture_must_be_false" in result["subgates"]["E3"][
        "validation_errors"
    ]


def test_renderer_boundary_mismatch_is_reported_for_all_four_subgates(
    tmp_path: Path,
) -> None:
    contract, manifest = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
        boundary_mismatch_gate="E3",
    )
    result = build_gate_e_verdict(contract, manifest, tmp_path)

    assert result["study_boundary"]["pass"] is False
    assert all(
        "shared_study_boundary_mismatch"
        in result["subgates"][gate]["validation_errors"]
        for gate in SUBGATES
    )
    assert result["gate_e_pass"] is False


def test_missing_subgate_artifact_preserves_four_separate_reports(
    tmp_path: Path,
) -> None:
    contract, manifest_path = build_fixture(
        tmp_path,
        contract_authorized=True,
        manifest_fixture=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["subgate_artifacts"]["E3"] = {
        "path": "missing_e3.json",
        "sha256": "0" * 64,
    }
    write_json(manifest_path, manifest)
    result = build_gate_e_verdict(contract, manifest_path, tmp_path)

    assert set(result["subgates"]) == set(SUBGATES)
    assert "manifest_artifact_hash_or_existence_failure" in result["subgates"][
        "E3"
    ]["validation_errors"]
    assert result["subgates"]["E3"]["subgate_conjunct_pass"] is False
    assert result["gate_e_pass"] is False
