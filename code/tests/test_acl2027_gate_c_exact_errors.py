from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

SOURCE_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_REPO_ROOT))

from scripts import analyze_acl2027_gate_c_exact_errors as gate_c  # noqa: E402


CHECKED_IN_CONTRACT = (
    SOURCE_REPO_ROOT / "acl2027_workspace/gate_c_exact_error_contract_20261120.json"
)
CHECKED_IN_DESIGN = (
    SOURCE_REPO_ROOT
    / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
)
CHECKED_IN_POWER = (
    SOURCE_REPO_ROOT / "results/acl2027/gate_c_power_draft_20261120/power_plan.json"
)
CHECKED_IN_SPLIT = (
    SOURCE_REPO_ROOT
    / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
)


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _file_record(root: Path, path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": gate_c.sha256(path),
        **extra,
    }


def _positive_rows(selection_hash: str, component_hash: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    controls = ["random_same_layer", "high_activation", "magnitude_matched"]
    for world_index in range(180):
        world_id = f"locked-world-{world_index:03d}"
        world_hash = hashlib.sha256(f"semantics:{world_id}".encode()).hexdigest()
        for outcome in ("correct", "hidden_error"):
            target = "belief_location" if outcome == "correct" else "reality_location"
            target_type = "queried_belief" if outcome == "correct" else "reality"
            prompt_hash = hashlib.sha256(
                f"prompt:{world_id}:{outcome}".encode()
            ).hexdigest()
            for control in controls:
                control_winner = target if outcome == "correct" else "other_location"
                rows.append(
                    {
                        "model_id": "Qwen/Qwen2.5-7B-Instruct",
                        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
                        "world_id": world_id,
                        "split": "locked_test",
                        "template_family": "locked_template_family",
                        "lexicon_family": "locked_lexicon_family",
                        "rewrite_family": "heldout_rewrite_1",
                        "heldout_rewrite_family": True,
                        "outcome_class": outcome,
                        "comparison_control": control,
                        "target_winner": target,
                        "target_winner_type": target_type,
                        "matched_post_winner": target,
                        "control_post_winner": control_winner,
                        "matched_exact_agreement": True,
                        "control_exact_agreement": outcome == "correct",
                        "prompt_sha256": prompt_hash,
                        "world_semantics_sha256": world_hash,
                        "component_set_sha256": component_hash,
                        "selection_freeze_sha256": selection_hash,
                        "intervention_position": (
                            "final_query_token_before_candidate_continuation"
                        ),
                    }
                )
    return pd.DataFrame(rows)


@dataclass
class GateCCase:
    root: Path
    contract_path: Path
    contract: dict[str, Any]
    manifest: dict[str, Any]
    rows_path: Path
    frame: pd.DataFrame
    component_path: Path
    component_payload: dict[str, Any]

    def sync_rows(self) -> None:
        self.frame.to_json(self.rows_path, orient="records", lines=True)
        self.manifest["rows_artifact"] = _file_record(self.root, self.rows_path)

    def sync_component(self) -> None:
        _write(self.component_path, _json_bytes(self.component_payload))
        record = self.manifest["component_selection"]
        record["sha256"] = gate_c.sha256(self.component_path)

    def result(self) -> dict[str, Any]:
        self.sync_rows()
        return gate_c.analyze(
            self.frame,
            self.contract,
            self.manifest,
            self.rows_path,
            contract_path=self.contract_path,
        )


@pytest.fixture
def gate_c_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GateCCase:
    contract_path = (
        tmp_path / "acl2027_workspace/gate_c_exact_error_contract_20261120.json"
    )
    design_path = (
        tmp_path
        / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
    )
    power_path = tmp_path / "results/acl2027/gate_c_power_draft_20261120/power_plan.json"
    split_path = (
        tmp_path
        / "runs/acl2027_fresh_controlled_corpus_draft_20261120/world_split_manifest.jsonl"
    )
    _write(contract_path, CHECKED_IN_CONTRACT.read_bytes())
    _write(design_path, CHECKED_IN_DESIGN.read_bytes())
    _write(power_path, CHECKED_IN_POWER.read_bytes())
    _write(split_path, CHECKED_IN_SPLIT.read_bytes())
    monkeypatch.setattr(gate_c, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate_c, "DEFAULT_CONTRACT", contract_path)
    monkeypatch.setattr(gate_c, "DEFAULT_DESIGN", design_path)

    def deterministic_bootstrap(
        world_differences: pd.Series,
        *,
        resamples: int,
        seed: int,
        confidence: float,
    ) -> dict[str, Any]:
        mean = float(world_differences.mean())
        return {
            "n_worlds": int(len(world_differences)),
            "mean": mean,
            "one_sided_ci_low": mean,
            "confidence": confidence,
            "resamples": resamples,
            "seed": seed,
        }

    monkeypatch.setattr(gate_c, "_bootstrap_summary", deterministic_bootstrap)

    selection_hash = "a" * 64
    component_hash = "b" * 64
    component_path = tmp_path / "artifacts/component_selection.json"
    component_payload = {
        "selection_freeze_sha256": selection_hash,
        "component_set_sha256": component_hash,
        "frozen_before_locked_test": True,
        "locked_test_used_for_selection_or_tuning": False,
        "heldout_rewrite_families": ["heldout_rewrite_1"],
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    }
    _write(component_path, _json_bytes(component_payload))

    gate_a_path = tmp_path / "artifacts/gate_a.json"
    gate_b_path = tmp_path / "artifacts/gate_b.json"
    _write(gate_a_path, _json_bytes({"scientific_gate_pass": True}))
    _write(gate_b_path, _json_bytes({"scientific_gate_b_pass": True}))

    frame = _positive_rows(selection_hash, component_hash)
    rows_path = tmp_path / "artifacts/gate_c_rows.jsonl"
    frame.to_json(rows_path, orient="records", lines=True)
    component_record = _file_record(
        tmp_path,
        component_path,
        frozen_before_locked_test=True,
        locked_test_used_for_selection_or_tuning=False,
        selection_freeze_sha256=selection_hash,
        component_set_sha256=component_hash,
        heldout_rewrite_families=["heldout_rewrite_1"],
    )
    manifest: dict[str, Any] = {
        "schema_version": gate_c.RUN_SCHEMA,
        "status": "externally_timestamped_and_authorized",
        "evidence_class": gate_c.REAL_EVIDENCE_CLASS,
        "claim_eligible": True,
        "fixture": True,
        "mock_fallback_used": False,
        "external_timestamp": {
            "kind": "external_registry",
            "uri": "https://example.org/immutable-registration/abc123",
            "timestamp_utc": "2026-11-20T00:00:00Z",
        },
        "scoring_authorized": True,
        "intervention_authorized": True,
        "gate_c_contract_sha256": gate_c.sha256(contract_path),
        "design_contract_sha256": gate_c.sha256(design_path),
        "gate_a_decision": _file_record(
            tmp_path, gate_a_path, scientific_pass=True
        ),
        "gate_b_decision": _file_record(
            tmp_path, gate_b_path, scientific_pass=True
        ),
        "component_selection": component_record,
        "split_manifest": _file_record(tmp_path, split_path),
        "rows_artifact": _file_record(tmp_path, rows_path),
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "tokenizer_sha256": "c" * 64,
        "precision": "bfloat16",
        "no_grad_or_inference_mode": True,
        "pre_run_weight_fingerprint": "d" * 64,
        "post_run_weight_fingerprint": "d" * 64,
        "parameter_update_count": 0,
        "baseline_replay": {
            "rows": 360,
            "winner_matches": 360,
            "max_abs_logprob_difference": 0.0,
        },
        "self_patch_identity": {
            "rows": 360,
            "winner_matches": 360,
            "max_abs_logprob_difference": 0.0,
        },
    }
    return GateCCase(
        root=tmp_path,
        contract_path=contract_path,
        contract=gate_c.load_json(contract_path),
        manifest=manifest,
        rows_path=rows_path,
        frame=frame,
        component_path=component_path,
        component_payload=component_payload,
    )


def test_checked_in_contract_is_valid() -> None:
    assert gate_c.validate_contract(gate_c.load_json(CHECKED_IN_CONTRACT)) == []


def test_contract_cannot_substitute_an_arbitrary_self_hashed_split() -> None:
    contract = gate_c.load_json(CHECKED_IN_CONTRACT)
    contract["dependencies"]["locked_split_manifest"] = copy.deepcopy(
        contract["analysis"]["power_plan"]
    )

    assert "contract_dependencies_locked_split_manifest_drift" in gate_c.validate_contract(
        contract
    )


def test_contract_cannot_substitute_an_arbitrary_self_hashed_design() -> None:
    contract = gate_c.load_json(CHECKED_IN_CONTRACT)
    contract["dependencies"]["design_contract"] = copy.deepcopy(
        contract["analysis"]["power_plan"]
    )

    assert "contract_dependencies_design_contract_drift" in gate_c.validate_contract(
        contract
    )


def test_positive_numerical_fixture_can_diagnose_but_never_scientifically_pass(
    gate_c_case: GateCCase,
) -> None:
    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is True
    assert result["scientific_gate_c_pass"] is False
    assert result["claim_eligible"] is False
    assert "fixture_cannot_pass_gate_c" in result["authorization"]["reasons"]


def test_missing_any_of_three_controls_fails_closed(gate_c_case: GateCCase) -> None:
    gate_c_case.frame = gate_c_case.frame[
        gate_c_case.frame["comparison_control"] != "magnitude_matched"
    ].copy()

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "rows_must_contain_exact_three_control_families" in result["input_audit"][
        "row_validation_reasons"
    ]


def test_fewer_than_180_worlds_per_outcome_fails_closed(gate_c_case: GateCCase) -> None:
    gate_c_case.frame = gate_c_case.frame[
        gate_c_case.frame["world_id"] != "locked-world-179"
    ].copy()

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "insufficient_worlds:correct:179<180" in result["input_audit"][
        "row_validation_reasons"
    ]
    assert "insufficient_worlds:hidden_error:179<180" in result["input_audit"][
        "row_validation_reasons"
    ]


def test_declared_agreement_must_match_winner_identity(gate_c_case: GateCCase) -> None:
    gate_c_case.frame.loc[0, "matched_exact_agreement"] = False

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "matched_exact_agreement_does_not_match_winners" in result["input_audit"][
        "row_validation_reasons"
    ]


def test_correct_and_hidden_error_may_not_be_merged(gate_c_case: GateCCase) -> None:
    gate_c_case.frame.loc[
        gate_c_case.frame["outcome_class"] == "hidden_error", "outcome_class"
    ] = "correct"

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "rows_must_contain_exact_correct_and_hidden_error_classes" in result[
        "input_audit"
    ]["row_validation_reasons"]


def test_selection_hash_must_match_frozen_selection_artifact(
    gate_c_case: GateCCase,
) -> None:
    drifted = "e" * 64
    gate_c_case.frame["selection_freeze_sha256"] = drifted
    gate_c_case.manifest["component_selection"]["selection_freeze_sha256"] = drifted

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert (
        "component_selection_artifact_selection_freeze_sha256_mismatch"
        in result["authorization"]["reasons"]
    )


def test_weight_fingerprint_change_is_rejected(gate_c_case: GateCCase) -> None:
    gate_c_case.manifest["post_run_weight_fingerprint"] = "e" * 64

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert "target_model_weight_fingerprint_changed" in result["authorization"][
        "reasons"
    ]


def test_parameter_update_is_rejected(gate_c_case: GateCCase) -> None:
    gate_c_case.manifest["parameter_update_count"] = 1

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert "target_model_parameter_updates_detected" in result["authorization"][
        "reasons"
    ]


def test_self_patch_failure_blocks_diagnostic_and_scientific_pass(
    gate_c_case: GateCCase,
) -> None:
    gate_c_case.manifest["self_patch_identity"]["max_abs_logprob_difference"] = 0.01

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert result["scientific_gate_c_pass"] is False
    assert "self_patch_identity_failed" in result["authorization"]["reasons"]


def test_threshold_equality_is_strictly_not_a_pass(gate_c_case: GateCCase) -> None:
    rows: list[dict[str, Any]] = []
    for outcome in ("correct", "hidden_error"):
        for control in gate_c_case.contract["input_contract"]["matched_controls"]:
            for rewrite_index in range(20):
                difference_one = outcome == "hidden_error" and rewrite_index == 0
                rows.append(
                    {
                        "world_id": "one-world",
                        "rewrite_family": f"rewrite-{rewrite_index:02d}",
                        "outcome_class": outcome,
                        "comparison_control": control,
                        "matched_exact_agreement": difference_one,
                        "control_exact_agreement": False,
                    }
                )
    summary = gate_c.summarize_subset(
        pd.DataFrame(rows),
        gate_c_case.contract,
        require_minimum_worlds=1,
        label="strict-boundary",
    )

    for control in gate_c_case.contract["input_contract"]["matched_controls"]:
        hidden = summary["outcomes"]["hidden_error"][control]
        assert hidden["one_sided_ci_low"] == pytest.approx(0.05)
        assert hidden["pass"] is False
    assert summary["all_required_cells_pass"] is False


def test_heldout_rewrite_family_is_required(gate_c_case: GateCCase) -> None:
    gate_c_case.frame["heldout_rewrite_family"] = False

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert result["heldout_rewrite_families_passing"] == []
    assert "heldout_rewrite_families_do_not_match_frozen_selection" in result[
        "input_audit"
    ]["row_validation_reasons"]


def test_heldout_marker_cannot_select_rows_within_a_rewrite_family(
    gate_c_case: GateCCase,
) -> None:
    gate_c_case.frame.loc[0, "heldout_rewrite_family"] = False

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "heldout_rewrite_family_marker_must_be_constant_within_rewrite_family" in result[
        "input_audit"
    ]["row_validation_reasons"]


def test_manifest_must_bind_exact_gate_c_contract_hash(gate_c_case: GateCCase) -> None:
    gate_c_case.manifest["gate_c_contract_sha256"] = "0" * 64

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert "gate_c_contract_sha256_mismatch" in result["authorization"]["reasons"]


def test_in_memory_contract_must_match_the_hashed_contract_file(
    gate_c_case: GateCCase,
) -> None:
    gate_c_case.contract["scientific_role"] = "mutated after hashing"

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert "contract_payload_does_not_match_contract_path" in result["authorization"][
        "reasons"
    ]


def test_analyzed_rows_must_match_the_hashed_rows_artifact(
    gate_c_case: GateCCase,
) -> None:
    gate_c_case.sync_rows()
    gate_c_case.frame.loc[0, "control_post_winner"] = "changed_after_hashing"

    result = gate_c.analyze(
        gate_c_case.frame,
        gate_c_case.contract,
        gate_c_case.manifest,
        gate_c_case.rows_path,
        contract_path=gate_c_case.contract_path,
    )

    assert result["diagnostic_thresholds_pass"] is False
    assert "rows_payload_does_not_match_rows_artifact" in result["input_audit"][
        "row_validation_reasons"
    ]


def test_split_manifest_must_match_contract_frozen_path_and_hash(
    gate_c_case: GateCCase,
) -> None:
    unrelated = gate_c_case.root / "artifacts/unrelated_split.json"
    _write(unrelated, _json_bytes({"not": "the frozen split"}))
    gate_c_case.manifest["split_manifest"] = _file_record(
        gate_c_case.root, unrelated
    )

    result = gate_c_case.result()

    assert result["scientific_gate_c_pass"] is False
    assert "split_manifest_does_not_match_frozen_contract" in result[
        "authorization"
    ]["reasons"]


def test_missing_identity_records_cannot_pass_diagnostic_vacuously(
    gate_c_case: GateCCase,
) -> None:
    del gate_c_case.manifest["baseline_replay"]
    del gate_c_case.manifest["self_patch_identity"]

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "baseline_replay_missing" in result["authorization"]["reasons"]
    assert "self_patch_identity_missing" in result["authorization"]["reasons"]


def test_paired_controls_cannot_change_matched_winner_or_target(
    gate_c_case: GateCCase,
) -> None:
    first_world = gate_c_case.frame["world_id"] == "locked-world-000"
    first_outcome = gate_c_case.frame["outcome_class"] == "hidden_error"
    one_control = gate_c_case.frame["comparison_control"] == "random_same_layer"
    gate_c_case.frame.loc[
        first_world & first_outcome & one_control, "matched_post_winner"
    ] = "different_matched_result"
    gate_c_case.frame.loc[
        first_world & first_outcome & one_control, "matched_exact_agreement"
    ] = False

    result = gate_c_case.result()

    assert result["diagnostic_thresholds_pass"] is False
    assert "paired_controls_disagree:matched_post_winner" in result["input_audit"][
        "row_validation_reasons"
    ]

