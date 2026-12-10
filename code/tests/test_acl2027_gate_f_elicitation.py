from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "analyze_acl2027_gate_f_elicitation.py"
CONTRACT_PATH = ROOT / "acl2027_workspace" / "gate_f_elicitation_contract_20261120.json"
SPEC = importlib.util.spec_from_file_location("gate_f", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def authorized_contract(minimum: int = 20) -> dict:
    contract = MODULE.load_json(CONTRACT_PATH)
    contract["authorization"] = {
        "human_validation_gate_pass": True,
        "scoring_authorized": True,
        "reason": "fixture only",
    }
    contract["analysis"]["minimum_world_clusters_per_model_dataset_endpoint"] = minimum
    contract["analysis"]["bootstrap_resamples"] = 2000
    return contract


def result_rows(n: int, report_changes: set[int] | None = None) -> list[dict]:
    report_changes = report_changes or set()
    rows = []
    for index in range(n):
        baseline = index % 2
        for arm in MODULE.ARMS:
            outcome = baseline
            if arm == "belief_report_same_context" and index in report_changes:
                outcome = 1 - baseline
            digest = hashlib.sha256(f"prompt:{index}:{arm}".encode()).hexdigest()
            rows.append(
                {
                    "dataset_id": "dataset-a",
                    "model_id": "model-a",
                    "model_revision": "revision-a",
                    "world_id": f"world-{index:03d}",
                    "endpoint_id": "action_success",
                    "arm": arm,
                    "primary_success": outcome,
                    "world_semantics_sha256": "a" * 64,
                    "candidate_or_action_key_sha256": "b" * 64,
                    "prompt_sha256": digest,
                    "renderer_version": "renderer-v1",
                    "human_gold_verified": True,
                }
            )
    return rows


def results(rows: list[dict]) -> dict:
    return {
        "evidence_class": "human_validated_natural_four_arm_result",
        "human_validation_gate_pass": True,
        "scoring_authorized": True,
        "rows": rows,
    }


def test_shipped_contract_is_fail_closed() -> None:
    contract = MODULE.load_json(CONTRACT_PATH)
    with pytest.raises(ValueError, match="human validation"):
        MODULE.analyze(contract, results(result_rows(120)))


def test_exactly_equivalent_fixture_passes() -> None:
    verdict = MODULE.analyze(authorized_contract(), results(result_rows(40)))
    assert verdict["gate_f_pass"] is True
    assert verdict["cells"][0]["primary"]["risk_difference"] == 0


def test_report_first_shift_is_interface_conditional() -> None:
    verdict = MODULE.analyze(
        authorized_contract(),
        results(result_rows(40, report_changes=set(range(20)))),
    )
    assert verdict["gate_f_pass"] is False
    assert verdict["cells"][0]["interpretation"] == "interface_conditional_intervention"


def test_invariant_change_fails_closed() -> None:
    rows = result_rows(20)
    rows[1] = copy.deepcopy(rows[1])
    rows[1]["world_semantics_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="Invariant world_semantics_sha256"):
        MODULE.analyze(authorized_contract(), results(rows))
