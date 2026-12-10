from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_acl2027_gate_completion import (
    DEFAULT_PLAN,
    DEFAULT_PROGRAM_STATUS,
    DEFAULT_READINESS,
    DEFAULT_REGISTRY,
    build_audit,
    validate_report,
)

def current_report() -> dict:
    return build_audit(
        ROOT,
        ROOT / DEFAULT_PLAN,
        ROOT / DEFAULT_REGISTRY,
        ROOT / DEFAULT_READINESS,
        ROOT / DEFAULT_PROGRAM_STATUS,
    )


def test_current_gate_a_to_f_audit_is_fail_closed() -> None:
    report = current_report()
    assert validate_report(report) == []
    assert report["overall_status"] == "incomplete"
    assert report["scientific_gate_passes"] == []
    assert report["all_gates_complete"] is False


def test_gate_e_preserves_four_distinct_subgates() -> None:
    report = current_report()
    subgates = report["gates"]["E_external_validity"]["subgates"]
    assert set(subgates) == {
        "E1_decision_consequence",
        "E2_option_free_prediction",
        "E3_action_validity",
        "E4_transport",
    }
    assert subgates["E3_action_validity"]["status"] == (
        "contract_and_analyzer_complete_human_data_blocked"
    )
    assert subgates["E3_action_validity"]["runner_status"] == (
        "implemented_fail_closed_pending_inputs"
    )


def test_audit_rejects_false_gate_promotion() -> None:
    report = current_report()
    report["scientific_gate_passes"] = ["A_representation_value"]
    assert "no active scientific Gate A--F has authoritative pass evidence" in validate_report(report)


def test_historical_smokes_do_not_license_internal_claims() -> None:
    report = current_report()
    assert report["registry_summary"]["claim_eligible_internal_ids"] == []
    assert report["gates"]["C_exact_errors"]["evidence_facts"][
        "historical_smokes_superseded"
    ] is True


def test_gate_b_executor_is_complete_but_scientifically_dependency_blocked() -> None:
    report = current_report()
    gate = report["gates"]["B_basis_stability"]

    assert gate["status"] == "contract_and_analyzer_complete_dependency_blocked"
    assert gate["missing_executors"] == []
    assert gate["evidence_facts"]["matched_four_basis_contract_present"] is True
    assert gate["evidence_facts"]["cpu_tournament_analyzer_present"] is True
    assert gate["evidence_facts"]["correct_and_hidden_error_fidelity_separate"] is True
    assert gate["evidence_facts"]["fixture_success_can_pass_gate"] is False
    assert gate["evidence_facts"]["gate_a_passed"] is False
