from __future__ import annotations

import copy
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_acl2027_inference_only_design_contract import (  # noqa: E402
    load_contract,
    validate_contract,
)
from scripts.build_acl2027_inference_only_design_contract import (  # noqa: E402
    refresh_contract,
    render_contract,
)


CONTRACT_PATH = (
    REPO_ROOT
    / "acl2027_workspace/acl2027_inference_only_design_contract_20261120.json"
)


def contract() -> dict:
    return load_contract(CONTRACT_PATH)


def logical_errors(payload: dict) -> list[str]:
    return validate_contract(payload, REPO_ROOT, verify_hashes=False)


def test_checked_in_contract_passes_with_hash_verification() -> None:
    assert validate_contract(contract(), REPO_ROOT, verify_hashes=True) == []


def test_builder_is_idempotent_on_current_contract() -> None:
    payload = contract()
    assert render_contract(refresh_contract(payload, REPO_ROOT)) == render_contract(payload)


def test_builder_refreshes_a_stale_registry_hash() -> None:
    payload = contract()
    payload["registry"]["sha256"] = "0" * 64
    refreshed = refresh_contract(payload, REPO_ROOT)
    assert refreshed["registry"]["sha256"] == contract()["registry"]["sha256"]


def test_builder_refuses_to_authorize_scoring() -> None:
    payload = contract()
    payload["claim_policy"]["scoring_authorized"] = True
    try:
        refresh_contract(payload, REPO_ROOT)
    except ValueError as exc:
        assert "scoring_authorized" in str(exc)
    else:
        raise AssertionError("builder accepted scoring authorization")


def test_builder_refuses_external_timestamp_fabrication() -> None:
    payload = contract()
    payload["claim_policy"]["external_timestamp"] = "2026-11-20T00:00:00Z"
    try:
        refresh_contract(payload, REPO_ROOT)
    except ValueError as exc:
        assert "external registration" in str(exc)
    else:
        raise AssertionError("builder accepted a fabricated external timestamp")


def test_builder_refuses_checkpoint_identity_drift() -> None:
    payload = contract()
    payload["models"]["checkpoints"][0]["revision"] = "different-revision"
    try:
        refresh_contract(payload, REPO_ROOT)
    except ValueError as exc:
        assert "identity mismatch" in str(exc)
    else:
        raise AssertionError("builder accepted checkpoint revision drift")


def test_unknown_top_level_field_fails() -> None:
    payload = contract()
    payload["posthoc_result"] = "positive"
    assert any("unknown fields" in error for error in logical_errors(payload))


def test_unknown_nested_field_fails() -> None:
    payload = contract()
    payload["scoring_contract"]["posthoc_override"] = True
    assert any("scoring_contract has unknown fields" in error for error in logical_errors(payload))


def test_contract_cannot_claim_preregistration() -> None:
    payload = contract()
    payload["status"] = "externally_preregistered"
    payload["claim_policy"]["registration_status"] = "preregistered"
    errors = logical_errors(payload)
    assert any("draft_frozen_locally" in error for error in errors)
    assert any("never been preregistered" in error for error in errors)


def test_external_timestamp_cannot_be_fabricated() -> None:
    payload = contract()
    payload["claim_policy"]["external_timestamp"] = "2026-11-20T00:00:00Z"
    assert any("external_timestamp must be null" in error for error in logical_errors(payload))


def test_pretraining_is_rejected() -> None:
    payload = contract()
    payload["scope"]["pretraining_allowed"] = True
    assert any("pretraining_allowed must be false" in error for error in logical_errors(payload))


def test_fine_tuning_is_rejected() -> None:
    payload = contract()
    payload["scope"]["fine_tuning_allowed"] = True
    assert any("fine_tuning_allowed must be false" in error for error in logical_errors(payload))


def test_lora_is_rejected() -> None:
    payload = contract()
    payload["scope"]["lora_or_adapter_training_allowed"] = True
    assert any("lora_or_adapter_training_allowed must be false" in error for error in logical_errors(payload))


def test_weight_editing_is_rejected() -> None:
    payload = contract()
    payload["scope"]["weight_editing_allowed"] = True
    assert any("weight_editing_allowed must be false" in error for error in logical_errors(payload))


def test_checkpoint_substitution_is_rejected() -> None:
    payload = contract()
    payload["models"]["checkpoints"][0]["substitution_allowed"] = True
    assert any("prohibit substitution" in error for error in logical_errors(payload))


def test_validator_rejects_checkpoint_revision_drift_from_panel() -> None:
    payload = contract()
    payload["models"]["checkpoints"][0]["revision"] = "different-revision"
    assert any("does not match the frozen model panel" in error for error in logical_errors(payload))


def test_checkpoint_panel_must_be_exact() -> None:
    payload = contract()
    payload["models"]["checkpoints"].pop()
    assert any("exactly the frozen four-model panel" in error for error in logical_errors(payload))


def test_artifact_hash_mismatch_fails() -> None:
    payload = contract()
    payload["input_artifacts"][0]["sha256"] = "0" * 64
    errors = validate_contract(payload, REPO_ROOT, verify_hashes=True)
    assert any("sha256 mismatch" in error for error in errors)


def test_missing_artifact_path_fails() -> None:
    payload = contract()
    payload["input_artifacts"][0]["path"] = "does/not/exist.json"
    errors = validate_contract(payload, REPO_ROOT, verify_hashes=True)
    assert any("does not exist" in error for error in errors)


def test_split_world_overlap_fails() -> None:
    payload = contract()
    payload["splits"]["partitions"]["discovery"]["world_ids"] = ["world-1"]
    payload["splits"]["partitions"]["locked_test"]["world_ids"] = ["world-1"]
    assert any("split overlap on world_ids" in error for error in logical_errors(payload))


def test_split_template_overlap_fails() -> None:
    payload = contract()
    payload["splits"]["partitions"]["validation"]["template_ids"] = ["template-1"]
    payload["splits"]["partitions"]["locked_test"]["template_ids"] = ["template-1"]
    assert any("split overlap on template_ids" in error for error in logical_errors(payload))


def test_split_lexicon_overlap_fails() -> None:
    payload = contract()
    payload["splits"]["partitions"]["discovery"]["lexicon_ids"] = ["lexicon-1"]
    payload["splits"]["partitions"]["validation"]["lexicon_ids"] = ["lexicon-1"]
    assert any("split overlap on lexicon_ids" in error for error in logical_errors(payload))


def test_incomplete_split_cannot_authorize_scoring() -> None:
    payload = contract()
    payload["splits"]["scoring_authorized"] = True
    assert any("splits.scoring_authorized=false" in error for error in logical_errors(payload))


def test_complete_split_cannot_be_empty() -> None:
    payload = contract()
    payload["splits"]["status"] = "complete_externally_frozen"
    payload["splits"]["partitions"]["discovery"]["world_count"] = 0
    errors = logical_errors(payload)
    assert any("world_count must be a positive integer" in error for error in errors)


def test_local_split_is_complete_but_still_scoring_unauthorized() -> None:
    payload = contract()
    assert payload["splits"]["status"] == "complete_locally_frozen_scoring_unauthorized"
    assert payload["splits"]["scoring_authorized"] is False
    assert payload["splits"]["partitions"]["locked_test"]["world_count"] == 180
    assert logical_errors(payload) == []


def test_power_contract_cannot_authorize_scoring() -> None:
    payload = contract()
    payload["power_contract"]["scoring_authorized"] = True
    assert any("must remain scoring_unauthorized" in error for error in logical_errors(payload))


def test_complete_power_contract_cannot_keep_null_thresholds() -> None:
    payload = contract()
    payload["power_contract"]["status"] = "complete_externally_frozen"
    payload["power_contract"]["smallest_effect_of_interest"] = None
    assert any("may not contain null" in error for error in logical_errors(payload))


def test_local_power_contract_freezes_gate_c_and_gate_f_margins() -> None:
    payload = contract()
    assert payload["power_contract"]["status"] == "complete_locally_frozen_scoring_unauthorized"
    assert payload["power_contract"]["gate_c_error_lift_margin"] == 0.05
    assert payload["power_contract"]["gate_c_correct_noninferiority_margin"] == 0.05
    assert payload["power_contract"]["gate_f_equivalence_margin"] == 0.05
    assert payload["power_contract"]["scoring_authorized"] is False


def test_all_eight_estimands_are_required() -> None:
    payload = contract()
    payload["estimands"].pop("A_error")
    assert any("P/F/H/W/V/A_correct/A_error/rho_AB" in error for error in logical_errors(payload))


def test_exact_error_estimand_cannot_be_relabelled() -> None:
    payload = contract()
    payload["estimands"]["A_error"]["formula"] = payload["estimands"]["A_correct"]["formula"]
    errors = logical_errors(payload)
    assert any("A_error formula" in error or "must remain distinct" in error for error in errors)


def test_offline_audit_cannot_claim_visible_choice_causality() -> None:
    payload = contract()
    payload["candidate_set_contract"]["offline_evaluator_audit"][
        "causal_visible_choice_claim_allowed"
    ] = True
    assert any("cannot expose candidates or license" in error for error in logical_errors(payload))


def test_offline_and_visible_arms_cannot_be_pooled() -> None:
    payload = contract()
    payload["candidate_set_contract"]["pooling_offline_and_visible_prohibited"] = False
    assert any("must not be pooled" in error for error in logical_errors(payload))


def test_isolated_suffix_scoring_is_rejected() -> None:
    payload = contract()
    payload["scoring_contract"]["tokenization"] = "isolated_suffix"
    payload["scoring_contract"]["joint_boundary_required"] = False
    errors = logical_errors(payload)
    assert any("joint prompt-candidate tokenization" in error for error in errors)
    assert any("joint token boundary" in error for error in errors)


def test_wrong_query_position_is_rejected() -> None:
    payload = contract()
    payload["scoring_contract"]["query_activation_position"] = "first_candidate_token"
    assert any("final query token" in error for error in logical_errors(payload))


def test_mock_activation_fallback_is_rejected() -> None:
    payload = contract()
    payload["representation_contract"]["mock_smoke_or_superseded_fallback_allowed"] = True
    assert any("prohibit mock/smoke/superseded" in error for error in logical_errors(payload))


def test_locked_test_labels_cannot_be_open_during_selection() -> None:
    payload = contract()
    payload["component_selection"]["locked_test_labels_available_during_selection"] = True
    assert any("locked-test labels must be unavailable" in error for error in logical_errors(payload))


def test_selection_freeze_is_required() -> None:
    payload = contract()
    payload["component_selection"]["selection_freeze_required_before_locked_test"] = False
    assert any("must freeze before locked test" in error for error in logical_errors(payload))


def test_query_only_is_the_main_intervention() -> None:
    payload = contract()
    payload["interventions"]["main_scope"] = "query_plus_continuation"
    assert any("query_only must be the main" in error for error in logical_errors(payload))


def test_self_patch_identity_is_required() -> None:
    payload = contract()
    payload["interventions"]["self_patch_identity_required"] = False
    assert any("self_patch_identity_required must be true" in error for error in logical_errors(payload))


def test_missing_invariant_fails() -> None:
    payload = contract()
    payload["invariants"].pop("joint_token_boundary")
    assert any("invariants must contain exactly" in error for error in logical_errors(payload))


def test_missing_gate_fails() -> None:
    payload = contract()
    payload["gates"].pop("G6")
    assert any("gates must contain exactly" in error for error in logical_errors(payload))


def test_unknown_gate_status_fails() -> None:
    payload = contract()
    payload["gates"]["A"]["status"] = "pass"
    errors = logical_errors(payload)
    assert any("unknown or not fail-closed" in error for error in errors)
    assert any("result-like status" in error for error in errors)


def test_gate_thresholds_cannot_be_missing() -> None:
    payload = contract()
    payload["gates"]["A"]["thresholds"] = {}
    assert any("thresholds must be a non-empty" in error for error in logical_errors(payload))


def test_null_gate_threshold_requires_fail_closed_status() -> None:
    payload = contract()
    payload["gates"]["A"]["status"] = "external_human_gate_blocked"
    assert any("null thresholds without explicit" in error for error in logical_errors(payload))


def test_gate_result_claim_is_rejected() -> None:
    payload = contract()
    payload["gates"]["C"]["decision"] = "passed"
    payload["gates"]["C"]["empirical_results"] = [{"A_error": 0.99}]
    errors = logical_errors(payload)
    assert any("decision must be null" in error for error in errors)
    assert any("empirical_results must be empty" in error for error in errors)


def test_gate_dependencies_are_frozen() -> None:
    payload = contract()
    payload["gates"]["C"]["depends_on"] = ["G0"]
    assert any("gates.C.depends_on must be" in error for error in logical_errors(payload))


def test_e1_human_kappa_threshold_is_frozen() -> None:
    payload = contract()
    payload["gates"]["E1"]["thresholds"]["provenance_cohen_kappa_min"] = 0.5
    assert any("Cohen kappa threshold" in error for error in logical_errors(payload))


def test_e2_mapping_and_risk_thresholds_are_frozen() -> None:
    payload = contract()
    payload["gates"]["E2"]["thresholds"]["mapping_coverage_min"] = 0.5
    payload["gates"]["E2"]["thresholds"]["heldout_risk_difference_ci_low_min"] = 0.0
    errors = logical_errors(payload)
    assert any("mapping coverage threshold" in error for error in errors)
    assert any("risk-difference CI floor" in error for error in errors)


def test_gate_f_requires_exact_four_arms() -> None:
    payload = contract()
    payload["gates"]["F"]["four_arms"].pop()
    assert any("exact four elicitation arms" in error for error in logical_errors(payload))


def test_result_like_planned_output_status_is_rejected() -> None:
    payload = contract()
    payload["planned_outputs"][0]["status"] = "complete"
    assert any("unauthorized result-like status" in error for error in logical_errors(payload))


def test_goodfire_citations_remain_gray_literature() -> None:
    payload = contract()
    citation = next(item for item in payload["citations"] if item["id"] == "goodfire_clean_2026")
    citation["record_type"] = "peer_reviewed_conference"
    assert any("must remain gray literature" in error for error in logical_errors(payload))


def test_arxiv_url_cannot_be_labelled_peer_reviewed() -> None:
    payload = contract()
    citation = next(item for item in payload["citations"] if item["id"] == "latent_taxonomies_2026")
    citation["record_type"] = "peer_reviewed_conference"
    assert any("may not label an arXiv URL peer reviewed" in error for error in logical_errors(payload))


def test_execution_manifest_requires_pre_and_post_weight_fingerprints() -> None:
    payload = contract()
    payload["execution_manifest_required_fields"].remove("post_run_weight_fingerprint")
    assert any("execution manifest is missing fields" in error for error in logical_errors(payload))


def test_deepcopy_does_not_mutate_source_fixture() -> None:
    original = contract()
    changed = copy.deepcopy(original)
    changed["scope"]["pretraining_allowed"] = True
    assert original["scope"]["pretraining_allowed"] is False

