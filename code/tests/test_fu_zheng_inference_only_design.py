from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_fu_zheng_inference_only_design import (
    EXPECTED_ESTIMANDS,
    load_design,
    validate_design,
)


class FuZhengInferenceOnlyDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = REPO_ROOT
        cls.design_path = (
            cls.repo_root
            / "acl2027_workspace/fu_zheng_inference_only_design_20261120.json"
        )

    def load(self) -> dict:
        return load_design(self.design_path)

    def test_current_design_passes(self) -> None:
        self.assertEqual(validate_design(self.load(), self.repo_root), [])

    def test_asset_must_remain_an_unregistered_draft(self) -> None:
        payload = self.load()
        payload["artifact_status"]["status"] = "preregistered"
        payload["artifact_status"]["externally_timestamped"] = True
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("draft" in error for error in errors))
        self.assertTrue(any("externally timestamped" in error for error in errors))

    def test_parameter_mutation_is_rejected(self) -> None:
        payload = self.load()
        payload["scope"]["parameter_mutation"]["fine_tuning"] = True
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("fine_tuning must be false" in error for error in errors))

    def test_required_prohibition_cannot_be_removed(self) -> None:
        payload = self.load()
        payload["scope"]["prohibited_operations"].remove("weight_editing")
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("weight_editing" in error for error in errors))

    def test_both_transfer_blocks_are_required(self) -> None:
        payload = self.load()
        payload["blocks"] = [
            block for block in payload["blocks"] if block["id"] != "6B"
        ]
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("6A and 6B" in error for error in errors))

    def test_block_6a_requires_all_three_registered_representations(self) -> None:
        payload = self.load()
        block_6a = next(block for block in payload["blocks"] if block["id"] == "6A")
        block_6a["factors"]["representation"]["levels"].remove(
            "compact_symbolic_source_relation_notation"
        )
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("Block 6A representation levels" in error for error in errors))

    def test_block_6b_requires_structural_and_surface_controls(self) -> None:
        payload = self.load()
        block_6b = next(block for block in payload["blocks"] if block["id"] == "6B")
        block_6b["factors"]["demonstration_bank"]["levels"].remove(
            "surface_similar_source_relation_mismatched"
        )
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("Block 6B demonstration-bank levels" in error for error in errors))

    def test_primary_estimand_formula_cannot_drift(self) -> None:
        payload = self.load()
        estimand_v = next(item for item in payload["estimands"] if item["id"] == "V")
        estimand_v["formula"] = "s_i(b_i) - max_competitor"
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("estimand V formula" in error for error in errors))
        self.assertEqual(set(EXPECTED_ESTIMANDS), {"P", "F", "H", "W", "V"})

    def test_exact_w_has_an_explicit_pending_freeze_tie_policy(self) -> None:
        payload = self.load()
        estimand_w = next(item for item in payload["estimands"] if item["id"] == "W")
        self.assertEqual(
            estimand_w["tie_policy"]["status"],
            "tolerance_pending_future_protocol_freeze",
        )
        self.assertTrue(estimand_w["tie_policy"]["report_ties_separately"])

    def test_cross_representation_candidate_string_invariant_is_required(self) -> None:
        payload = self.load()
        payload["invariants"] = [
            item
            for item in payload["invariants"]
            if item["id"] != "verbatim_candidate_strings"
        ]
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("verbatim_candidate_strings" in error for error in errors))

    def test_offline_audit_cannot_be_relabelled_as_visible_choice(self) -> None:
        payload = self.load()
        offline = payload["candidate_set_estimand_separation"][
            "offline_evaluator_audit"
        ]
        offline["candidate_list_visible_in_prompt"] = True
        offline["causal_choice_set_claim_allowed"] = True
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("offline evaluator audit" in error for error in errors))

    def test_visible_choice_arm_must_rescore_and_balance_order_and_labels(self) -> None:
        payload = self.load()
        visible = payload["candidate_set_estimand_separation"]["visible_choice_arm"]
        visible["rescore_under_each_visible_set"] = False
        visible["candidate_order_balance"] = "none"
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("visible-choice arm" in error for error in errors))

    def test_offline_and_visible_estimands_must_not_be_pooled(self) -> None:
        payload = self.load()
        payload["candidate_set_estimand_separation"]["pooling_prohibited"] = False
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("must never be pooled" in error for error in errors))

    def test_every_gate_requires_a_falsifier_and_failure_action(self) -> None:
        payload = self.load()
        payload["decision_gates"][0]["falsifiers"] = []
        payload["decision_gates"][0]["on_fail"] = ""
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("non-empty falsifiers" in error for error in errors))
        self.assertTrue(any("non-empty on_fail" in error for error in errors))

    def test_required_visible_choice_gate_cannot_be_dropped(self) -> None:
        payload = self.load()
        payload["decision_gates"] = [
            gate
            for gate in payload["decision_gates"]
            if gate["id"] != "G5_visible_choice_dependence"
        ]
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("G5_visible_choice_dependence" in error for error in errors))

    def test_unrun_draft_gate_cannot_be_marked_passed(self) -> None:
        payload = self.load()
        payload["decision_gates"][0]["status"] = "pass"
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("status='not_run'" in error for error in errors))

    def test_correct_and_error_fidelity_are_separate_estimands(self) -> None:
        payload = self.load()
        derived_ids = {item["id"] for item in payload["derived_estimands"]}
        invariant_ids = {item["id"] for item in payload["invariants"]}
        self.assertIn("A_correct", derived_ids)
        self.assertIn("A_error", derived_ids)
        self.assertIn("separate_correct_error_fidelity", invariant_ids)

    def test_required_citation_record_cannot_be_dropped(self) -> None:
        payload = self.load()
        payload["citations"] = [
            item
            for item in payload["citations"]
            if item["id"] != "xuanyuan2025_task_description"
        ]
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("xuanyuan2025_task_description" in error for error in errors))

    def test_citations_require_official_https_urls(self) -> None:
        payload = self.load()
        payload["citations"][0]["url"] = "http://example.com/unverified"
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("official https URL" in error for error in errors))

    def test_citations_reject_unofficial_https_hosts(self) -> None:
        payload = self.load()
        payload["citations"][0]["url"] = "https://example.com/unverified"
        errors = validate_design(payload, self.repo_root)
        self.assertTrue(any("official source host" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
