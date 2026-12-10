from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_acl2027_evidence_registry import (
    load_registry,
    validate_registry,
)


class ACL2027EvidenceRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = REPO_ROOT
        cls.registry_path = (
            cls.repo_root / "acl2027_workspace/evidence_status_20261119.json"
        )

    def test_current_registry_passes(self) -> None:
        payload = load_registry(self.registry_path)
        self.assertEqual(validate_registry(payload, self.repo_root), [])

    def test_mock_artifact_cannot_be_promoted(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        mock_record = next(
            item for item in payload["artifacts"] if item["evidence_class"] == "mock"
        )
        mock_record["claim_eligible"] = True
        mock_record["max_claim_level"] = "L2"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("cannot be claim eligible" in error for error in errors))

    def test_claim_ineligible_artifact_has_no_claim_level(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(
            item for item in payload["artifacts"] if not item["claim_eligible"]
        )
        record["max_claim_level"] = "L1"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("max_claim_level='none'" in error for error in errors))

    def test_developmental_l4_is_rejected(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        payload["claim_levels"]["L4"] = "controlled_developmental_origin"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(
            any("fixed-checkpoint evidence ladder" in error for error in errors)
        )

    def test_exploratory_smoke_cannot_be_promoted(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(
            item
            for item in payload["artifacts"]
            if item["id"] == "native_neuron_smoke_real_topk16"
        )
        record["claim_eligible"] = True
        record["max_claim_level"] = "L2"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("cannot be claim eligible" in error for error in errors))

    def test_controlled_score_evidence_requires_joint_boundary(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(
            item
            for item in payload["artifacts"]
            if item["evidence_class"] == "controlled_behavioral"
        )
        record["scoring_contract"] = "isolated_suffix_v1"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(
            any("joint prompt-candidate tokenization" in error for error in errors)
        )

    def test_claim_eligible_level_must_use_the_fixed_ladder(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(item for item in payload["artifacts"] if item["claim_eligible"])
        record["max_claim_level"] = "behavior_only"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("max_claim_level must be one of" in error for error in errors))

    def test_claim_eligible_hash_mismatch_is_rejected(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(item for item in payload["artifacts"] if item["claim_eligible"])
        record["sha256"] = "0" * 64
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("sha256 does not match bytes" in error for error in errors))

    def test_claim_ineligible_registered_hash_mismatch_is_rejected(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        record = next(
            item
            for item in payload["artifacts"]
            if not item["claim_eligible"] and isinstance(item.get("sha256"), str)
        )
        record["sha256"] = "0" * 64
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("sha256 does not match bytes" in error for error in errors))

    def test_registered_paths_must_be_repository_relative(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        payload["artifacts"][0]["path"] = "/tmp/outside.json"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("repository-relative" in error for error in errors))

    def test_unknown_evidence_class_is_rejected(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        payload["artifacts"][0]["evidence_class"] = "wishful_result"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("unknown evidence_class" in error for error in errors))

    def test_missing_artifacts_does_not_skip_protocol_validation(self) -> None:
        payload = copy.deepcopy(load_registry(self.registry_path))
        payload["artifacts"] = []
        payload["active_protocol"] = "missing.md"
        errors = validate_registry(payload, self.repo_root)
        self.assertTrue(any("non-empty artifacts" in error for error in errors))
        self.assertTrue(any("active_protocol" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
