from __future__ import annotations

import unittest

from scripts.build_stage3_paper_decision import decide_paper_branch


class Stage3PaperDecisionTests(unittest.TestCase):
    def test_missing_verdict_keeps_mechanism_pending(self) -> None:
        cells = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
                "cell_status": "probe_ready_patch_pending",
            }
        ]
        decision = decide_paper_branch({}, cells)
        self.assertEqual(decision["decision"], "stage3_pending_patching")
        self.assertEqual(decision["mechanism_cell_count"], 0)

    def test_real_mechanism_verdict_needs_cell_candidate(self) -> None:
        verdict = {"verdict": "mechanism_supported_candidate", "evidence_scope": "real"}
        cells = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
                "cell_status": "probe_ready_patch_pending",
            }
        ]
        decision = decide_paper_branch(verdict, cells)
        self.assertEqual(decision["decision"], "verdict_cell_mismatch_blocked")

    def test_real_mechanism_verdict_with_cell_promotes_narrow_main_claim(self) -> None:
        verdict = {"verdict": "mechanism_supported_candidate", "evidence_scope": "real"}
        cells = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "2048",
                "misdirection": "L3-mis-reality",
                "cell_status": "mechanism_cell_candidate",
                "story_minus_random_delta": "0.80",
                "story_minus_description_delta": "0.20",
                "random_recovery": "0.05",
            },
            {
                "pressure_type": "role_object_decoy",
                "context_target_tokens": "2048",
                "misdirection": "L3-mis-other-agent",
                "cell_status": "probe_blocked",
            },
        ]
        decision = decide_paper_branch(verdict, cells)
        self.assertEqual(decision["decision"], "main_text_object_decoy_mechanism")
        self.assertEqual(decision["mechanism_cell_count"], 1)
        self.assertIn("role+object", decision["forbidden_claim"])

    def test_policy_steering_verdict_blocks_belief_rescue(self) -> None:
        verdict = {"verdict": "policy_steering_only", "evidence_scope": "real"}
        cells = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
                "cell_status": "patch_blocked",
            }
        ]
        decision = decide_paper_branch(verdict, cells)
        self.assertEqual(decision["decision"], "main_text_policy_steering_boundary")
        self.assertIn("Do not call", decision["forbidden_claim"])


if __name__ == "__main__":
    unittest.main()
