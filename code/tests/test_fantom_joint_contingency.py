from __future__ import annotations

import unittest

from scripts.analyze_fantom_joint_contingency import long_records, metrics


class FantomJointContingencyTests(unittest.TestCase):
    def test_long_records_preserve_all_three_targets(self) -> None:
        records = [
            {
                "set_id": "s",
                "conv_id": 1,
                "first_order_accessibility": "inaccessible",
                "claim_truth": "true",
                "belief_correct": True,
                "fact_correct": True,
                "access_correct": False,
                "answerability_correct": True,
                "source_annotation_anomaly": False,
            }
        ]
        output = long_records(records)
        self.assertEqual(len(output), 3)
        by_family = {row["family"]: row for row in output}
        self.assertFalse(by_family["access"]["target_correct"])
        self.assertTrue(by_family["fact"]["target_correct"])

    def test_metrics_expose_joint_and_conditional_denominators(self) -> None:
        rows = [
            {"belief_correct": True, "target_correct": False},
            {"belief_correct": True, "target_correct": True},
            {"belief_correct": False, "target_correct": False},
            {"belief_correct": False, "target_correct": True},
        ]
        result = metrics(rows)
        self.assertEqual(result["belief_accuracy"], 0.5)
        self.assertEqual(result["target_error_unconditional"], 0.5)
        self.assertEqual(result["joint_belief_correct_target_wrong"], 0.25)
        self.assertEqual(result["target_error_given_belief_correct"], 0.5)
        self.assertEqual(result["target_error_given_belief_wrong"], 0.5)


if __name__ == "__main__":
    unittest.main()
