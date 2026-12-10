from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.analyze_fantom_matched_form_control import (
    matched_records,
    paired_probes,
    pool_contrasts,
)
from scripts.run_fantom_matched_form_control import matched_claim_rows
from scripts.run_fantom_source_consistency import rotated_prompt


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runs/coling2027_fantom_source_consistency_20261006/manifest.jsonl"


class FantomMatchedFormControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with MANIFEST.open(encoding="utf-8") as handle:
            cls.manifest = [json.loads(line) for line in handle if line.strip()]

    def test_complete_design_has_eight_rows_per_set(self) -> None:
        self.assertEqual(len(self.manifest), 870)
        n_rows = sum(
            2 * len(list(matched_claim_rows(row, "full"))) for row in self.manifest
        )
        self.assertEqual(n_rows, 6960)

    def test_each_family_balances_true_and_false_claims(self) -> None:
        tasks = list(matched_claim_rows(self.manifest[0], "full"))
        self.assertEqual(len(tasks), 4)
        for family in ("belief_claim", "accessibility_claim"):
            family_tasks = [task for task in tasks if task["task_family"] == family]
            self.assertEqual({task["claim_truth"] for task in family_tasks}, {True, False})
            self.assertEqual(
                {task["correct_semantic_value"] for task in family_tasks}, {"Yes", "No"}
            )

    def test_surface_decision_and_ab_rotation_are_shared(self) -> None:
        tasks = list(matched_claim_rows(self.manifest[0], "full"))
        for task in tasks:
            self.assertTrue(
                task["prompt_preamble"].endswith(
                    "Question: Is the claim consistent with the conversation?"
                )
            )
            prompt_a, correct_a, _ = rotated_prompt(task, True)
            prompt_b, correct_b, _ = rotated_prompt(task, False)
            self.assertEqual((correct_a, correct_b), ("A", "B"))
            correct = task["correct_semantic_value"]
            wrong = task["wrong_semantic_value"]
            self.assertIn(f"A. {correct}\nB. {wrong}", prompt_a)
            self.assertIn(f"A. {wrong}\nB. {correct}", prompt_b)

    def test_pairing_builds_one_to_one_matched_records(self) -> None:
        rows = []
        for family in ("belief_claim", "accessibility_claim"):
            for truth in ("true", "false"):
                for rotation in ("correct_is_A", "correct_is_B"):
                    rows.append(
                        {
                            "set_id": "x",
                            "part_id": "p",
                            "conv_id": "1",
                            "first_order_accessibility": "inaccessible",
                            "context_type": "full",
                            "task_family": family,
                            "claim_truth": truth,
                            "rotation_id": rotation,
                            "semantic_margin": "1.0",
                            "rotation_correct": "1",
                        }
                    )
        probes = paired_probes(rows)
        records = matched_records(probes)
        self.assertEqual(len(probes), 4)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(row["belief_correct"] for row in records))
        self.assertTrue(all(row["access_correct"] for row in records))

    def test_pool_contrast_is_inaccessible_minus_accessible(self) -> None:
        rows = []
        for state, access_correct in (("inaccessible", False), ("accessible", True)):
            rows.append(
                {
                    "set_id": state,
                    "conv_id": 1 if state == "inaccessible" else 2,
                    "first_order_accessibility": state,
                    "claim_truth": "true",
                    "belief_correct": True,
                    "access_correct": access_correct,
                    "belief_both_rotations_correct": True,
                    "access_both_rotations_correct": access_correct,
                }
            )
        contrasts = pool_contrasts(rows, seed=7, resamples=100)
        self.assertEqual(
            contrasts["access_error_given_belief_correct"]["estimate"], 1.0
        )
        self.assertEqual(
            contrasts["strict_access_error_given_belief_both_rotations_correct"][
                "estimate"
            ],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
