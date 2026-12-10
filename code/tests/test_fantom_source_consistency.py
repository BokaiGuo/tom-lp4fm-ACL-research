from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.build_fantom_source_consistency_manifest import build_manifest, sha256
from scripts.analyze_fantom_source_consistency import paired_tasks, set_records
from scripts.run_fantom_source_consistency import rotated_prompt, task_rows


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "external/fantom-main/data/fantom/fantom_v1.json"


class FantomSourceConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = json.loads(DATA.read_text(encoding="utf-8"))
        cls.manifest, cls.audit = build_manifest(source, sha256(DATA))

    def test_frozen_structure(self) -> None:
        self.assertTrue(self.audit["complete"])
        self.assertEqual(self.audit["n_sets"], 870)
        self.assertEqual(self.audit["n_conversations"], 253)
        self.assertEqual(
            self.audit["first_order_counts"], {"accessible": 228, "inaccessible": 642}
        )

    def test_source_anomalies_are_visible(self) -> None:
        self.assertEqual(self.audit["n_list_binary_discrepancy_sets"], 2)
        self.assertEqual(
            self.audit["list_binary_discrepancy_sets"], ["175-1-1", "255-2-0"]
        )
        self.assertEqual(self.audit["n_accessibility_answerability_discrepancy_sets"], 1)
        self.assertEqual(
            self.audit["accessibility_answerability_discrepancy_sets"], ["255-2-0"]
        )

    def test_ab_rotation_swaps_position_not_semantics(self) -> None:
        source = self.manifest[0]
        belief = next(task_rows(source, "short", {"belief"}))
        prompt_a, correct_a, wrong_a = rotated_prompt(belief, True)
        prompt_b, correct_b, wrong_b = rotated_prompt(belief, False)
        self.assertEqual((correct_a, wrong_a), ("A", "B"))
        self.assertEqual((correct_b, wrong_b), ("B", "A"))
        self.assertIn(f"A. {belief['correct_semantic_value']}", prompt_a)
        self.assertIn(f"B. {belief['correct_semantic_value']}", prompt_b)

    def test_short_context_drops_official_no_long_binary_items(self) -> None:
        source = self.manifest[0]
        short_tasks = list(task_rows(source, "short", {"accessibility"}))
        full_tasks = list(task_rows(source, "full", {"accessibility"}))
        self.assertLess(len(short_tasks), len(full_tasks))
        self.assertTrue(all(task["person"] != "Alondra" for task in short_tasks))

    def test_rotation_pairing_cancels_fixed_label_bias(self) -> None:
        rows = []
        for correct_is_a, margin in ((True, -3.0), (False, 5.0)):
            rows.append(
                {
                    "set_id": "x",
                    "part_id": "p",
                    "conv_id": "1",
                    "first_order_accessibility": "inaccessible",
                    "context_type": "short",
                    "task_family": "belief",
                    "person": "",
                    "correct_semantic_value": "correct",
                    "rotation_id": "correct_is_A" if correct_is_a else "correct_is_B",
                    "rotation_correct": "0" if margin < 0 else "1",
                    "semantic_margin": str(margin),
                }
            )
        for person, value in (("Alice", "No"), ("Bob", "Yes")):
            for correct_is_a in (True, False):
                rows.append(
                    {
                        "set_id": "x",
                        "part_id": "p",
                        "conv_id": "1",
                        "first_order_accessibility": "inaccessible",
                        "context_type": "short",
                        "task_family": "accessibility",
                        "person": person,
                        "correct_semantic_value": value,
                        "rotation_id": (
                            "correct_is_A" if correct_is_a else "correct_is_B"
                        ),
                        "rotation_correct": "1",
                        "semantic_margin": "2.0",
                    }
                )
        tasks = paired_tasks(rows)
        sets = set_records(tasks)
        belief = next(task for task in tasks if task["task_family"] == "belief")
        self.assertEqual(belief["semantic_margin"], 1.0)
        self.assertTrue(sets[0]["belief_correct"])
        self.assertTrue(sets[0]["scored_graph_correct"])


if __name__ == "__main__":
    unittest.main()
