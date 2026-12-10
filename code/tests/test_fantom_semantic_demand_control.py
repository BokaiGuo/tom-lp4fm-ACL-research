from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.analyze_fantom_semantic_demand_control import semantic_records, summarize_pool
from scripts.run_fantom_semantic_demand_control import semantic_claim_rows


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runs/coling2027_fantom_source_consistency_20261006/manifest.jsonl"


class FantomSemanticDemandControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with MANIFEST.open(encoding="utf-8") as handle:
            cls.manifest = [json.loads(line) for line in handle if line.strip()]

    def test_complete_design_has_twelve_rows_per_set(self) -> None:
        self.assertEqual(len(self.manifest), 870)
        n_rows = sum(2 * len(list(semantic_claim_rows(row, "full"))) for row in self.manifest)
        self.assertEqual(n_rows, 10440)

    def test_three_families_balance_claim_truth(self) -> None:
        tasks = list(semantic_claim_rows(self.manifest[0], "full"))
        self.assertEqual(len(tasks), 6)
        for family in ("fact_claim", "access_claim", "answerability_claim"):
            family_tasks = [task for task in tasks if task["task_family"] == family]
            self.assertEqual({task["claim_truth"] for task in family_tasks}, {True, False})
            self.assertEqual({task["correct_semantic_value"] for task in family_tasks}, {"Yes", "No"})

    def test_official_access_answerability_anomaly_is_preserved(self) -> None:
        row = next(row for row in self.manifest if row["set_id"] == "255-2-0")
        tasks = list(semantic_claim_rows(row, "full"))
        access_true = next(t for t in tasks if t["task_family"] == "access_claim" and t["claim_truth"])
        answer_true = next(t for t in tasks if t["task_family"] == "answerability_claim" and t["claim_truth"])
        self.assertIn("had access", access_true["claim"])
        self.assertIn("did not know", answer_true["claim"])

    def test_analysis_joins_frozen_belief_and_three_semantic_families(self) -> None:
        belief_rows = []
        semantic_rows = []
        for truth in ("true", "false"):
            for rotation in ("correct_is_A", "correct_is_B"):
                base = {
                    "set_id": "x",
                    "part_id": "p",
                    "conv_id": "1",
                    "first_order_accessibility": "inaccessible",
                    "context_type": "full",
                    "claim_truth": truth,
                    "rotation_id": rotation,
                    "semantic_margin": "1.0",
                    "rotation_correct": "1",
                }
                belief_rows.append({**base, "task_family": "belief_claim"})
                for family in ("fact_claim", "access_claim", "answerability_claim"):
                    semantic_rows.append({**base, "task_family": family})
        records = semantic_records(belief_rows, semantic_rows)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(row["belief_correct"] for row in records))
        self.assertTrue(all(row["fact_correct"] for row in records))
        self.assertTrue(all(row["access_correct"] for row in records))
        self.assertTrue(all(row["answerability_correct"] for row in records))

    def test_truth_stratified_contrasts_are_reported(self) -> None:
        rows = []
        for index, truth in enumerate(("true", "false")):
            rows.append(
                {
                    "set_id": f"s-{truth}",
                    "conv_id": index,
                    "claim_truth": truth,
                    "belief_correct": True,
                    "belief_both_rotations_correct": True,
                    "fact_correct": True,
                    "access_correct": truth == "false",
                    "answerability_correct": True,
                    "fact_both_rotations_correct": True,
                    "access_both_rotations_correct": truth == "false",
                    "answerability_both_rotations_correct": True,
                }
            )
        report = summarize_pool(rows, seed=7, resamples=100)
        by_truth = report["paired_contrasts_by_claim_truth"]
        self.assertEqual(by_truth["true"]["access_minus_fact"]["estimate"], 1.0)
        self.assertEqual(by_truth["false"]["access_minus_fact"]["estimate"], 0.0)


if __name__ == "__main__":
    unittest.main()
