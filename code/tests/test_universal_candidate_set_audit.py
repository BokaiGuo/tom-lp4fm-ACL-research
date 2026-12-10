from __future__ import annotations

import json
import math
import unittest

from scripts.run_universal_candidate_set_audit import validate_rows
from tom_experiment.universal_candidate_audit import candidate_set_metrics, fixed_option_labels, parse_candidates


class UniversalCandidateSetAuditTests(unittest.TestCase):
    def _row(self, values: dict[str, str] | None = None) -> dict[str, str]:
        candidates = values or {
            "queried_belief": "blue box",
            "reality": "green box",
            "other_agent": "stone box",
            "object_distractor": "wood box",
        }
        return {"stimulus_id": "x", "prompt": "Question:\nAnswer:", "candidate_answers_json": json.dumps(candidates)}

    def test_variable_length_candidates_are_valid(self) -> None:
        row = self._row({
            "queried_belief": "blue box",
            "reality": "green",
            "other_agent": "stone container",
            "object_distractor": "wood",
        })
        parsed = parse_candidates(row)
        self.assertEqual(parsed["other_agent"], "stone container")
        self.assertEqual(validate_rows([row])["rows"], 1)

    def test_hidden_failure_is_pairwise_pass_but_full_set_loss(self) -> None:
        metrics = candidate_set_metrics({
            "queried_belief": -1.0,
            "reality": -2.0,
            "other_agent": -0.5,
            "object_distractor": -3.0,
        })
        self.assertTrue(metrics["pairwise_pass"])
        self.assertFalse(metrics["full_set_pass"])
        self.assertTrue(metrics["hidden_failure"])
        self.assertEqual(metrics["full_set_winner"], "other_agent")

    def test_ties_are_not_counted_as_full_set_correct(self) -> None:
        metrics = candidate_set_metrics({kind: -1.0 for kind in (
            "queried_belief", "reality", "other_agent", "object_distractor"
        )})
        self.assertFalse(metrics["pairwise_pass"])
        self.assertFalse(metrics["full_set_pass"])
        self.assertTrue(metrics["tie_for_max"])
        self.assertEqual(metrics["full_set_winner"], "tie")

    def test_nonfinite_scores_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            candidate_set_metrics({
                "queried_belief": math.nan,
                "reality": -1.0,
                "other_agent": -2.0,
                "object_distractor": -3.0,
            })

    def test_fixed_option_labels_are_stable_and_complete(self) -> None:
        self.assertEqual(
            fixed_option_labels(),
            {
                "queried_belief": "A",
                "reality": "B",
                "other_agent": "C",
                "object_distractor": "D",
            },
        )


if __name__ == "__main__":
    unittest.main()
