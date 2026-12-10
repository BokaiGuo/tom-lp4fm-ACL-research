from __future__ import annotations

import unittest

from scripts.build_fantom_semantic_demand_verdict import (
    access_truth_robust_pass,
    epistemic_truth_errors_positive,
    equivalence,
    generic_verification_pass,
    lower,
    truth_lower,
)


def model() -> dict:
    interval = {"estimate": 0.1, "ci_low": 0.06, "ci_high": 0.14}
    return {
        "inaccessible": {
            "paired_contrasts": {
                "access_minus_fact": dict(interval),
                "answerability_minus_fact": dict(interval),
                "access_minus_answerability": {
                    "estimate": 0.0,
                    "ci_low": -0.04,
                    "ci_high": 0.04,
                },
            },
            "paired_contrasts_by_claim_truth": {
                truth: {
                    "access_minus_fact": dict(interval),
                    "answerability_minus_fact": dict(interval),
                    "access_minus_answerability": dict(interval),
                }
                for truth in ("true", "false")
            },
            "families": {
                family: {
                    "by_claim_truth": {
                        truth: {"ci_low": 0.01} for truth in ("true", "false")
                    }
                }
                for family in ("access", "answerability")
            },
        }
    }


class FantomSemanticDemandVerdictTests(unittest.TestCase):
    def test_gate_helpers(self) -> None:
        value = model()
        self.assertGreater(lower(value, "access_minus_fact"), 0.05)
        self.assertGreater(truth_lower(value, "true", "access_minus_fact"), 0.05)
        self.assertTrue(epistemic_truth_errors_positive(value))
        self.assertTrue(equivalence(value))
        self.assertTrue(generic_verification_pass(value))
        self.assertTrue(access_truth_robust_pass(value))

    def test_equivalence_requires_entire_interval_inside_band(self) -> None:
        value = model()
        value["inaccessible"]["paired_contrasts"]["access_minus_answerability"][
            "ci_high"
        ] = 0.051
        self.assertFalse(equivalence(value))


if __name__ == "__main__":
    unittest.main()
