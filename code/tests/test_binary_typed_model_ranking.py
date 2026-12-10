from __future__ import annotations

import unittest

from scripts.analyze_binary_typed_model_ranking import aggregate, classify


class BinaryTypedModelRankingTests(unittest.TestCase):
    def test_classify_obeys_nested_metrics(self) -> None:
        row = {
            "stimulus_id": "x",
            "queried_belief_logprob": "-1.0",
            "reality_logprob": "-2.0",
            "other_agent_logprob": "-0.5",
            "object_distractor_logprob": "-3.0",
        }
        self.assertEqual(classify(row), (1, 0))

    def test_aggregate_can_express_rank_reversal(self) -> None:
        worlds = [
            {
                "n_rows": 10,
                "qwen_binary_n": 8,
                "qwen_typed_n": 8,
                "llama_binary_n": 9,
                "llama_typed_n": 4,
            }
        ]
        result = aggregate(worlds)
        self.assertLess(result["qwen_minus_llama_binary"], 0.0)
        self.assertGreater(result["qwen_minus_llama_typed"], 0.0)


if __name__ == "__main__":
    unittest.main()
