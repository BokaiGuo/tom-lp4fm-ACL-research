from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_ROOT = REPO_ROOT / "acl2027_workspace/error_complete_smoke"
if str(SMOKE_ROOT) not in sys.path:
    sys.path.insert(0, str(SMOKE_ROOT))

from experiment import (  # noqa: E402
    DISCOVERY_WORLDS,
    TEST_WORLDS,
    ablate_neurons,
    candidate_ids,
    intervention_position_mask,
    outcome_class,
    select_neurons,
    select_rows,
    standardized_difference,
)


class ErrorCompleteSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = REPO_ROOT / (
            "runs/coling2027_fresh_bridge_replication_20261009/"
            "llama32_3b_bf16_complete_sequence_scores.csv"
        )
        with path.open(encoding="utf-8", newline="") as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_frozen_row_selection_is_world_disjoint_and_balanced(self) -> None:
        selected = select_rows(self.rows, per_class=3, seed=42)
        self.assertEqual(len(selected), 12)
        discovery = [item for item in selected if item.split == "discovery"]
        test = [item for item in selected if item.split == "test"]
        self.assertEqual({item.outcome for item in discovery}, {"correct", "hidden_failure"})
        self.assertEqual({item.outcome for item in test}, {"correct", "hidden_failure"})
        self.assertTrue(all(item.row["crossed_item_id"] in DISCOVERY_WORLDS for item in discovery))
        self.assertTrue(all(item.row["crossed_item_id"] in TEST_WORLDS for item in test))
        self.assertFalse(
            {item.row["crossed_item_id"] for item in discovery}
            & {item.row["crossed_item_id"] for item in test}
        )

    def test_outcome_class_uses_pairwise_gate(self) -> None:
        hidden = next(
            row
            for row in self.rows
            if float(row["belief_logprob"]) > float(row["reality_logprob"])
            and row["predicted_source_kind"] != "queried_belief"
        )
        self.assertEqual(outcome_class(hidden), "hidden_failure")
        pairwise_failure = next(
            row
            for row in self.rows
            if float(row["belief_logprob"]) <= float(row["reality_logprob"])
            and row["predicted_source_kind"] != "queried_belief"
        )
        self.assertIsNone(outcome_class(pairwise_failure))

    def test_standardized_difference_and_selection_direction(self) -> None:
        hidden = np.asarray([[3.0, 0.0, 1.0], [4.0, 0.2, 1.0], [5.0, -0.2, 1.0]])
        correct = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.1, 1.0], [2.0, -0.1, 1.0]])
        effect = standardized_difference(hidden, correct)
        self.assertGreater(effect[0], effect[1])
        values = np.concatenate([hidden, correct], axis=0)
        selected, records = select_neurons(
            {4: values},
            ["hidden_failure"] * 3 + ["correct"] * 3,
            top_k=1,
        )
        self.assertEqual(selected, {4: [0]})
        self.assertEqual(records[0]["neuron"], 0)

    def test_candidate_ids_use_joint_prompt_boundary_for_phi(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(
            REPO_ROOT / "runs/coling2027_frozen_model_panel_20261008/phi35_model",
            local_files_only=True,
            use_fast=True,
        )
        path = REPO_ROOT / (
            "runs/coling2027_fresh_bridge_replication_20261009/"
            "phi35_bf16_complete_sequence_scores.csv"
        )
        with path.open(encoding="utf-8", newline="") as handle:
            row = next(csv.DictReader(handle))
        ids = candidate_ids(tokenizer, row)
        self.assertEqual({len(value) for value in ids.values()}, {2})
        candidates = json.loads(row["candidate_answers_json"])
        isolated = tokenizer.encode(
            " " + candidates["queried_belief"], add_special_tokens=False
        )
        self.assertEqual(len(isolated), 3)

    def test_intervention_position_masks_separate_estimands(self) -> None:
        self.assertEqual(
            intervention_position_mask(8, 2, "query_only"),
            (False, False, False, False, False, True, False, False),
        )
        self.assertEqual(
            intervention_position_mask(8, 2, "continuation_only"),
            (False, False, False, False, False, False, True, True),
        )
        self.assertEqual(
            intervention_position_mask(8, 2, "query_plus_continuation"),
            (False, False, False, False, False, True, True, True),
        )

    def test_intervention_position_mask_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            intervention_position_mask(2, 2, "query_only")
        with self.assertRaises(ValueError):
            intervention_position_mask(8, 2, "unknown")

    def test_ablation_scope_changes_only_requested_positions(self) -> None:
        down_proj = torch.nn.Identity()
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=down_proj))]
            )
        )
        values = torch.ones((1, 6, 4), dtype=torch.float32)
        with ablate_neurons(
            model,
            {0: [1, 3]},
            candidate_token_count=2,
            intervention_scope="query_only",
        ):
            query_changed = down_proj(values)
        expected_query = values.clone()
        expected_query[:, 3, [1, 3]] = 0
        torch.testing.assert_close(query_changed, expected_query)

        with ablate_neurons(
            model,
            {0: [1, 3]},
            candidate_token_count=2,
            intervention_scope="continuation_only",
        ):
            continuation_changed = down_proj(values)
        expected_continuation = values.clone()
        expected_continuation[:, 4:, [1, 3]] = 0
        torch.testing.assert_close(continuation_changed, expected_continuation)


if __name__ == "__main__":
    unittest.main()
