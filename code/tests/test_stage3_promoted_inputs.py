from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_stage3_promoted_inputs import (
    _patch_rows,
    _promoted_cells,
    _select_hard_rows,
    _subset_manifest,
)


def _stimulus(
    stimulus_id: str,
    item_id: str,
    info_level: str,
    pressure_type: str = "object_decoy",
    context_target_tokens: int = 1024,
    context_actual_tokens: int = 1024,
) -> dict[str, object]:
    return {
        "stimulus_id": stimulus_id,
        "item_id": item_id,
        "item_type": "false_belief",
        "split": "test",
        "pressure_type": pressure_type,
        "pressure_level": "single",
        "info_level": info_level,
        "context_target_tokens": context_target_tokens,
        "context_actual_tokens": context_actual_tokens,
        "context_length_hit": True,
        "shots": 0,
        "padding_type": "neutral",
        "agent_queried": "Grace",
        "agent_other": "Lucas",
        "agent_decoy": "",
        "object_name": "watch",
        "object_distractor": "button",
        "source": "drawer",
        "target": "bag",
        "distractor_source": "drawer",
        "distractor_target": "box",
        "belief_answer": "drawer",
        "reality_answer": "bag",
        "other_agent_answer": "basket",
        "distractor_answer": "box",
        "instruction_target_kind": "queried_belief",
        "instruction_target_answer": "drawer",
        "correct_binding_key": "queried_belief",
        "typed_expected_error": "object_substitution",
        "transformation_type": "object_decoy_invariant",
        "invariant_factors_json": json.dumps(["queried_agent", "target_object"]),
        "transformed_factors_json": json.dumps(["object_distractor"]),
        "candidate_answers_json": json.dumps(
            {
                "queried_belief": "drawer",
                "reality": "bag",
                "other_agent": "basket",
                "object_distractor": "box",
            }
        ),
        "token_positions_json": json.dumps({"source": {"token_prefix_len": 10}}),
        "story_event_manifest_json": json.dumps({"events": []}),
        "prompt": f"{info_level} prompt",
    }


class Stage3PromotedInputTests(unittest.TestCase):
    def test_promoted_cells_filter_exact_model_label(self) -> None:
        rows = [
            {
                "model": "Qwen2.5-7B-Instruct-fp16",
                "promotion_decision": "mechanism_candidate",
            },
            {
                "model": "Qwen2.5-1.5B-Instruct-fp16",
                "promotion_decision": "mechanism_candidate",
            },
            {
                "model": "Qwen2.5-7B-Instruct-fp16",
                "promotion_decision": "reject",
            },
        ]
        promoted = _promoted_cells(rows, "Qwen2.5-7B-Instruct-fp16")
        self.assertEqual(len(promoted), 1)
        self.assertEqual(promoted[0]["model"], "Qwen2.5-7B-Instruct-fp16")

    def test_manifest_synthesizes_selected_hard_rows(self) -> None:
        manifest_rows = [
            {"dataset_role": "classification_train", "stimulus_id": "train-1"},
            {"dataset_role": "classification_test", "stimulus_id": "test-1"},
            {"dataset_role": "hard_application", "stimulus_id": "stale-hard"},
        ]
        hard_rows = [
            _stimulus("item-a__L3__len1024", "item-a", "L3"),
            _stimulus("item-a__L1__len1024", "item-a", "L1"),
        ]
        subset = _subset_manifest(manifest_rows, hard_rows)
        hard_ids = {
            row["stimulus_id"]
            for row in subset
            if row["dataset_role"] == "hard_application"
        }
        self.assertEqual(
            hard_ids,
            {"item-a__L3__len1024", "item-a__L1__len1024"},
        )
        self.assertNotIn("stale-hard", hard_ids)
        self.assertEqual(
            sum(row["dataset_role"] == "classification_train" for row in subset),
            1,
        )
        self.assertEqual(
            sum(row["dataset_role"] == "classification_test" for row in subset),
            1,
        )

    def test_patch_rows_keep_only_failed_same_length_corrupt_pairs(self) -> None:
        stimuli = [
            _stimulus("a-L3", "item-a", "L3"),
            _stimulus("a-L1", "item-a", "L1"),
            _stimulus("b-L3", "item-b", "L3"),
            _stimulus("b-L1", "item-b", "L1"),
            _stimulus("c-L3", "item-c", "L3", context_actual_tokens=1024),
            _stimulus("c-L1", "item-c", "L1", context_actual_tokens=1023),
        ]
        scores = [
            {
                "stimulus_id": "a-L1",
                "info_level": "L1",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "typed_argmax": "reality",
                "binding_margin": "-0.2",
            },
            {
                "stimulus_id": "b-L1",
                "info_level": "L1",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "typed_argmax": "queried_belief",
                "binding_margin": "0.5",
            },
            {
                "stimulus_id": "c-L1",
                "info_level": "L1",
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "typed_argmax": "reality",
                "binding_margin": "-1.0",
            },
        ]
        promoted = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
            }
        ]
        patch_rows, pair_rows = _patch_rows(
            stimuli,
            scores=scores,
            promoted=promoted,
            clean_info="L3",
            corrupt_info="L1",
        )
        self.assertEqual({row["stimulus_id"] for row in patch_rows}, {"a-L3", "a-L1"})
        self.assertEqual(len(pair_rows), 1)
        self.assertEqual(pair_rows[0]["clean_stimulus_id"], "a-L3")
        self.assertEqual(pair_rows[0]["corrupt_stimulus_id"], "a-L1")

    def test_select_hard_rows_keeps_clean_corrupt_and_promoted_misdirection(self) -> None:
        stimuli = [
            _stimulus("a-L0", "item-a", "L0"),
            _stimulus("a-L1", "item-a", "L1"),
            _stimulus("a-L3", "item-a", "L3"),
            _stimulus("a-L3-mis-reality", "item-a", "L3-mis-reality"),
            _stimulus("a-L3-mis-object", "item-a", "L3-mis-object"),
        ]
        promoted = [
            {
                "pressure_type": "object_decoy",
                "context_target_tokens": "1024",
                "misdirection": "L3-mis-reality",
            }
        ]
        selected = _select_hard_rows(stimuli, promoted, clean_info="L3", corrupt_info="L1")
        self.assertEqual(
            {row["info_level"] for row in selected},
            {"L1", "L3", "L3-mis-reality"},
        )


if __name__ == "__main__":
    unittest.main()
