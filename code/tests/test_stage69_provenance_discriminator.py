from __future__ import annotations

import json
import unittest

from scripts.analyze_stage69_provenance_discriminator import matched_records, statistics


def row(pressure: str, *, agent: float, obj: float) -> dict[str, str]:
    kinds = {
        "role_decoy": ("other_agent", "unused_container"),
        "object_decoy": ("unused_location", "object_distractor"),
        "role_object_decoy": ("other_agent", "object_distractor"),
    }
    agent_kind, object_kind = kinds[pressure]
    return {
        "crossed_item_id": "world-1",
        "linguistic_axis": "description_order",
        "linguistic_arm": "role_first",
        "lexical_rotation_id": "0",
        "context_target_tokens": "1024",
        "pressure_type": pressure,
        "other_agent_kind": agent_kind,
        "distractor_kind": object_kind,
        "candidate_answers_json": json.dumps(
            {
                "queried_belief": "case",
                "reality": "closet",
                "other_agent": "vase",
                "object_distractor": "locker",
            },
            sort_keys=True,
        ),
        "queried_belief_logprob": "-1.0",
        "reality_logprob": "-2.0",
        "other_agent_logprob": str(agent),
        "object_distractor_logprob": str(obj),
    }


class Stage69ProvenanceDiscriminatorTests(unittest.TestCase):
    def test_matches_three_pressure_cells_and_keeps_candidate_strings(self) -> None:
        records = matched_records(
            [
                row("role_decoy", agent=-0.5, obj=-3.0),
                row("object_decoy", agent=-3.0, obj=-0.4),
                row("role_object_decoy", agent=-0.5, obj=-0.4),
            ]
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["agent_role_capture"], 1)
        self.assertEqual(records[0]["agent_control_capture"], 0)
        self.assertEqual(records[0]["object_object_capture"], 1)
        self.assertEqual(records[0]["object_control_capture"], 0)

    def test_statistics_recover_positive_provenance_gains(self) -> None:
        records = matched_records(
            [
                row("role_decoy", agent=-0.5, obj=-3.0),
                row("object_decoy", agent=-3.0, obj=-0.4),
                row("role_object_decoy", agent=-0.5, obj=-0.4),
            ]
        )
        result = statistics(records)
        self.assertEqual(result["agent_conditional_excess"], 1.0)
        self.assertEqual(result["object_conditional_excess"], 1.0)
        self.assertGreater(result["agent_margin_gain"], 0.0)
        self.assertGreater(result["object_margin_gain"], 0.0)

    def test_rejects_candidate_map_changes(self) -> None:
        rows = [
            row("role_decoy", agent=-0.5, obj=-3.0),
            row("object_decoy", agent=-3.0, obj=-0.4),
            row("role_object_decoy", agent=-0.5, obj=-0.4),
        ]
        rows[1]["candidate_answers_json"] = rows[1]["candidate_answers_json"].replace(
            "vase", "tray"
        )
        with self.assertRaisesRegex(ValueError, "candidate map changed"):
            matched_records(rows)


if __name__ == "__main__":
    unittest.main()
