from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_acl2027_behavioral_mainline_banks import (  # noqa: E402
    POLICIES,
    c_sep,
    consistent,
    policy_answers,
    record_lines,
    render_prompt,
)

WORLD = {
    "world_id": "TEST-1",
    "topology": "other_agent",
    "queried_agent": "Ana Lee",
    "other_agent": "Ben Fox",
    "moving_agent": "Cy Day",
    "target_object": "red key",
    "candidate_answers": {
        "queried_belief": "plum box",
        "reality": "teal box",
        "other_agent": "cyan box",
        "object_distractor": "ivory box",
    },
}


def all_answer(role: str) -> dict[str, str]:
    return {p: role for p in POLICIES}


class CSepTests(unittest.TestCase):
    def test_full_separation(self) -> None:
        test = {**all_answer("queried_belief"), "reality": "reality", "last_mentioned": "object_distractor"}
        demo = ({**all_answer("reality"), "queried_belief": "queried_belief"}, "queried_belief")
        value, detail = c_sep(test, [demo], "queried_belief")
        self.assertEqual(detail["relevant_rivals"], ["reality", "last_mentioned"])
        self.assertEqual(value, 1.0)

    def test_partial_separation(self) -> None:
        test = {**all_answer("queried_belief"), "reality": "reality", "last_mentioned": "object_distractor"}
        demo_answers = {**all_answer("queried_belief"), "reality": "reality"}
        value, _ = c_sep(test, [(demo_answers, "queried_belief")], "queried_belief")
        self.assertEqual(value, 0.5)

    def test_empty_rival_set_is_undefined(self) -> None:
        value, detail = c_sep(all_answer("queried_belief"), [], "queried_belief")
        self.assertIsNone(value)
        self.assertEqual(detail["relevant_rivals"], [])

    def test_kappa(self) -> None:
        answers = {**all_answer("queried_belief"), "reality": "reality"}
        self.assertTrue(consistent("queried_belief", [(answers, "queried_belief")]))
        self.assertFalse(consistent("reality", [(answers, "queried_belief")]))


class PolicyAnswerTests(unittest.TestCase):
    def test_order_moves_surface_policies_only(self) -> None:
        a = policy_answers(WORLD, "fluent_prose", "target_first")
        b = policy_answers(WORLD, "fluent_prose", "rival_first")
        for p in ("queried_belief", "reality", "other_agent_belief"):
            self.assertEqual(a[p], b[p])
        self.assertEqual(a["other_agent_belief"], "other_agent")
        self.assertEqual(a["first_mentioned"], "queried_belief")
        self.assertEqual(b["first_mentioned"], "other_agent")

    def test_non_report_topology_other_agent_policy(self) -> None:
        world = {**WORLD, "topology": "object"}
        self.assertEqual(policy_answers(world, "typed_table", "target_first")["other_agent_belief"], "queried_belief")


class RenderTests(unittest.TestCase):
    def test_query_last_and_candidates_present_for_every_position(self) -> None:
        for position in ("early", "middle", "late"):
            prompt = render_prompt(WORLD, "typed_table", "target_first", position, ["DEMONSTRATION 1\nx"])
            self.assertTrue(prompt.endswith("Question: Where will Ana Lee first look for the red key?\n\nAnswer:"))
            for s in WORLD["candidate_answers"].values():
                self.assertIn(s, prompt)

    def test_representations_share_facts(self) -> None:
        for rep in ("fluent_prose", "typed_table"):
            text = "\n".join(record_lines(WORLD, rep, "target_first"))
            for s in WORLD["candidate_answers"].values():
                self.assertIn(s, text)


if __name__ == "__main__":
    unittest.main()
