from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_acl2027_r1_annotation_packet as P  # noqa: E402
from scripts.validate_acl2027_r1_wording_inventory import INVENTORY, validate  # noqa: E402


def inventory() -> dict:
    return json.loads(INVENTORY.read_text())


class InventoryTests(unittest.TestCase):
    def test_checked_in_inventory_passes(self) -> None:
        self.assertTrue(validate(inventory())["pass"])

    def test_dropped_placeholder_fails(self) -> None:
        inv = inventory()
        inv["constructions"]["b_report"]["variants"][3] = "{m} told {o} that the {x} is in the {OA}."
        self.assertIn("b_report", validate(inv)["problems"])

    def test_swapped_candidate_order_fails(self) -> None:
        inv = inventory()
        inv["constructions"]["a_move"]["variants"][2] = "{m} moved the {x} to the {RE} from the {QB} after {q} left."
        self.assertIn("a_move", validate(inv)["problems"])

    def test_variant_zero_must_be_production(self) -> None:
        inv = inventory()
        inv["constructions"]["task_line"]["variants"][0] = "Answer briefly."
        self.assertIn("task_line", validate(inv)["problems"])


class ScoringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        P.build(self.dir)
        self.ids = [r["item_id"] for r in csv.DictReader((self.dir / "annotator_A.csv").open())]

    def tearDown(self) -> None:
        shutil.rmtree(self.dir)

    def answer(self, who: str, value: dict[str, str], default: str = "yes") -> None:
        path = self.dir / f"annotator_{who}.csv"
        rows = list(csv.DictReader(path.open()))
        for r in rows:
            r["same_meaning"] = value.get(r["item_id"], default)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=P.FIELDS)
            w.writeheader()
            w.writerows(rows)

    def test_blank_answers_refused(self) -> None:
        with self.assertRaises(SystemExit):
            P.score(self.dir, None)

    def test_disagreement_needs_adjudication_and_is_excluded_until_then(self) -> None:
        target = "b_report__v03"
        self.answer("A", {target: "yes"})
        self.answer("B", {target: "no"})
        r = P.score(self.dir, None)
        self.assertEqual(r["needs_adjudication"], [target])
        self.assertFalse(r["complete"])
        split = next(s for s, idx in r["approved"]["b_report"].items()
                     if 3 in json.loads((self.dir / "split_assignment.json").read_text())["assignment"]["b_report"][s])
        self.assertNotIn(3, r["approved"]["b_report"][split])
        self.assertFalse(r["scoring_authorized"])

    def test_both_no_rejects_without_adjudication(self) -> None:
        self.answer("A", {"task_line__v05": "no"})
        self.answer("B", {"task_line__v05": "no"})
        r = P.score(self.dir, None)
        self.assertTrue(r["complete"])
        self.assertNotIn(5, sum(r["approved"]["task_line"].values(), []))

    def test_split_partition_is_complete_and_fixed(self) -> None:
        a = P.split_assignment(inventory())
        self.assertEqual(a, P.split_assignment(inventory()))
        self.assertTrue(all(sorted(sum(v.values(), [])) == list(range(12)) for v in a.values()))


if __name__ == "__main__":
    unittest.main()


from scripts import acl2027_r1_wording as R1W  # noqa: E402
from scripts import build_acl2027_behavioral_mainline_banks as BA  # noqa: E402
from scripts import build_acl2027_behavioral_mainline_experiment_b as BB  # noqa: E402

WORLD = {"world_id": "ACL27-D-004", "split": "discovery", "split_index": 3, "topology": "other_agent_plus_object",
         "queried_agent": "Ana Lee", "other_agent": "Ben Fox", "moving_agent": "Cy Day", "target_object": "red key",
         "candidate_answers": {"queried_belief": "plum box", "reality": "teal box", "other_agent": "cyan box",
                               "object_distractor": "ivory box"}}


class RendererWordingTests(unittest.TestCase):
    def tearDown(self) -> None:
        R1W.configure(None)

    def all_approved(self) -> dict:
        return P.split_assignment(inventory())

    def test_default_is_production_text(self) -> None:
        R1W.configure(None)
        R1W.use_world(WORLD)
        self.assertTrue(R1W.is_production())
        self.assertEqual(BA.task_line(), "Answer the final question with one location phrase only.")
        self.assertEqual(BA.question(WORLD), "Question: Where will Ana Lee first look for the red key?")

    def test_world_wording_is_from_its_split_and_rendered(self) -> None:
        approved = self.all_approved()
        R1W.configure(approved)
        idx = R1W.use_world(WORLD)
        for name, i in idx.items():
            self.assertIn(i, approved[name]["discovery"])
        lines = "\n".join(BA.record_lines(WORLD, "fluent_prose", "target_first"))
        expected = R1W.T("a_place", q="Ana Lee", o="Ben Fox", x="red key", QB="plum box")
        self.assertIn(expected, lines)
        for c in WORLD["candidate_answers"].values():
            self.assertIn(c, lines)

    def test_symbolic_and_table_codes_unchanged_by_wording(self) -> None:
        R1W.configure(self.all_approved())
        R1W.use_world(WORLD)
        sym = BA.record_lines(WORLD, "compact_symbolic", "target_first")
        R1W.configure(None)
        self.assertEqual(sym, BA.record_lines(WORLD, "compact_symbolic", "target_first"))

    def test_unapproved_split_falls_back_to_production(self) -> None:
        R1W.configure({"task_line": {"discovery": [], "validation": [], "locked_test": []}})
        R1W.use_world(WORLD)
        self.assertEqual(R1W.active_indices()["task_line"], 0)

    def test_incomplete_approval_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "approval.json"
            p.write_text(json.dumps({"complete": False, "approved": {}}))
            with self.assertRaises(ValueError):
                R1W.load_approval(p)

    def test_pseudoword_corpus_refuses_r1(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "approval.json"
            p.write_text(json.dumps({"complete": True, "approved": {}}))
            with self.assertRaises(ValueError):
                BA.configure_r1(p, {"field": "zz"})

    def test_b_rule_and_report_follow_wording(self) -> None:
        R1W.configure(self.all_approved())
        R1W.use_world(WORLD)
        rule = BB.rule_text(("reality", "queried_belief", "other_agent"))
        self.assertIn(BB.RULE_LABELS["reality"], rule)
        self.assertEqual(rule, R1W.T("rule_template", X=BB.RULE_LABELS["reality"],
                                     Y=BB.RULE_LABELS["queried_belief"], Z=BB.RULE_LABELS["other_agent"]))
