from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_acl2027_r4_generation_sentinel import UNPARSEABLE, draw, parse_generation  # noqa: E402

CANDS = {"queried_belief": "plum box", "reality": "teal box", "other_agent": "cyan box", "object_distractor": "ivory box"}
ALL = list(CANDS)


class ParserTests(unittest.TestCase):
    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_generation(" Teal box, not the plum box.", CANDS, ALL), "reality")

    def test_unlicensed_or_missing_is_unparseable(self) -> None:
        self.assertEqual(parse_generation(" the cyan box", CANDS, ["reality", "queried_belief"]), UNPARSEABLE)
        self.assertEqual(parse_generation(" the kitchen", CANDS, ALL), UNPARSEABLE)


class SamplerTests(unittest.TestCase):
    def rows(self):
        return [{"row_id": f"r{i}", "split": s, "cell": c, "representation": "typed_table"}
                for s in ("discovery", "locked_test") for c in ("AB", "zero") for i in range(25)
                for _ in [0]]

    def test_deterministic_stratified_and_locked_test_flagged(self) -> None:
        rows = [{**r, "row_id": f"{r['split']}-{r['cell']}-{r['row_id']}"} for r in self.rows()]
        a, b = draw(rows, "B"), draw(rows, "B")
        self.assertEqual(a, b)
        self.assertEqual(len(a), 4 * 3)  # ceil(10% of 25) per stratum
        self.assertTrue(all(x["decode_now"] == (x["split"] != "locked_test") for x in a))
        self.assertTrue(any(not x["decode_now"] for x in a))

    def test_unknown_split_refused(self) -> None:
        with self.assertRaises(ValueError):
            draw([{"row_id": "r", "split": "test", "cell": "AB", "representation": "typed_table"}], "B")


if __name__ == "__main__":
    unittest.main()
