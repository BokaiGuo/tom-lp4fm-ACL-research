from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_acl2027_behavioral_mainline_banks as A  # noqa: E402
from scripts import build_acl2027_behavioral_mainline_experiment_b as B  # noqa: E402
from scripts.analyze_acl2027_r3_double_cancellation import (  # noqa: E402
    GRID_LEVELS,
    analyze,
    dc_magnitude,
    independence_violations,
)
from scripts.build_acl2027_r2_pseudoword_corpus import (  # noqa: E402
    FIELD_LABELS,
    Lexicon,
    is_shape_valid,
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


def grid_rows(fn, worlds: int = 12, noise: float = 0.0, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for w in range(worlds):
        for cell, (a, b) in GRID_LEVELS.items():
            rows.append({"world_id": f"W{w}", "cell": cell, "U": fn(a, b) + rng.gauss(0, noise)})
    return rows


class PseudowordLexiconTests(unittest.TestCase):
    def test_words_have_shape_and_avoid_english_and_duplicates(self) -> None:
        lex = Lexicon(random.Random(1), {"bandet"}, lambda s: [3, 3, 3, 3], (0, 1))
        words = [lex.word() for _ in range(200)]
        self.assertEqual(len(set(words)), 200)
        self.assertTrue(all(is_shape_valid(w) for w in words))
        self.assertNotIn("bandet", words)

    def test_single_token_and_count_mismatch_rejected(self) -> None:
        calls = iter([[1, 1, 1, 1], [2, 3, 2, 2], [2, 2, 2, 2]])
        lex = Lexicon(random.Random(2), set(), lambda s: next(calls), (0, 1))
        lex.word()
        self.assertEqual(lex.rejections["single_token"], 1)
        self.assertEqual(lex.rejections["qwen_llama_count_mismatch"], 1)

    def test_shape_rules_out_cross_word_substrings(self) -> None:
        lex = Lexicon(random.Random(3), set(), lambda s: [3, 3, 3, 3], None)
        words = [lex.word() for _ in range(300)]
        self.assertFalse(any(a != b and a in b for a in words for b in words))


class FieldLabelTests(unittest.TestCase):
    def tearDown(self) -> None:
        A.FIELD_LABEL_MAP.clear()

    def test_relabel_changes_only_first_column(self) -> None:
        A.FIELD_LABEL_MAP.update({label: f"zz{i}" for i, label in enumerate(FIELD_LABELS)})
        lines = A.record_lines(WORLD, "typed_table", "target_first")
        labels = [line.split(" | ")[0] for line in lines]
        self.assertTrue(all(label.startswith("zz") for label in labels))
        for s in WORLD["candidate_answers"].values():
            self.assertIn(s, "\n".join(lines))
        self.assertIn("observed by Ana Lee and Ben Fox", "\n".join(lines))

    def test_prose_untouched_and_b_table_relabelled(self) -> None:
        A.FIELD_LABEL_MAP.update({label: "zzlabel" for label in FIELD_LABELS})
        prose = A.record_lines(WORLD, "fluent_prose", "target_first")
        self.assertFalse(any("zzlabel" in line for line in prose))
        table = B.record(WORLD, ["reality", "queried_belief"], "typed_table")
        self.assertTrue(all(line.startswith("zzlabel | ") for line in table.splitlines()))

    def test_natural_corpus_has_no_map(self) -> None:
        self.assertEqual(A.load_field_label_map(REPO_ROOT / "runs/acl2027_fresh_controlled_corpus_draft_20261120"), {})


class GridDefinitionTests(unittest.TestCase):
    def test_grid_corners_match_residual_cells(self) -> None:
        self.assertEqual({c: B.GRID_LEVELS[c] for c in B.RESIDUAL_CELLS},
                         {"zero": (0, 0), "A": (2, 0), "B": (0, 2), "AB": (2, 2)})
        self.assertEqual(sorted(B.GRID_LEVELS.values()), sorted((a, b) for a in range(3) for b in range(3)))
        self.assertEqual(B.GRID_LEVELS, GRID_LEVELS)


class DoubleCancellationTests(unittest.TestCase):
    def test_monotone_transform_of_additive_has_no_violation(self) -> None:
        result = analyze(grid_rows(lambda a, b: math.tanh(0.7 * a + 0.4 * b)), bootstrap=200)
        self.assertEqual(result["holm_significant_violations"], [])
        self.assertEqual(result["independence_violations_on_aggregate"], [])
        self.assertIn("removable", result["licensed_wording"])

    def test_crossover_is_detected_by_independence(self) -> None:
        u = {(a, b): (a - 1) * (b - 1) for a in range(3) for b in range(3)}
        self.assertTrue(independence_violations(u))

    def test_double_cancellation_violation_detected(self) -> None:
        # Monotone rows and columns, but U(a2,b1)>=U(a1,b2), U(a3,b2)>=U(a2,b3), U(a3,b1)<U(a1,b3).
        table = {(0, 0): 0, (0, 1): 2, (0, 2): 6, (1, 0): 3, (1, 1): 4, (1, 2): 8,
                 (2, 0): 4, (2, 1): 9, (2, 2): 10}
        self.assertGreater(dc_magnitude(table, (0, 1, 2), (0, 1, 2)), 0)
        result = analyze(grid_rows(lambda a, b: table[(a, b)], worlds=30, noise=0.2), bootstrap=500)
        self.assertTrue(result["holm_significant_violations"])
        self.assertIn("not removable", result["licensed_wording"])

    def test_incomplete_worlds_are_dropped(self) -> None:
        rows = grid_rows(lambda a, b: a + b, worlds=3)
        rows = [r for r in rows if not (r["world_id"] == "W0" and r["cell"] == "AB")]
        self.assertEqual(analyze(rows, bootstrap=50)["world_count"], 2)

    def test_too_few_complete_worlds_is_not_estimable(self) -> None:
        rows = [r for r in grid_rows(lambda a, b: a + b, worlds=1)]
        out = analyze(rows, bootstrap=10)
        self.assertFalse(out["estimable"])
        self.assertEqual(out["licensed_wording"], "not_estimable")


if __name__ == "__main__":
    unittest.main()


class FillerBasisTests(unittest.TestCase):
    """The exact-extended filler must cover a reference with fewer Phi than Qwen/Llama tokens."""

    @classmethod
    def setUpClass(cls) -> None:
        import json as _json
        panel = REPO_ROOT / "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
        try:
            cls.tz = A.load_panel_tokenizers(REPO_ROOT, _json.loads(panel.read_text()))
        except Exception as exc:  # noqa: BLE001 - frozen local tokenizers absent
            raise unittest.SkipTest(f"panel tokenizers unavailable: {exc}")

    def test_phi_deficit_reference_matched_exactly(self) -> None:
        ref = "DEMONSTRATION 3\nA directory lists the golvos fulvum as a nearby storage location."
        ids = sorted(self.tz)
        vec = dict(zip(ids, A.token_vector(self.tz, ref + "\n\n")))
        base = dict(zip(ids, A.token_vector(self.tz, "Irrelevant note: the\n\n")))
        q = vec["qwen25_7b_instruct"] - base["qwen25_7b_instruct"]
        if vec["phi35_mini_instruct"] - base["phi35_mini_instruct"] >= q:
            self.skipTest("reference no longer has a Phi deficit under these tokenizers")
        text, meta = A.matched_filler(self.tz, ref)
        self.assertEqual(meta["match_mode"], "exact_extended")
        self.assertGreater(meta["basis_counts"]["algebraic"], 0)
        self.assertEqual(A.token_vector(self.tz, text + "\n\n"), A.token_vector(self.tz, ref + "\n\n"))


class R3BankPathTests(unittest.TestCase):
    """U(g) from a real B bank plus synthetic model scores."""

    @classmethod
    def setUpClass(cls) -> None:
        import json as _json
        from scripts.analyze_acl2027_r3_double_cancellation import u_rows
        bank = REPO_ROOT / "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl"
        if not bank.is_file():
            raise unittest.SkipTest("B bank not built")
        cls.rows = [_json.loads(l) for l in bank.open() if '"validation"' in l]
        cls.u_rows = staticmethod(u_rows)

    def scores(self, margin) -> list[dict]:
        out = []
        for r in self.rows:
            lv = r.get("grid_levels") or {"A": 0, "B": 0}
            m = margin(lv["A"], lv["B"])
            out.append({"row_id": r["row_id"], "scores": {c: (m if c == r["target_role_g"] else 0.0)
                                                          for c in r["licensed_roles"]}})
        return out

    def test_u_rows_use_discriminating_groups_only(self) -> None:
        u = self.u_rows(self.rows, self.scores(lambda a, b: a + b), "validation", ("fluent_prose", "typed_table"))
        disc = {r["world_id"] for r in self.rows if r["cell"] == "AB" and r["test_record_type"] == "ternary"
                and not r["g_coincides_with"] and r["representation"] in ("fluent_prose", "typed_table")}
        self.assertTrue(u)
        self.assertEqual({x["world_id"] for x in u}, disc)
        self.assertEqual({x["cell"] for x in u}, set(GRID_LEVELS))

    def test_monotone_additive_scores_show_no_violation(self) -> None:
        u = self.u_rows(self.rows, self.scores(lambda a, b: math.tanh(0.6 * a + 0.3 * b)), "validation",
                        ("fluent_prose", "typed_table"))
        self.assertEqual(analyze(u, bootstrap=200)["holm_significant_violations"], [])

    def test_planted_violation_detected_from_bank(self) -> None:
        table = {(0, 0): 0, (0, 1): 2, (0, 2): 6, (1, 0): 3, (1, 1): 4, (1, 2): 8, (2, 0): 4, (2, 1): 9, (2, 2): 10}
        u = self.u_rows(self.rows, self.scores(lambda a, b: table[(a, b)]), "validation", ("fluent_prose", "typed_table"))
        self.assertTrue(analyze(u, bootstrap=300)["holm_significant_violations"])
