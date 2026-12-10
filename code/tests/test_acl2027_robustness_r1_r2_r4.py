from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_acl2027_behavioral_mainline_gates import join  # noqa: E402
from scripts.analyze_acl2027_robustness_r1_r2_r4 import r1, r2, r4, two_way_draw  # noqa: E402

B_BANK = REPO_ROOT / "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl"
SPLIT = "validation"


def load_b():
    if not B_BANK.is_file():
        raise unittest.SkipTest("B bank not built")
    return [json.loads(l) for l in B_BANK.open() if json.loads(l)["split"] == SPLIT]


def scores(rows, pick):
    return [{"row_id": r["row_id"], "winner_role": pick(r), "scores": {}} for r in rows]


def with_wording(rows, n_variants=4, seed=0):
    """Attach a synthetic per-world wording: one construction, n variants assigned round-robin."""
    worlds = sorted({r["world_id"] for r in rows})
    v = {w: {"task_line": i % n_variants} for i, w in enumerate(worlds)}
    return [{**r, "r1_wording_variants": v[r["world_id"]]} for r in rows], v


class R1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.wording = with_wording(load_b())

    def test_wording_robust_composer_passes_two_way(self) -> None:
        out = r1(join(self.rows, scores(self.rows, lambda r: r["target_role_g"])), "B", SPLIT, bootstrap=300)
        self.assertEqual(out["label"], "passes_two_way")

    def test_effect_carried_by_one_variant_is_wording_conditional(self) -> None:
        # Composition only under variant 0; elsewhere an answer no rival predicts.
        def pick(r):
            if r["r1_wording_variants"]["task_line"] == 0:
                return r["target_role_g"]
            taken = {r["target_role_g"], *(x for x in r["rival_predictions"].values() if x)}
            return next((x for x in r["licensed_roles"] if x not in taken), "TIE")
        out = r1(join(self.rows, scores(self.rows, pick)), "B", SPLIT, bootstrap=600)
        self.assertIn(out["label"], ("wording_conditional", "does_not_pass"))
        c = out["contrasts"]["E_B_minus_last_mentioned"]
        self.assertGreater(c["two_way"]["ci95"][1] - c["two_way"]["ci95"][0],
                           c["world_only"]["ci95"][1] - c["world_only"]["ci95"][0])

    def test_missing_wording_refused(self) -> None:
        plain = load_b()
        with self.assertRaises(ValueError):
            r1(join(plain, scores(plain, lambda r: r["target_role_g"])), "B", SPLIT, bootstrap=10)

    def test_two_way_draw_weights_by_variant(self) -> None:
        rng = random.Random(1)
        w = {"a": {"c": 0}, "b": {"c": 1}}
        draw = two_way_draw(rng, ["a", "b"], w)
        self.assertTrue(set(draw) <= {"a", "b"})


class R2Tests(unittest.TestCase):
    def test_lexically_mediated_label(self) -> None:
        rows = load_b()
        nat = join(rows, scores(rows, lambda r: r["target_role_g"]))
        pse = join(rows, scores(rows, lambda r: r["rival_predictions"]["last_mentioned"]))
        self.assertEqual(r2(nat, pse, "B", SPLIT)["label"], "lexically_mediated")
        self.assertEqual(r2(nat, nat, "B", SPLIT)["label"], "present_in_both_arms")


class R4Tests(unittest.TestCase):
    def test_agreement_and_threshold(self) -> None:
        rows = load_b()[:40]
        joined = join(rows, scores(rows, lambda r: r["target_role_g"]))
        agree = [{"row_id": r["row_id"], "text": " " + r["candidate_answers"][r["target_role_g"]] + "\n\nX"} for r in rows]
        out = r4(joined, agree)
        self.assertEqual(out["agreement_with_W"], 1.0)
        self.assertEqual(out["label"], "readouts_agree")
        garbled = [{"row_id": r["row_id"], "text": " the kitchen"} for r in rows]
        out = r4(joined, garbled)
        self.assertEqual(out["unparseable_rate"], 1.0)
        self.assertEqual(out["label"], "logit_readout_specific")


if __name__ == "__main__":
    unittest.main()
