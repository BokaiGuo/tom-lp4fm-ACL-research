from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_acl2027_behavioral_mainline_gates import (  # noqa: E402
    FITTING_REPRESENTATIONS,
    b_residual,
    gate_c1,
    only,
    gate_a1,
    gate_a2,
    gate_b1,
    join,
    support,
)

A_BANK = REPO_ROOT / "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl"
B_BANK = REPO_ROOT / "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl"
SPLIT = "validation"


def load(path: Path, keep) -> list[dict]:
    if not path.is_file():
        raise unittest.SkipTest(f"bank not built: {path}")
    out = []
    for line in path.open():
        r = json.loads(line)
        if r["split"] in ("discovery", SPLIT) and keep(r):
            out.append(r)
    return out


def scores_for(rows, pick) -> list[dict]:
    out = []
    for r in rows:
        w = pick(r)
        roles = r.get("licensed_roles") or list(r["candidate_answers"])
        out.append({"row_id": r["row_id"], "winner_role": w,
                    "scores": {x: (-1.0 if x == w else -5.0) for x in roles}})
    return out


class GateATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = load(A_BANK, lambda r: True)

    def test_policy_follower_passes_a1(self) -> None:
        def pick(r):
            if r["bank_type"] in ("consistent", "conflicting"):
                return r["target_role"]
            return r["test_policy_answers"]["last_mentioned"]
        out = gate_a1(join(self.rows, scores_for(self.rows, pick)), SPLIT)
        self.assertTrue(out["pass"], out)

    def test_bank_blind_model_fails_a1(self) -> None:
        out = gate_a1(join(self.rows, scores_for(self.rows, lambda r: "queried_belief")), SPLIT)
        self.assertFalse(out["pass"])
        self.assertAlmostEqual(out["consistent_minus_relation_shuffled"]["estimate"], 0.0)

    def test_csep_driven_model_passes_a2_and_k_driven_fails(self) -> None:
        rng = random.Random(0)
        csep = lambda r: (r["target_role"] if r.get("c_sep") is not None and rng.random() < 0.15 + 0.8 * r["c_sep"]  # noqa: E731
                          else "object_distractor")
        out = gate_a2(join(self.rows, scores_for(self.rows, csep)), SPLIT, "qwen25_7b_instruct")
        self.assertTrue(out["pass"], out["mean_log_loss_M0_minus_M1"])
        self.assertGreater(out["c_sep_coefficient_discovery"], 0)
        rng = random.Random(0)
        konly = lambda r: (r["target_role"] if r["target_role"] and rng.random() < 0.2 * r["k"]  # noqa: E731
                           else "object_distractor")
        out = gate_a2(join(self.rows, scores_for(self.rows, konly)), SPLIT, "qwen25_7b_instruct")
        self.assertFalse(out["pass"])


class GateBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = load(B_BANK, lambda r: True)

    def test_composer_passes_b1(self) -> None:
        out = gate_b1(join(self.rows, scores_for(self.rows, lambda r: r["target_role_g"])), SPLIT)
        self.assertTrue(out["pass"])
        self.assertGreater(out["discriminating_rows"], 0)

    def test_last_mentioned_copier_fails_b1(self) -> None:
        out = gate_b1(join(self.rows, scores_for(self.rows, lambda r: r["rival_predictions"]["last_mentioned"])), SPLIT)
        self.assertFalse(out["pass"])
        self.assertEqual(out["E_B"]["estimate"], 0.0)

    def test_residual_sign_and_reading(self) -> None:
        # Subadditive on every scale: g wins only when exactly one pair is shown.
        pick = lambda r: r["target_role_g"] if r["cell"] in ("A", "B") else "object_distractor"  # noqa: E731
        out = b_residual(join(self.rows, scores_for(self.rows, pick)), SPLIT)
        self.assertEqual(out["reading"], "directional")
        self.assertTrue(out["scales"]["top1"]["excludes_zero_below"])

    def test_c1_transfer_and_failures(self) -> None:
        def run(held_pick):
            pick = lambda r: (held_pick(r) if r["representation"] == "compact_symbolic"  # noqa: E731
                              else r["target_role_g"])
            rows = join(self.rows, scores_for(self.rows, pick))
            return gate_c1(rows, SPLIT, "B", gate_b1(only(rows, FITTING_REPRESENTATIONS), SPLIT))
        if not any(r["representation"] == "compact_symbolic" for r in self.rows):
            self.skipTest("bank has no compact_symbolic rows")
        self.assertTrue(run(lambda r: r["target_role_g"])["pass"])
        # A held-out answer that neither g nor any rival predicts: E^B and every rival agreement are 0.
        def unpredicted(r):
            taken = {r["target_role_g"], *(v for v in r["rival_predictions"].values() if v)}
            return next((x for x in r["licensed_roles"] if x not in taken), None) or "TIE"
        out = run(unpredicted)
        self.assertFalse(out["pass"])
        self.assertFalse(out["sign_reversal"])
        out = run(lambda r: r["rival_predictions"]["last_mentioned"])
        self.assertTrue(out["sign_reversal"])

    def test_c1_not_evaluated_when_b1_fails(self) -> None:
        rows = join(self.rows, scores_for(self.rows, lambda r: "object_distractor"))
        out = gate_c1(rows, SPLIT, "B", gate_b1(only(rows, FITTING_REPRESENTATIONS), SPLIT))
        self.assertFalse(out["evaluated"])

    def test_support_scales(self) -> None:
        s = {"a": -1.0, "b": -2.0, "c": -3.0}
        self.assertAlmostEqual(support(s, list(s), "a", "score", "a"), 1.0)
        self.assertEqual(support(s, list(s), "c", "rank", "a"), -2.0)
        self.assertEqual(support(s, list(s), "b", "top1", "a"), 0.0)
        self.assertGreater(support(s, list(s), "a", "probability", "a"), 0)


if __name__ == "__main__":
    unittest.main()
