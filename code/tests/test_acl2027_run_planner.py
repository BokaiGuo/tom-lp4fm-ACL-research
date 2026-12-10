from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import plan_acl2027_authorized_runs as PL  # noqa: E402


class PlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.dir)

    def test_plan_never_touches_locked_test(self) -> None:
        steps = PL.build_steps(self.dir, "results/x")
        text = json.dumps([s["cmd"] for s in steps])
        self.assertNotIn("locked_test", text)
        self.assertNotIn("--open-locked-test", text)

    def test_every_score_step_resumes_and_is_authorized(self) -> None:
        for s in PL.build_steps(self.dir, "results/x"):
            if s["kind"] == "score":
                self.assertIn("--resume", s["cmd"])
                self.assertIn("--authorization", s["cmd"])

    def test_every_score_output_has_its_analyses(self) -> None:
        steps = PL.build_steps(self.dir, "results/x")
        scored = {(s["model"], s["bank"]) for s in steps if s["kind"] == "score"}
        gated = {(s["model"], s["bank"]) for s in steps if s["kind"] == "analyze_gates"}
        self.assertEqual(scored, gated)
        r2 = {(s["model"], s["bank"]) for s in steps if s["kind"] == "analyze_r2"}
        self.assertEqual(r2, {(m, b) for m, b in scored if b in ("A", "B")})

    def test_olmo_gate_steps_use_local_tokenizer(self) -> None:
        olmo = set(PL.olmo_checkpoints())
        for s in PL.build_steps(self.dir, "results/x"):
            if s["kind"] == "analyze_gates":
                self.assertEqual("--surface-tokenizer-path" in s["cmd"], s["model"] in olmo)

    def test_rehearsal_is_smoke_only(self) -> None:
        PL.rehearse(self.dir, self.dir / "scratch")
        text = (self.dir / "rehearsal.sh").read_text()
        self.assertNotIn("--authorization", text)
        self.assertNotIn("--resume", text)
        for line in text.splitlines():
            if "run_acl2027_" in line:
                self.assertIn("--engineering-smoke", line)

    def test_drafts_are_refused_by_check(self) -> None:
        PL.templates(self.dir)
        problems = PL.check(self.dir)["problems"]
        self.assertTrue(any("authorization_primary_panel.json missing" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
