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

from scripts.acl2027_resumable_scoring import ChunkedOutput, ResumeError, run_chunked  # noqa: E402

TARGETS = [{"row_id": f"r{i:03d}"} for i in range(23)]
IDENTITY = {"bank_sha256": "b", "model": "m", "evidence_class": "x"}


def score(r):
    return {"row_id": r["row_id"], "v": int(r["row_id"][1:])}


class Crash(Exception):
    pass


class ResumableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.dir)

    def out(self, resume=False, identity=IDENTITY, targets=TARGETS, chunk=5):
        return ChunkedOutput(self.dir, identity, [t["row_id"] for t in targets], chunk, resume)

    def test_full_run_writes_ordered_scores(self) -> None:
        recs = run_chunked(self.out(), TARGETS, score)
        self.assertEqual([r["row_id"] for r in recs], [t["row_id"] for t in TARGETS])
        lines = (self.dir / "scores.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 23)

    def test_crash_then_resume_scores_each_row_once(self) -> None:
        calls = []

        def crashing(r):
            if r["row_id"] == "r012":
                raise Crash
            calls.append(r["row_id"])
            return score(r)
        with self.assertRaises(Crash):
            run_chunked(self.out(), TARGETS, crashing)
        self.assertEqual(json.loads((self.dir / "progress.json").read_text())["chunks"][-1]["rows"], 5)
        resumed = []

        def counting(r):
            resumed.append(r["row_id"])
            return score(r)
        recs = run_chunked(self.out(resume=True), TARGETS, counting)
        self.assertEqual(resumed[0], "r010")  # chunk r010-r014 was incomplete at the crash
        self.assertEqual([r["row_id"] for r in recs], [t["row_id"] for t in TARGETS])

    def test_existing_output_needs_resume_flag(self) -> None:
        run_chunked(self.out(), TARGETS, score)
        with self.assertRaises(ResumeError):
            self.out()

    def test_identity_change_refused(self) -> None:
        self.out()
        with self.assertRaises(ResumeError):
            self.out(resume=True, identity={**IDENTITY, "bank_sha256": "other"})
        with self.assertRaises(ResumeError):
            self.out(resume=True, targets=TARGETS[:-1])

    def test_tampered_chunk_refused(self) -> None:
        def crashing(r):
            if r["row_id"] == "r007":
                raise Crash
            return score(r)
        with self.assertRaises(Crash):
            run_chunked(self.out(), TARGETS, crashing)
        chunk = self.dir / "chunks" / "chunk_00000.jsonl"
        chunk.write_text(chunk.read_text().replace('"v": 1', '"v": 99'))
        with self.assertRaises(ResumeError):
            self.out(resume=True)


if __name__ == "__main__":
    unittest.main()
