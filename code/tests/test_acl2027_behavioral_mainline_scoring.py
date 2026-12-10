from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_acl2027_behavioral_mainline_scoring import (  # noqa: E402
    AUTHORIZATION_SCHEMA,
    RefusedError,
    check_authorization,
    panel_entry,
)


def auth(**over) -> dict:
    a = {"schema_version": AUTHORIZATION_SCHEMA, "status": "externally_timestamped_execution_authorized",
         "scoring_authorized": True, "fixture": False, "bank_sha256": ["b"], "contract_sha256": "c",
         "checkpoints": ["qwen25_7b_instruct"], "splits": ["discovery", "validation"],
         "external_timestamp": {"uri": "https://osf.io/x", "timestamp": "2026-11-25T00:00:00Z", "verified": True,
                                "artifact_sha256": "f"}}
    a.update(over)
    return a


class AuthorizationTests(unittest.TestCase):
    def check(self, a: dict, splits=("discovery", "validation"), freeze="f") -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.json"
            p.write_text(json.dumps(a))
            return check_authorization(p, "b", "c", freeze, "qwen25_7b_instruct", splits)

    def test_complete_authorization_accepted(self) -> None:
        self.assertEqual(self.check(auth()), [])

    def test_locked_test_needs_its_own_authorization(self) -> None:
        self.assertIn("split_not_authorized", self.check(auth(), splits=("locked_test",)))

    def test_missing_file_and_wrong_freeze_refused(self) -> None:
        self.assertEqual(check_authorization(None, "b", "c", "f", "x", ["discovery"]), ["authorization_file_missing"])
        self.assertIn("external_timestamp_artifact_not_freeze_bundle", self.check(auth(), freeze="other"))

    def test_unknown_model_refused(self) -> None:
        with self.assertRaises(RefusedError):
            panel_entry("not_a_model")


if __name__ == "__main__":
    unittest.main()
