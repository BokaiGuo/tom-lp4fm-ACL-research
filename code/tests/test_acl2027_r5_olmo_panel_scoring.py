from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_acl2027_r5_olmo_panel_scoring import (  # noqa: E402
    AUTHORIZATION_SCHEMA,
    RefusedError,
    check_authorization,
    checkpoint_entry,
    smoke_slice,
    verify_weights,
    winner,
)


class WinnerTests(unittest.TestCase):
    def test_tie_is_not_a_winner(self) -> None:
        self.assertEqual(winner({"a": -1.0, "b": -1.0, "c": -3.0}, ["a", "b", "c"]), "TIE")

    def test_only_licensed_roles_compete(self) -> None:
        self.assertEqual(winner({"a": -5.0, "b": -2.0, "c": -1.0}, ["a", "b"]), "b")


class RefusalTests(unittest.TestCase):
    def test_missing_authorization_refused(self) -> None:
        self.assertEqual(check_authorization(None, "b", "m", "c", "x"), ["authorization_file_missing"])

    def test_authorization_must_match_hashes_and_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "auth.json"
            p.write_text(json.dumps({"schema_version": AUTHORIZATION_SCHEMA,
                                     "status": "externally_timestamped_execution_authorized",
                                     "scoring_authorized": True, "fixture": False,
                                     "external_timestamp": {"uri": "https://osf.io/abcde", "timestamp":
                                                            "2026-11-23T00:00:00Z", "verified": True,
                                                            "artifact_sha256": "f"},
                                     "bank_sha256": ["b"], "panel_manifest_sha256": "m",
                                     "contract_sha256": "c", "checkpoints": ["x"],
                                     "splits": ["discovery", "validation"]}))
            self.assertEqual(check_authorization(p, "b", "m", "c", "x", "f"), [])
            self.assertIn("contract_sha256_mismatch", check_authorization(p, "b", "m", "other", "x", "f"))
            self.assertIn("checkpoint_not_authorized", check_authorization(p, "b", "m", "c", "y", "f"))
            self.assertIn("external_timestamp_artifact_not_freeze_bundle",
                          check_authorization(p, "b", "m", "c", "x", None))
            self.assertIn("external_timestamp_artifact_not_freeze_bundle",
                          check_authorization(p, "b", "m", "c", "x", "other"))
            self.assertIn("split_not_authorized", check_authorization(p, "b", "m", "c", "x", "f", ["locked_test"]))

    def test_bare_string_timestamp_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "auth.json"
            p.write_text(json.dumps({"external_timestamp": "2026-11-23T00:00:00Z"}))
            self.assertIn("external_timestamp_missing", check_authorization(p, "b", "m", "c", "x", "f"))

    def test_unknown_checkpoint_and_missing_download_refused(self) -> None:
        manifest = {"checkpoints": [{"checkpoint_id": "x", "repo_id": "r", "commit": "c", "files": {}}]}
        with self.assertRaises(RefusedError):
            checkpoint_entry(manifest, "y")
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RefusedError):
            verify_weights(Path(d), checkpoint_entry(manifest, "x"), full_hash=False)

    def test_smoke_uses_discovery_only(self) -> None:
        rows = [{"row_id": f"r{i}", "split": s} for i, s in enumerate(["discovery", "locked_test"] * 20)]
        picked = smoke_slice(rows, 5)
        self.assertEqual(len(picked), 5)
        self.assertTrue(all(r["split"] == "discovery" for r in picked))


if __name__ == "__main__":
    unittest.main()
