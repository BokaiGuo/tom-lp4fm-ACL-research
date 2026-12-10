from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import acl2027_gpu_exclusive as G  # noqa: E402


class Refused(Exception):
    pass


def fake(stdout: str):
    return mock.patch.object(G.subprocess, "run", return_value=mock.Mock(stdout=stdout))


class GpuExclusiveTests(unittest.TestCase):
    def test_small_resident_processes_ignored(self) -> None:
        with fake("1237288, 130\n"):
            self.assertEqual(G.require_exclusive(Refused), [])

    def test_other_large_process_refused(self) -> None:
        with fake("1237288, 130\n999999, 12004\n"), self.assertRaises(Refused) as ctx:
            G.require_exclusive(Refused)
        self.assertIn("999999", str(ctx.exception))

    def test_own_process_not_counted(self) -> None:
        with fake(f"{G.os.getpid()}, 14000\n"):
            self.assertEqual(G.other_gpu_users(), [])

    def test_missing_nvidia_smi_refuses_authorized_runs(self) -> None:
        with mock.patch.object(G.subprocess, "run", side_effect=OSError("no nvidia-smi")), self.assertRaises(Refused):
            G.require_exclusive(Refused)


if __name__ == "__main__":
    unittest.main()
